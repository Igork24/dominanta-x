"""Цикл Dominanta X для одного вопроса."""

import json
import math
import re
import statistics
import uuid

from .prompts import AGENT_SYSTEM, AGENT_USER, DISCUSS_USER, ARBITER_SYSTEM, ARBITER_USER
from .providers import make_provider, ProviderError
from .question import AgentForecast, RunResult

MIN_RESOLVED_FOR_WEIGHT = 3   # пока у агента меньше закрытых вопросов — равный вес
FREEZE_SPREAD = 0.35          # разброс итоговых оценок, при котором правила дают FREEZE
SWITCH_MARGIN = 0.03          # насколько Брайер кандидата должен быть лучше доминанты


def parse_json(text):
    """Достаёт первый JSON-объект из ответа модели."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("в ответе нет JSON")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            return json.loads(text[start:i + 1])
    raise ValueError("JSON не закрыт")


def _prob(v):
    p = float(v)
    if p > 1:
        p /= 100.0
    if not 0 <= p <= 1:
        raise ValueError(f"вероятность вне 0–1: {v}")
    return p


def logit(p):
    p = min(0.999, max(0.001, p))
    return math.log(p / (1 - p))


def inv_logit(x):
    return 1 / (1 + math.exp(-x))


class Agent:
    def __init__(self, cfg):
        self.name = cfg["name"]
        self.role = cfg.get("role", "независимый аналитик")
        self.provider = make_provider(cfg, self.name)

    def ask(self, phase, system, user):
        if hasattr(self.provider, "phase"):
            self.provider.phase = phase
        try:
            raw = self.provider.complete(system, user)
            d = parse_json(raw)
            return AgentForecast(agent=self.name, phase=phase, probability=_prob(d["probability"]),
                                 confidence=float(d.get("confidence", 0.5)),
                                 argument=str(d.get("argument", "")),
                                 key_points=list(d.get("key_points", [])))
        except (ProviderError, ValueError, KeyError, TypeError) as e:
            return AgentForecast(agent=self.name, phase=phase, probability=None, error=str(e))


class Engine:
    """agents — список настроек агентов; arbiter — настройки арбитра-ИИ или None
    (тогда решают правила); ledger — журнал для весов и доминанты."""

    def __init__(self, agents, ledger, arbiter=None, discuss=True):
        self.agents = [Agent(a) for a in agents]
        self.arbiter_cfg = arbiter
        self.arbiter = make_provider(arbiter, "arbiter") if arbiter else None
        self.ledger = ledger
        self.discuss = discuss

    # ── веса ────────────────────────────────────────────
    def weights(self, topic=None):
        scores = self.ledger.agent_scores(topic) if topic else {}
        if not scores or any(scores.get(a.name, (None, 0))[1] < MIN_RESOLVED_FOR_WEIGHT
                             for a in self.agents):
            scores = self.ledger.agent_scores()
        names = [a.name for a in self.agents]
        if all(scores.get(n, (None, 0))[1] >= MIN_RESOLVED_FOR_WEIGHT for n in names):
            raw = {n: 1.0 / (scores[n][0] + 0.02) for n in names}
        else:
            raw = {n: 1.0 for n in names}
        s = sum(raw.values())
        return {n: w / s for n, w in raw.items()}

    # ── цикл ────────────────────────────────────────────
    def run(self, q, facts="", feedback=None, save=True):
        q.validate()
        if not q.id or not self.ledger.get_question(q.id):
            self.ledger.add_question(q)
        notes = []
        for prov in [a.provider for a in self.agents] + ([self.arbiter] if self.arbiter else []):
            if hasattr(prov, "qid"):
                prov.qid = q.id      # файловый поставщик выбирает ответ по ID вопроса
        base = f"{q.base_rate:.0%}" if q.base_rate is not None else "не посчитана"

        # GENERATE — независимо
        first = {}
        for a in self.agents:
            fb = (feedback or {}).get(a.name, "")
            user = AGENT_USER.format(text=q.text, criteria=q.criteria, deadline=q.deadline,
                                     topic=q.topic, base_rate=base, facts=facts or "(нет)",
                                     feedback=f"\nТвоя обратная связь:\n{fb}" if fb else "")
            first[a.name] = a.ask("generate", AGENT_SYSTEM.format(role=a.role), user)
        for f in first.values():
            if not f.ok:
                notes.append(f"{f.agent}: нет ответа ({f.error})")

        # DISCUSS — задержка Каминского
        final = {}
        ok_first = {n: f for n, f in first.items() if f.ok}
        for a in self.agents:
            own = first[a.name]
            if not (self.discuss and own.ok and len(ok_first) > 1):
                final[a.name] = own
                continue
            others = "\n".join(
                f"- Аналитик {chr(65 + i)}: {f.probability:.0%}. {f.argument}"
                for i, (n, f) in enumerate(x for x in ok_first.items() if x[0] != a.name))
            user = AGENT_USER.format(text=q.text, criteria=q.criteria, deadline=q.deadline,
                                     topic=q.topic, base_rate=base, facts=facts or "(нет)",
                                     feedback="") + "\n\n" + DISCUSS_USER.format(
                others=others, own=f"{own.probability:.0%}. {own.argument}")
            rev = a.ask("discuss", AGENT_SYSTEM.format(role=a.role), user)
            final[a.name] = rev if rev.ok else own
            if not rev.ok:
                notes.append(f"{a.name}: пересмотр не получен, оставлена первая оценка")

        # SCORE + AGGREGATE (взвешенное среднее в лог-шансах)
        w = self.weights(q.topic)
        valid = {n: f for n, f in final.items() if f.ok}
        p_ens, spread = None, None
        if valid:
            tot = sum(w[n] for n in valid)
            p_ens = inv_logit(sum(w[n] * logit(f.probability) for n, f in valid.items()) / tot)
            ps = [f.probability for f in valid.values()]
            spread = max(ps) - min(ps)

        # ARBITRATE
        current = self.ledger.current_dominant(q.id) if q.id else None
        arb = self._arbitrate(q, valid, current, spread)
        decision = arb["decision"]
        dominant = arb.get("dominant") if decision == "SWITCH" else current
        if dominant not in valid:
            dominant = self._rule_pick(valid, w) if valid else None
            if decision != "FREEZE":
                notes.append("доминанта выбрана правилами (арбитр не назвал действующего агента)")
        p_dom = valid[dominant].probability if dominant in valid else None

        res = RunResult(question=q, run_id=uuid.uuid4().hex[:12], first=first, final=final,
                        weights=w, p_ensemble=p_ens, dominant=dominant, p_dominant=p_dom,
                        decision=decision, arbiter=arb, spread=spread, notes=notes)
        if save:
            self.ledger.save_run(res)
        return res

    # ── арбитр ──────────────────────────────────────────
    def _rule_pick(self, valid, w):
        return max(valid, key=lambda n: (w.get(n, 0), valid[n].confidence))

    def _rules(self, valid, current, spread, w):
        if not valid:
            return {"decision": "FREEZE", "dominant": None, "source": "правила",
                    "reasoning": "нет ни одного ответа агентов"}
        if spread is not None and spread >= FREEZE_SPREAD:
            return {"decision": "FREEZE", "dominant": current, "source": "правила",
                    "reasoning": f"разброс оценок {spread:.0%} — настоящая неопределённость"}
        best = self._rule_pick(valid, w)
        if current is None or current not in valid:
            return {"decision": "SWITCH", "dominant": best, "source": "правила",
                    "reasoning": "доминанты нет — выбран агент с наибольшим весом"}
        scores = self.ledger.agent_scores()
        bc, bb = scores.get(current, (None, 0)), scores.get(best, (None, 0))
        if bc[0] is not None and bb[0] is not None and bc[0] - bb[0] > SWITCH_MARGIN:
            return {"decision": "SWITCH", "dominant": best, "source": "правила",
                    "reasoning": f"Брайер {best} лучше доминанты на {bc[0] - bb[0]:.3f}"}
        return {"decision": "HOLD", "dominant": current, "source": "правила",
                "reasoning": "доминанта не хуже альтернатив"}

    def _arbitrate(self, q, valid, current, spread):
        w = self.weights(q.topic)
        rules = self._rules(valid, current, spread, w)
        if not self.arbiter or not valid:
            return rules
        scores = self.ledger.agent_scores()
        answers = "\n".join(f"- {n}: {f.probability:.0%} (уверенность {f.confidence:.1f}). {f.argument}"
                            for n, f in valid.items())
        track = "\n".join(f"- {n}: Брайер {scores[n][0]:.3f} по {scores[n][1]}" if n in scores
                          else f"- {n}: закрытых вопросов нет" for n in valid)
        user = ARBITER_USER.format(text=q.text, criteria=q.criteria, deadline=q.deadline,
                                   current=current or "нет", answers=answers, track=track)
        try:
            d = parse_json(self.arbiter.complete(ARBITER_SYSTEM, user))
            dec = str(d.get("decision", "")).upper()
            if dec not in ("HOLD", "SWITCH", "FREEZE"):
                raise ValueError(f"решение {dec}")
            d["decision"], d["source"], d["rules"] = dec, "ИИ", rules
            return d
        except (ProviderError, ValueError, KeyError, TypeError) as e:
            rules["note"] = f"арбитр-ИИ не ответил ({e}) — решили правила"
            return rules


def to_dict(res):
    """Итог прогона в виде словаря (для записи в таблицу)."""
    fin = res.final.get(res.dominant) if res.dominant else None
    return {
        "id": res.question.id, "run_id": res.run_id,
        "p_ensemble": res.p_ensemble, "spread": res.spread,
        "decision": res.decision, "arbiter_source": res.arbiter.get("source"),
        "dominant": res.dominant, "p_dominant": res.p_dominant,
        "dominant_argument": fin.argument if fin and fin.ok else "",
        "arbiter_reasoning": res.arbiter.get("reasoning", ""),
        "weights": res.weights,
        "agents": {n: {"first": res.first[n].probability, "final": res.final[n].probability,
                       "error": res.final[n].error} for n in res.first},
        "notes": res.notes,
    }


def summary(res):
    """Короткий отчёт о прогоне (для печати или сводки)."""
    q = res.question
    lines = [f"[{q.id}] {q.text}", f"Критерий: {q.criteria}. Срок: {q.deadline}."]
    if res.p_ensemble is not None:
        lines.append(f"Сводная оценка Dominanta X: {res.p_ensemble:.0%}"
                     + (f" (разброс агентов {res.spread:.0%})" if res.spread is not None else ""))
    lines.append(f"Решение арбитра ({res.arbiter.get('source', '?')}): {res.decision}; "
                 f"доминанта D_x: {res.dominant or '—'}"
                 + (f" — {res.p_dominant:.0%}" if res.p_dominant is not None else ""))
    if res.dominant and res.dominant in res.final and res.final[res.dominant].ok:
        lines.append(f"Довод доминанты: {res.final[res.dominant].argument}")
    if res.arbiter.get("reasoning"):
        lines.append(f"Арбитр: {res.arbiter['reasoning']}")
    lines.append("Агенты (первая → после обсуждения, вес):")
    for n in res.first:
        a, b = res.first[n], res.final[n]
        pa = f"{a.probability:.0%}" if a.ok else "—"
        pb = f"{b.probability:.0%}" if b.ok else "—"
        lines.append(f"  {n:22s} {pa:>4} → {pb:>4}   вес {res.weights.get(n, 0):.2f}")
    if res.decision == "FREEZE":
        lines.append("ВНИМАНИЕ: FREEZE — агенты сильно расходятся, вывод ненадёжен.")
    lines += [f"Примечание: {n}" for n in res.notes]
    return "\n".join(lines)


def spread_stats(values):
    return statistics.pstdev(values) if len(values) > 1 else 0.0
