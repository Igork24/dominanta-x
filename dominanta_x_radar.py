"""
DOMINANTA X — адаптер к реальным данным радара (без API, без OpenCV).

Читает ежедневную выгрузку Google-таблицы «Dominanta X — радар угроз»
из папки data/ (ветка radar-archive) и прогоняет по ней цикл Dominanta X:

    OBSERVE   S(t) — признаки индекса войны в Европе и баллы «Радара» за день,
              ΔS(t) — их изменение ко вчерашнему дню;
    GENERATE  пять агентов дают интерпретацию дня и прогноз на завтра;
    SCORE     score_agent (C, U, E, Q) с весами Local / Cluster / Structural;
    ENTROPY   H(t) по разбросу уверенности, серии ошибок и потоку;
    ARBITRATE HOLD / SWITCH / FREEZE для доминанты D_x(t);
    LEARN     рейтинг агента обновляется по РЕАЛЬНОМУ исходу: сбылся ли
              его прогноз направления индекса на следующий день.

Формулы скоринга, энтропии, пороги и шаг обучения взяты из
dominanta_x_local.py. Отличие одно: в прототипе forecast_correct
имитировался (len(forecast) > 15), здесь он берётся из данных.

Если в data/ есть agenty.csv (лист «Агенты»), вместо правил-заглушек
работают виртуальные агенты: четыре независимые копии Claude с разными
настройками («Скептик», «Военный аналитик», «Политолог», «Адвокат
эскалации»), каждая из которых ежедневно ставит свои 10 признаков,
вероятности и прогноз направления индекса на завтра. Оценки по методике
(лист «Индекс Европы») служат эталоном для сравнения.

Если в data/ есть arbitr.csv (лист «Арбитр»), доминанту выбирает
арбитр-ИИ — пятая копия Claude с чек-листом из dominanta_x.py.
Арбитр-правила (пороги ниже) решает параллельно; программа сравнивает,
чья выбранная доминанта прогнозировала точнее, и ведёт рейтинг R_arb.

Если есть prognozy_agentov.csv (лист «Прогнозы агентов»), каждый агент
даёт свою вероятность по открытым прогнозам листа «Прогнозы». По закрытым
считается оценка Брайера каждого агента, из неё — веса, а из весов —
сводная оценка ансамбля (по открытым прогнозам и по войне за 12 месяцев),
которая сравнивается с эталоном. Программа пишет out/agent_feedback.md —
обратную связь каждому агенту (его точность и худшие ошибки) — и называет
кандидатов на пересмотр настройки или замену.

Отдельно считается внешний эталон — оценка Брайера по закрытым
прогнозам листа «Прогнозы» (prognozy.csv).

Запуск:
    python dominanta_x_radar.py                 # данные из ./data
    python dominanta_x_radar.py --data путь/к/data --log radar_log.json
"""

import argparse
import csv
import json
import os
from collections import OrderedDict

import numpy as np

# ─────────────────────────────────────────────
# КОНФИГУРАЦИЯ (как в dominanta_x_local.py)
# ─────────────────────────────────────────────

THRESHOLDS = {
    "error_streak_max": 3,
    "theta_H": 0.70,
    "theta_flux": 0.20,
}

WEIGHTS = {
    "Local":      {"C": 0.35, "U": 0.20, "E": 0.15, "Q": 0.30},
    "Cluster":    {"C": 0.25, "U": 0.30, "E": 0.25, "Q": 0.20},
    "Structural": {"C": 0.20, "U": 0.35, "E": 0.30, "Q": 0.15},
}

ALPHA = 0.15          # шаг обучения рейтинга R_D
SWITCH_MARGIN = 0.05  # насколько кандидат должен превзойти доминанту

SIGNS = [
    "1. Воздух НАТО", "2. Прямые столкновения", "3. Диверсии",
    "4. Военные приготовления", "5. Угрозы и ультиматумы",
    "6. Рискованные решения НАТО", "7. Ядерные сигналы",
    "8. Тупик дипломатии", "9. Раскол НАТО", "10. Война выходит за Украину",
]
RADAR_TOPICS = {
    "Украина — общая": "radar_ua",
    "Украина — Запорожская обл. и Бердянск": "radar_zp",
    "Польша и Нидерланды": "radar_plnl",
    "ИИ и цифровое сознание": "radar_ai",
}

# Агенты: у каждого своя «линза» — набор признаков S(t), которые он читает.
AGENTS = OrderedDict([
    ("A1_military", ["s1", "s2", "s10"]),          # инциденты и прямые столкновения
    ("A2_hybrid",   ["s3", "s5"]),                 # диверсии, угрозы
    ("A3_posture",  ["s4", "s7"]),                 # приготовления, ядерные сигналы
    ("A4_politics", ["s6", "s8", "s9"]),           # решения НАТО, дипломатия, раскол
    ("A5_ukraine",  ["radar_ua", "radar_zp"]),     # война в Украине (баллы радара)
])

# ─────────────────────────────────────────────
# ЧТЕНИЕ ДАННЫХ
# ─────────────────────────────────────────────

def ru_num(text):
    """'42,5' -> 42.5; '0,2%' -> 0.002; '' -> None."""
    if text is None:
        return None
    t = str(text).strip().replace("\u00a0", "").replace(" ", "")
    if not t:
        return None
    pct = t.endswith("%")
    t = t.rstrip("%").replace(",", ".")
    if t.endswith("."):
        t = t[:-1]
    try:
        v = float(t)
    except ValueError:
        return None
    return v / 100 if pct else v


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    return [dict(zip(header, r + [""] * (len(header) - len(r)))) for r in body]


def load_days(data_dir):
    """Возвращает OrderedDict: дата -> S(t) (признаки индекса + баллы радара)."""
    days = {}
    for r in read_rows(os.path.join(data_dir, "indeks_evropy.csv")):
        d = r["Дата"]
        s = {f"s{i + 1}": ru_num(r[name]) for i, name in enumerate(SIGNS)}
        s["index"] = ru_num(r["Индекс напряжённости (0–100)"])
        s["war_12m"] = ru_num(r["Война за 12 месяцев"])
        s["note"] = r.get("Что изменило оценку", "")
        days[d] = s
    for r in read_rows(os.path.join(data_dir, "radar.csv")):
        d, topic = r["Дата"], r["Тема"]
        if d in days and topic in RADAR_TOPICS:
            days[d][RADAR_TOPICS[topic]] = ru_num(r["Балл (1–50)"]) if "Балл (1–50)" in r \
                else ru_num(list(r.values())[13])
    return OrderedDict(sorted(days.items()))


def load_virtual_agents(data_dir):
    """agenty.csv -> {дата: {агент: интерпретация}}; пусто, если файла нет."""
    path = os.path.join(data_dir, "agenty.csv")
    if not os.path.exists(path):
        return {}
    out = {}
    for r in read_rows(path):
        d, name = r["Дата"], r["Агент"]
        signs = [ru_num(r[n]) for n in SIGNS]
        if not d or not name or any(v is None for v in signs):
            continue
        key = [f"s{int(x)}" for x in r["Ключевые признаки"].replace(";", ",").split(",")
               if x.strip().isdigit()]
        fdir = ru_num(r["Индекс завтра (−1/0/+1)"])
        out.setdefault(d, {})[name] = {
            "interpretation": r["Главный довод"],
            "key_signals": key or ["s1"],
            "confidence": ru_num(r["Уверенность (0–1)"]) or 0.5,
            "forecast_dir": int(fdir) if fdir is not None else 0,
            "forecast": {1: "индекс напряжённости завтра вырастет",
                         -1: "индекс напряжённости завтра снизится",
                         0: "индекс напряжённости завтра не изменится"}[int(fdir or 0)],
            "signs": signs,
            "war_30d": ru_num(r["Война за 30 дней"]),
            "war_12m": ru_num(r["Война за 12 месяцев"]),
            "clash_12m": ru_num(r["Столкновение с погибшими за 12 месяцев"]),
        }
    return out


def load_arbiter(data_dir):
    """arbitr.csv -> {дата: решение арбитра-ИИ}; пусто, если файла нет."""
    path = os.path.join(data_dir, "arbitr.csv")
    if not os.path.exists(path):
        return {}
    out = {}
    for r in read_rows(path):
        dec = r["Решение"].strip().upper()
        if r["Дата"] and dec in ("HOLD", "SWITCH", "FREEZE"):
            out[r["Дата"]] = {"decision": dec, "dominant": r["Доминанта"].strip(),
                              "confidence": ru_num(r["Уверенность (0–1)"]),
                              "flags": r["Флаги"], "reasoning": r["Обоснование"]}
    return out


def load_agent_forecasts(data_dir):
    """prognozy_agentov.csv -> {(агент, ID): [(дата, p), ...]}."""
    path = os.path.join(data_dir, "prognozy_agentov.csv")
    if not os.path.exists(path):
        return {}
    out = {}
    for r in read_rows(path):
        p = ru_num(r["Вероятность"])
        if r["Дата"] and r["Агент"] and r["ID прогноза"] and p is not None:
            if p > 1:          # «35» вместо 0,35
                p = p / 100
            out.setdefault((r["Агент"], r["ID прогноза"].strip()), []).append((r["Дата"], p))
    for v in out.values():
        v.sort()
    return out


def load_all_forecasts(data_dir):
    """Все прогнозы листа «Прогнозы»: ID -> поля (и итог y для закрытых)."""
    out = {}
    for r in read_rows(os.path.join(data_dir, "prognozy.csv")):
        st = r["Статус"]
        out[r["ID"]] = {
            "id": r["ID"], "topic": r["Тема"], "text": r["Прогноз"], "deadline": r["Срок"],
            "status": st, "closed": r["Дата итога"],
            "p_first": ru_num(r["Вероятность: первая"]),
            "p_last": ru_num(r["Вероятность: последняя"]),
            "y": 1.0 if st == "сбылся" else (0.0 if st == "не сбылся" else None),
        }
    return out


def latest_before(series, limit_date=None):
    """Последняя вероятность агента не позже даты (дата итога), иначе None."""
    vals = [p for d, p in series if not limit_date or d <= limit_date]
    return vals[-1] if vals else None


def ensemble_report(agent_fc, forecasts, agents):
    """Брайер по агентам, веса, сводная оценка и сравнение с эталоном."""
    per = {a: [] for a in agents}            # (ошибка, ID, p, y)
    ref, ens_err, closed_ids = [], [], []
    for fid, f in forecasts.items():
        if f["y"] is None:
            continue
        ps = {}
        for a in agents:
            p = latest_before(agent_fc.get((a, fid), []), f["closed"] or None)
            if p is not None:
                ps[a] = p
                per[a].append(((p - f["y"]) ** 2, fid, p, f["y"]))
        if ps:
            closed_ids.append((fid, ps))
    brier = {a: (float(np.mean([e for e, *_ in v])) if v else None, len(v)) for a, v in per.items()}
    weights = {}
    for a in agents:
        b, n = brier[a]
        weights[a] = 1.0 / (b + 0.02) if (b is not None and n >= 3) else None
    if any(w is None for w in weights.values()):
        weights = {a: 1.0 for a in agents}   # пока данных мало — равные веса
    tot = sum(weights.values())
    weights = {a: w / tot for a, w in weights.items()}

    def combine(ps):
        ws = {a: weights[a] for a in ps}
        t = sum(ws.values())
        return sum(ps[a] * ws[a] for a in ps) / t if t else None

    for fid, ps in closed_ids:
        f = forecasts[fid]
        e = combine(ps)
        ens_err.append((e - f["y"]) ** 2)
        if f["p_last"] is not None:
            ref.append((f["p_last"] - f["y"]) ** 2)
    open_rows = []
    for fid, f in forecasts.items():
        if f["status"] != "открыт":
            continue
        ps = {a: latest_before(agent_fc.get((a, fid), [])) for a in agents}
        ps = {a: p for a, p in ps.items() if p is not None}
        if ps:
            open_rows.append((fid, combine(ps), f["p_last"], min(ps.values()), max(ps.values()), f["text"]))
    return {
        "brier": brier, "weights": weights, "per": per,
        "ens_brier": (float(np.mean(ens_err)) if ens_err else None, len(ens_err)),
        "ref_brier_same": (float(np.mean(ref)) if ref else None, len(ref)),
        "open": open_rows, "combine": combine,
    }


def load_forecasts(data_dir):
    out = []
    for r in read_rows(os.path.join(data_dir, "prognozy.csv")):
        status = r["Статус"]
        if status not in ("сбылся", "не сбылся"):
            continue
        y = 1.0 if status == "сбылся" else 0.0
        out.append({
            "id": r["ID"], "topic": r["Тема"], "closed": r["Дата итога"],
            "p_first": ru_num(r["Вероятность: первая"]),
            "p_last": ru_num(r["Вероятность: последняя"]),
            "p_base": ru_num(r["Базовая частота"]),
            "y": y,
        })
    return out

# ─────────────────────────────────────────────
# OBSERVE
# ─────────────────────────────────────────────

NUMERIC_KEYS = [f"s{i}" for i in range(1, 11)] + list(RADAR_TOPICS.values())


def compute_delta(curr, prev):
    if prev is None:
        return {k: 0.0 for k in NUMERIC_KEYS}
    out = {}
    for k in NUMERIC_KEYS:
        a, b = curr.get(k), prev.get(k)
        out[k] = 0.0 if a is None or b is None else round(a - b, 3)
    return out

# ─────────────────────────────────────────────
# GENERATE — агенты-интерпретаторы (детерминированные правила)
# ─────────────────────────────────────────────

def agent_interpret(agent_id, s, delta_s):
    lens = AGENTS[agent_id]
    # признаки индекса нормируем на шкалу 0–4, баллы радара — на 1–50
    def norm(k, v):
        return v / 4.0 if k.startswith("s") else v / 50.0
    level = np.mean([norm(k, s[k]) for k in lens if s.get(k) is not None] or [0.0])
    moves = {k: delta_s.get(k, 0.0) for k in lens}
    changed = [k for k, v in moves.items() if v != 0]
    push = sum(np.sign(v) for v in moves.values())

    if push > 0:
        direction, word = 1, "эскалация"
    elif push < 0:
        direction, word = -1, "деэскалация"
    else:
        # без движения: агент экстраполирует давление уровня
        direction = 1 if level >= 0.6 else (-1 if level <= 0.25 else 0)
        word = "стабильно"

    confidence = round(min(0.95, 0.45 + 0.25 * abs(push) + 0.3 * abs(level - 0.5)), 3)
    forecast_dir = direction
    forecast = {1: "индекс напряжённости завтра вырастет",
                -1: "индекс напряжённости завтра снизится",
                0: "индекс напряжённости завтра не изменится"}[forecast_dir]
    interp = (f"{agent_id}: {word}; уровень линзы {level:.2f}; "
              f"изменились: {', '.join(changed) if changed else 'нет'}")
    return {
        "interpretation": interp,
        "key_signals": changed or lens[:1],
        "confidence": confidence,
        "forecast": forecast,
        "forecast_dir": forecast_dir,
        "level": round(float(level), 3),
    }

# ─────────────────────────────────────────────
# СКОРИНГ И ЭНТРОПИЯ (как в dominanta_x_local.py)
# ─────────────────────────────────────────────

def score_agent(interp, all_interps, delta_s, scenario_class):
    w = WEIGHTS[scenario_class]
    signals = interp.get("key_signals", [])
    C = min(len(signals) / max(len(delta_s), 1), 1.0)
    U = float(interp.get("confidence", 0.5))
    text = interp.get("interpretation", "")
    E = 1.0 / (1.0 + len(text.split()) / 25)
    my_s = set(signals)
    others_s = set()
    for ai in all_interps.values():
        others_s.update(ai.get("key_signals", []))
    Q = min(len(my_s - others_s) / max(len(my_s), 1), 1.0)
    return round(w["C"] * C + w["U"] * U + w["E"] * E + w["Q"] * Q, 4)


def compute_entropy(interps, error_streak, flux):
    confs = [v.get("confidence", 0.5) for v in interps.values()]
    div_raw = float(np.std(confs)) if len(confs) > 1 else 0.0
    div_norm = div_raw / (div_raw + 1)
    err_norm = error_streak / (error_streak + 1)
    fx_raw = max(flux - 1.0, 0.0)
    fx_norm = fx_raw / (fx_raw + 1)
    return round(0.4 * div_norm + 0.35 * err_norm + 0.25 * fx_norm, 4)


def classify(delta_s, flux):
    mag = sum(abs(v) for k, v in delta_s.items() if k.startswith("s")) \
        + sum(abs(v) for k, v in delta_s.items() if k.startswith("radar")) / 10
    if mag > 3.0 or flux > 2.0:
        return "Local"
    if mag > 0.8:
        return "Cluster"
    return "Structural"

# ─────────────────────────────────────────────
# ДВИЖОК
# ─────────────────────────────────────────────

class RadarEngine:
    def __init__(self, agent_ids=None):
        self.agent_ids = list(agent_ids or AGENTS)
        self.r_d = {a: 0.5 for a in self.agent_ids}
        self.automatism = {a: 0.0 for a in self.agent_ids}
        self.hits = {a: [0, 0] for a in self.agent_ids}   # [верно, всего] по всем агентам
        self.dominant_id = None
        self.dominant_age = 0
        self.error_streak = 0
        self.frozen = False
        self.prev_s = None
        self.prev_index = None
        self.pending = None   # прогнозы всех агентов, ждущие проверки завтрашним днём
        self.log = []
        # сравнение арбитров: [доминанта прогнозировала верно, проверок]
        self.arb_hits = {"ИИ": [0, 0], "правила": [0, 0]}
        self.r_arb = {"ИИ": 0.5, "правила": 0.5}

    def _learn(self, today_index):
        """Проверка вчерашних прогнозов по сегодняшнему факту."""
        if self.pending is None or today_index is None or self.prev_index is None:
            return None
        actual = int(np.sign(round(today_index - self.prev_index, 3)))
        report = {"actual_dir": actual, "agents": {}}
        for aid, fdir in self.pending["dirs"].items():
            if aid not in self.hits:
                continue
            ok = fdir == actual
            self.hits[aid][0] += int(ok)
            self.hits[aid][1] += 1
            report["agents"][aid] = ok
        dom = self.pending["dominant"]
        if dom and dom in report["agents"]:
            ok = report["agents"][dom]
            self.r_d[dom] = self.r_d[dom] * (1 - ALPHA) + ALPHA * (1.0 if ok else 0.0)
            if ok:
                self.automatism[dom] = min(1.0, self.automatism[dom] + 0.04)
                self.error_streak = max(0, self.error_streak - 1)
            else:
                self.automatism[dom] = max(0.0, self.automatism[dom] - 0.08)
                self.error_streak += 1
            report["dominant_ok"] = ok
        # оценка арбитров: верно ли прогнозировала выбранная каждым доминанта;
        # «не хуже остальных» — если никто из агентов не угадал, арбитр не виноват
        any_ok = any(report["agents"].values())
        report["arbiters"] = {}
        for who, pick in self.pending.get("picks", {}).items():
            if pick not in report["agents"]:
                continue
            ok = report["agents"][pick]
            self.arb_hits[who][0] += int(ok)
            self.arb_hits[who][1] += 1
            fair = ok or not any_ok
            self.r_arb[who] = self.r_arb[who] * (1 - ALPHA) + ALPHA * (1.0 if fair else 0.0)
            report["arbiters"][who] = ok
        return report

    def run_day(self, date, s, given=None, arb=None):
        """given — интерпретации виртуальных агентов за день; arb — решение арбитра-ИИ."""
        learned = self._learn(s.get("index"))
        delta_s = compute_delta(s, self.prev_s)
        prev_idx = self.prev_index
        flux = (s["index"] / prev_idx) if (prev_idx and s.get("index")) else 1.0
        self.prev_s, self.prev_index = s, s.get("index")

        if given:
            interps = {a: given[a] for a in self.agent_ids if a in given}
        else:
            interps = {a: agent_interpret(a, s, delta_s) for a in self.agent_ids}
        ids = list(interps)
        sc_class = classify(delta_s, flux)
        scores = {a: score_agent(interps[a],
                                 {k: v for k, v in interps.items() if k != a},
                                 delta_s, sc_class) for a in ids}
        # рейтинг R_D, накопленный на реальных исходах, входит в итоговый балл
        scores = {a: round(0.7 * scores[a] + 0.3 * self.r_d[a], 4) for a in ids}
        best = max(scores, key=scores.get)
        H = compute_entropy(interps, self.error_streak, flux)

        signal = sum(abs(v) for v in delta_s.values())
        flags = []
        if self.dominant_id is None:
            decision = "SWITCH"
        elif self.error_streak >= THRESHOLDS["error_streak_max"]:
            decision = "SWITCH"
            flags.append("серия ошибок доминанты")
        elif H > THRESHOLDS["theta_H"]:
            decision = "SWITCH"
            flags.append("высокая энтропия")
        elif signal == 0:
            decision = "FREEZE"     # день без изменений: доминанта не пересматривается
        elif self.dominant_id not in scores:
            decision = "SWITCH"
            flags.append("доминанта не дала оценку")
        elif best != self.dominant_id and \
                scores[best] - scores[self.dominant_id] > SWITCH_MARGIN:
            decision = "SWITCH"
            flags.append("кандидат заметно сильнее")
        else:
            decision = "HOLD"
        rule_decision = decision
        rule_pick = best if decision == "SWITCH" else self.dominant_id

        source = "правила"
        if arb and (arb["decision"] != "SWITCH" or arb["dominant"] in interps) \
                and (arb["decision"] == "SWITCH" or self.dominant_id is not None):
            decision, source = arb["decision"], "ИИ"
            new_dom = arb["dominant"] if decision == "SWITCH" else self.dominant_id
            if decision != "SWITCH" and arb["dominant"] and arb["dominant"] != self.dominant_id:
                flags.append(f"арбитр-ИИ назвал доминантой {arb['dominant']} без SWITCH — оставлена прежняя")
        else:
            new_dom = rule_pick
            if arb:
                flags.append("решение арбитра-ИИ не применимо — решили правила")

        if decision == "SWITCH":
            self.dominant_id, self.dominant_age = new_dom, 0
            self.error_streak = 0
        elif decision == "HOLD":
            self.dominant_age += 1
        self.frozen = decision == "FREEZE"

        picks = {"правила": rule_pick}
        if source == "ИИ":
            picks["ИИ"] = self.dominant_id
        self.pending = {"dominant": self.dominant_id, "picks": picks,
                        "dirs": {a: interps[a]["forecast_dir"] for a in ids}}
        rec = {
            "date": date, "index": s.get("index"), "war_12m": s.get("war_12m"),
            "delta_S": {k: v for k, v in delta_s.items() if v != 0},
            "class": sc_class, "entropy": H, "flux": round(flux, 3),
            "scores": scores, "decision": decision, "flags": flags,
            "decided_by": source, "rule_decision": rule_decision, "rule_pick": rule_pick,
            "arbiter_reasoning": (arb or {}).get("reasoning", ""),
            "dominant": self.dominant_id, "dominant_age": self.dominant_age,
            "dominant_interpretation": interps[self.dominant_id]["interpretation"],
            "dominant_forecast": interps[self.dominant_id]["forecast"],
            "checked_yesterday": learned,
        }
        self.log.append(rec)
        return rec

# ─────────────────────────────────────────────
# ВНЕШНИЙ ЭТАЛОН — оценка Брайера по закрытым прогнозам
# ─────────────────────────────────────────────

def brier_report(forecasts):
    def mean_brier(key):
        xs = [(f[key] - f["y"]) ** 2 for f in forecasts if f[key] is not None]
        return (round(float(np.mean(xs)), 3), len(xs)) if xs else (None, 0)
    return {
        "closed": len(forecasts),
        "hit_rate": round(float(np.mean([f["y"] for f in forecasts])), 3) if forecasts else None,
        "brier_first": mean_brier("p_first"),
        "brier_last": mean_brier("p_last"),
        "brier_base": mean_brier("p_base"),
        "coin": 0.25,
    }

# ─────────────────────────────────────────────

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Dominanta X на данных радара угроз")
    ap.add_argument("--data", default=os.path.join(here, "data"))
    ap.add_argument("--log", default="dominanta_x_radar_log.json")
    args = ap.parse_args()

    days = load_days(args.data)
    virtual = load_virtual_agents(args.data)
    arbiter = load_arbiter(args.data) if virtual else {}
    if virtual:
        names = []
        for d in sorted(virtual):
            names += [n for n in virtual[d] if n not in names]
        days = OrderedDict((d, s) for d, s in days.items() if d in virtual)
        engine = RadarEngine(names)
        mode = f"виртуальные агенты ({', '.join(names)})"
    else:
        engine = RadarEngine()
        mode = "правила-заглушки (agenty.csv не найден)"
    if not days:
        print("Нет дней с данными.")
        return
    print(f"Dominanta X × радар: {len(days)} дн. ({next(iter(days))} … {list(days)[-1]}); "
          f"агенты: {mode}\n")
    for date, s in days.items():
        r = engine.run_day(date, s, virtual.get(date), arbiter.get(date))
        chk = r["checked_yesterday"]
        chk_txt = ""
        if chk and "dominant_ok" in chk:
            chk_txt = f" | вчерашний прогноз доминанты: {'верно' if chk['dominant_ok'] else 'неверно'}"
        moved = ", ".join(f"{k}{v:+g}" for k, v in r["delta_S"].items()) or "нет"
        print(f"{date}  индекс {r['index']:>5}  ΔS: {moved}")
        print(f"            {r['decision']:6s} D_x={r['dominant']} (возраст {r['dominant_age']}),"
              f" H={r['entropy']:.3f}, класс {r['class']}{chk_txt}")
        print(f"            решил арбитр-{r['decided_by']}; правила выбрали бы "
              f"{r['rule_decision']} → {r['rule_pick']}")
        print(f"            прогноз доминанты: {r['dominant_forecast']}")

    print("\nТочность прогнозов направления индекса на завтра (реальные исходы):")
    for a, (ok, n) in engine.hits.items():
        rate = f"{ok / n:.0%}" if n else "—"
        print(f"  {a:18s} {ok}/{n} = {rate:>4}   R_D={engine.r_d[a]:.3f}")
    naive_ok = sum(1 for r in engine.log[1:] if r["checked_yesterday"]
                   and r["checked_yesterday"]["actual_dir"] == 0)
    naive_n = sum(1 for r in engine.log[1:] if r["checked_yesterday"])
    if naive_n:
        print(f"  {'наивный':18s} {naive_ok}/{naive_n} = {naive_ok / naive_n:.0%}"
              "   («завтра без изменений»)")

    if virtual:
        print("\nРасхождение с эталоном (оценки по методике), среднее по дням:")
        for a in engine.agent_ids:
            dif, w12, n = [], [], 0
            for d, s in days.items():
                g = virtual.get(d, {}).get(a)
                if not g:
                    continue
                ref = [s[f"s{i}"] for i in range(1, 11)]
                dif.append(np.mean([abs(x - y) for x, y in zip(g["signs"], ref)]))
                if g["war_12m"] is not None and s.get("war_12m") is not None:
                    w12.append(g["war_12m"] - s["war_12m"])
                n += 1
            print(f"  {a:18s} признаки: {np.mean(dif):.2f} балла"
                  + (f";  война за 12 мес.: {np.mean(w12) * 100:+.1f} п.п." if w12 else "")
                  + f"  (дней: {n})")

    if arbiter:
        print("\nАрбитры: верно ли прогнозировала выбранная доминанта (R_arb — «не хуже остальных»):")
        for who, (ok, n) in engine.arb_hits.items():
            rate = f"{ok / n:.0%}" if n else "—"
            print(f"  арбитр-{who:8s} {ok}/{n} = {rate:>4}   R_arb={engine.r_arb[who]:.3f}")

    agent_fc = load_agent_forecasts(args.data) if virtual else {}
    ens = None
    if agent_fc:
        ens = ensemble_report(agent_fc, load_all_forecasts(args.data), engine.agent_ids)
        print("\nПрогнозы агентов по листу «Прогнозы» (оценка Брайера по закрытым, меньше = лучше):")
        for a in engine.agent_ids:
            b, n = ens["brier"][a]
            print(f"  {a:18s} {('%.3f' % b) if b is not None else '—':>6}  (закрыто {n})  вес {ens['weights'][a]:.2f}")
        eb, en = ens["ens_brier"]
        rb, rn = ens["ref_brier_same"]
        print(f"  {'сводная оценка':18s} {('%.3f' % eb) if eb is not None else '—':>6}  (закрыто {en})")
        print(f"  {'эталон (последняя)':18s} {('%.3f' % rb) if rb is not None else '—':>6}  (те же прогнозы)")
        print(f"  {'монета':18s}  0.250")
        last = list(days)[-1]
        today = virtual.get(last, {})
        w12 = {a: g["war_12m"] for a, g in today.items() if g.get("war_12m") is not None}
        if w12:
            comb = ens["combine"](w12)
            print(f"\nСводная оценка войны за 12 мес. на {last}: {comb * 100:.1f}% "
                  f"(агенты {min(w12.values()) * 100:.1f}–{max(w12.values()) * 100:.1f}%; "
                  f"эталон {days[last]['war_12m'] * 100:.1f}%)")
        big = [r for r in ens["open"] if r[2] is not None and abs(r[1] - r[2]) >= 0.20]
        print("\nОткрытые прогнозы, где сводная оценка расходится с эталоном на 20 п.п. и больше:")
        for fid, comb, mine, lo, hi, text in sorted(big, key=lambda r: -abs(r[1] - r[2])):
            print(f"  {fid}: агенты {comb:.0%} ({lo:.0%}–{hi:.0%}), эталон {mine:.0%} — {text[:90]}")
        if not big:
            print("  нет")

        # кандидаты на пересмотр и замену
        eb = ens["ens_brier"][0]
        cands = []
        for a in engine.agent_ids:
            b, n = ens["brier"][a]
            if b is None:
                continue
            if n >= 20 and b >= 0.25:
                cands.append(f"{a}: заменить (Брайер {b:.3f} не лучше монеты после {n} прогнозов)")
            elif n >= 5 and eb is not None and b - eb >= 0.03:
                cands.append(f"{a}: пересмотреть настройку (Брайер {b:.3f} хуже сводной {eb:.3f}, n={n})")
        print("\nКандидаты на пересмотр настройки (решение — 1-го числа месяца):")
        print("  " + ("\n  ".join(cands) if cands else "нет (мало закрытых прогнозов или все в норме)"))

        # обратная связь агентам
        fb_path = os.path.join(os.path.dirname(os.path.abspath(args.log)) or ".", "agent_feedback.md")
        with open(fb_path, "w", encoding="utf-8") as f:
            f.write(f"# Обратная связь агентам на {last}\n")
            for a in engine.agent_ids:
                ok, n = engine.hits[a]
                b, bn = ens["brier"][a]
                f.write(f"\n## {a}\n")
                f.write(f"- Направление индекса на завтра: верно {ok} из {n}"
                        f"{' (наивное правило «без изменений» — ориентир)' if n else ''}\n")
                f.write(f"- Вероятности по закрытым прогнозам: Брайер "
                        f"{('%.3f' % b) if b is not None else '—'} по {bn} (монета 0,25; "
                        f"сводная оценка {('%.3f' % eb) if eb is not None else '—'})\n")
                worst = sorted(ens["per"][a], reverse=True)[:3]
                for err, fid, p, y in worst:
                    if err >= 0.16:
                        f.write(f"- Ошибка: {fid} — ты дал {p:.0%}, итог «{'сбылся' if y else 'не сбылся'}»\n")
                flags = [r for r in engine.log[-7:] if a in str(r.get("arbiter_reasoning", ""))]
                if flags:
                    f.write(f"- Арбитр упоминал тебя за последние 7 дней: "
                            f"{'; '.join(r['date'] for r in flags)}\n")
        print(f"\nОбратная связь агентам: {fb_path}")

    br = brier_report(load_forecasts(args.data))
    print("\nВнешний эталон — закрытые прогнозы листа «Прогнозы» (оценка Брайера, меньше = лучше):")
    print(f"  закрыто {br['closed']}, сбылось {br['hit_rate']:.0%}")
    for k, name in (("brier_first", "первые оценки"), ("brier_last", "последние оценки"),
                    ("brier_base", "базовая частота")):
        v, n = br[k]
        print(f"  {name:17s} {v if v is not None else '—'}  (n={n})")
    print(f"  монета            {br['coin']}")
    if len(days) < 30 or br["closed"] < 20:
        print("\n  Данных пока мало — цифры предварительные.")

    with open(args.log, "w", encoding="utf-8") as f:
        json.dump({"days": engine.log, "agent_hits": engine.hits,
                   "arbiter_hits": engine.arb_hits, "r_arb": engine.r_arb,
                   "agent_brier": ens["brier"] if ens else None,
                   "ensemble_brier": ens["ens_brier"] if ens else None,
                   "weights": ens["weights"] if ens else None,
                   "r_d": engine.r_d, "brier": br}, f, ensure_ascii=False, indent=2)
    print(f"\nЖурнал: {args.log}")


if __name__ == "__main__":
    main()
