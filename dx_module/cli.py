"""
Командная строка модуля.

  python -m dx_module ask "Будет ли …" --criteria "…" --deadline 2027-01-31 \
         [--topic …] [--base-rate 0.1] [--facts facts.md] [--config agents.json]
  python -m dx_module resolve Q0001 1 --evidence "ссылка"
  python -m dx_module list
  python -m dx_module report
  python -m dx_module import-radar путь/к/data     # история из радара угроз
"""

import argparse
import csv
import json
import os
import sys

from .engine import Engine, summary, to_dict
from .ledger import Ledger
from .question import Question


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    agents = [a for a in cfg["agents"] if a.get("enabled", True)]
    for a in agents:
        a.pop("enabled", None)
    arb = cfg.get("arbiter")
    if arb and not arb.pop("enabled", True):
        arb = None
    return agents, arb, cfg.get("discuss", True)


def ru_num(t):
    t = (t or "").strip().replace("\u00a0", "")
    if not t:
        return None
    pct = t.endswith("%")
    t = t.rstrip("%").replace(",", ".").rstrip(".")
    try:
        v = float(t)
    except ValueError:
        return None
    return v / 100 if pct else v


def cmd_ask(args, led):
    agents, arb, discuss = load_config(args.config)
    facts = ""
    if args.facts:
        with open(args.facts, encoding="utf-8") as f:
            facts = f.read()
    q = Question(text=args.text, criteria=args.criteria, deadline=args.deadline,
                 topic=args.topic, base_rate=args.base_rate, id=args.id)
    res = Engine(agents, led, arbiter=arb, discuss=discuss and not args.no_discuss).run(q, facts)
    if args.json:
        print(json.dumps(to_dict(res), ensure_ascii=False, indent=1))
    else:
        print(summary(res))


def cmd_resolve(args, led):
    led.resolve(args.qid, int(args.outcome), args.evidence or "", args.on)
    print(f"{args.qid}: исход {'сбылось' if int(args.outcome) else 'не сбылось'} записан")


def cmd_list(args, led):
    rows = led.open_questions()
    if not rows:
        print("Открытых вопросов нет.")
    for r in rows:
        last = led.db.execute("SELECT p_ensemble, dominant, decision FROM runs WHERE qid=? "
                              "ORDER BY ts DESC LIMIT 1", (r["id"],)).fetchone()
        tail = (f" — сводная {last['p_ensemble']:.0%}, D_x {last['dominant']}, {last['decision']}"
                if last and last["p_ensemble"] is not None else "")
        print(f"{r['id']}  до {r['deadline']}  [{r['topic']}] {r['text'][:80]}{tail}")


def cmd_report(args, led):
    print("Точность агентов по закрытым вопросам (оценка Брайера, меньше = лучше; монета 0,25):")
    sc = led.agent_scores()
    if not sc:
        print("  закрытых вопросов с прогнозами агентов пока нет")
    for a, (b, n) in sorted(sc.items(), key=lambda x: x[1][0]):
        print(f"  {a:24s} {b:.3f}  (n={n})")
    first = led.agent_scores(phase="generate")
    if first:
        d = [sc[a][0] - first[a][0] for a in sc if a in first and first[a][1] == sc[a][1]]
        if d:
            avg = sum(d) / len(d)
            print(f"  обсуждение (задержка Каминского) меняет Брайер в среднем на {avg:+.3f} "
                  f"({'помогает' if avg < 0 else 'не помогает'})")
    sysc = led.system_scores()
    for key, name in (("p_ensemble", "сводная оценка"), ("p_dominant", "доминанта D_x")):
        b, n = sysc[key]
        print(f"  {name:24s} {('%.3f' % b) if b is not None else '—'}  (n={n})")
    topics = [r[0] for r in led.db.execute("SELECT DISTINCT topic FROM questions "
                                           "WHERE outcome IS NOT NULL")]
    for t in topics:
        ts = led.agent_scores(t)
        if ts:
            best = min(ts.items(), key=lambda x: x[1][0])
            print(f"  тема «{t}»: лучший {best[0]} ({best[1][0]:.3f}, n={best[1][1]})")
    total = sum(n for _, n in sc.values()) if sc else 0
    if total < 20 * max(len(sc), 1):
        print("Данных мало — цифры предварительные.")


def cmd_import_radar(args, led):
    """Переносит прогнозы радара (prognozy.csv) и прогнозы агентов
    (prognozy_agentov.csv) в журнал модуля, чтобы точность считалась по общей истории."""
    d = args.data
    n_q = n_f = 0
    with open(os.path.join(d, "prognozy.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            q = Question(text=r["Прогноз"], criteria=r["Как проверяем"] or "см. лист «Прогнозы»",
                         deadline=r["Срок"], topic=r["Тема"], base_rate=ru_num(r["Базовая частота"]),
                         id=f"R-{r['ID']}", created=r["Дата"])
            try:
                led.add_question(q, source="radar")
            except ValueError:
                continue
            n_q += 1
            if r["Статус"] in ("сбылся", "не сбылся"):
                led.resolve(q.id, 1 if r["Статус"] == "сбылся" else 0,
                            r.get("Доказательство", ""), r["Дата итога"] or None)
            p_last = ru_num(r["Вероятность: последняя"])
            if p_last is not None:
                led.add_external_forecast(q.id, "Эталон (методика)", p_last,
                                          r["Дата итога"] or r["Дата"])
    pa = os.path.join(d, "prognozy_agentov.csv")
    if os.path.exists(pa):
        with open(pa, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = ru_num(r["Вероятность"])
                if p is None:
                    continue
                led.add_external_forecast(f"R-{r['ID прогноза']}", r["Агент"],
                                          p / 100 if p > 1 else p, r["Дата"])
                n_f += 1
    print(f"Импортировано вопросов: {n_q}, прогнозов агентов: {n_f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dx_module", description="Dominanta X — аналитический модуль")
    ap.add_argument("--ledger", default=os.environ.get("DX_LEDGER", "dx_ledger.sqlite"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="задать вопрос и получить прогноз")
    a.add_argument("text")
    a.add_argument("--criteria", required=True, help="как проверяется исход")
    a.add_argument("--deadline", required=True, help="ГГГГ-ММ-ДД")
    a.add_argument("--topic", default="общая")
    a.add_argument("--base-rate", type=float)
    a.add_argument("--facts", help="файл с фактами на сегодня")
    a.add_argument("--config", default="dx_agents.json")
    a.add_argument("--id", help="ID вопроса (для повторного прогона того же вопроса)")
    a.add_argument("--no-discuss", action="store_true", help="без фазы обсуждения")
    a.add_argument("--json", action="store_true", help="вывести итог в JSON")

    r = sub.add_parser("resolve", help="записать исход вопроса")
    r.add_argument("qid")
    r.add_argument("outcome", choices=["0", "1"])
    r.add_argument("--evidence")
    r.add_argument("--on", help="дата исхода ГГГГ-ММ-ДД")

    sub.add_parser("list", help="открытые вопросы")
    sub.add_parser("report", help="точность агентов и системы")
    i = sub.add_parser("import-radar", help="импорт истории из радара угроз")
    i.add_argument("data")

    args = ap.parse_args(argv)
    led = Ledger(args.ledger)
    {"ask": cmd_ask, "resolve": cmd_resolve, "list": cmd_list, "report": cmd_report,
     "import-radar": cmd_import_radar}[args.cmd](args, led)


if __name__ == "__main__":
    sys.exit(main())
