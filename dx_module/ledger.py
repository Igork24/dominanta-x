"""Журнал модуля (SQLite): вопросы, прогнозы агентов, прогоны, исходы, точность."""

import json
import sqlite3
from datetime import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY, text TEXT, criteria TEXT, deadline TEXT, topic TEXT,
    base_rate REAL, created TEXT, outcome REAL, resolved_on TEXT, evidence TEXT, source TEXT);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, qid TEXT, ts TEXT, p_ensemble REAL, dominant TEXT,
    p_dominant REAL, decision TEXT, arbiter TEXT, weights TEXT, spread REAL);
CREATE TABLE IF NOT EXISTS forecasts (
    run_id TEXT, qid TEXT, agent TEXT, phase TEXT, p REAL, confidence REAL,
    argument TEXT, ts TEXT);
"""


def brier(p, y):
    return (p - y) ** 2


class Ledger:
    def __init__(self, path="dx_ledger.sqlite"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ── вопросы ─────────────────────────────────────────
    def add_question(self, q, source="module"):
        q.validate()
        if not q.id:
            n = self.db.execute("SELECT COUNT(*) FROM questions WHERE id LIKE 'Q%'").fetchone()[0]
            q.id = f"Q{n + 1:04d}"
        self.db.execute(
            "INSERT OR REPLACE INTO questions (id,text,criteria,deadline,topic,base_rate,created,source,"
            "outcome,resolved_on,evidence) VALUES (?,?,?,?,?,?,?,?,"
            "(SELECT outcome FROM questions WHERE id=?),(SELECT resolved_on FROM questions WHERE id=?),"
            "(SELECT evidence FROM questions WHERE id=?))",
            (q.id, q.text, q.criteria, q.deadline, q.topic, q.base_rate, q.created, source,
             q.id, q.id, q.id))
        self.db.commit()
        return q.id

    def get_question(self, qid):
        return self.db.execute("SELECT * FROM questions WHERE id=?", (qid,)).fetchone()

    def open_questions(self):
        return self.db.execute("SELECT * FROM questions WHERE outcome IS NULL ORDER BY deadline").fetchall()

    def resolve(self, qid, outcome, evidence="", on=None):
        if outcome not in (0, 1):
            raise ValueError("исход — 1 (сбылось) или 0 (не сбылось)")
        cur = self.db.execute("UPDATE questions SET outcome=?, resolved_on=?, evidence=? WHERE id=?",
                              (float(outcome), on or datetime.now().date().isoformat(), evidence, qid))
        if cur.rowcount == 0:
            raise KeyError(f"нет вопроса {qid}")
        self.db.commit()

    # ── прогоны ─────────────────────────────────────────
    def save_run(self, res):
        ts = datetime.now().isoformat(timespec="seconds")
        self.db.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
            (res.run_id, res.question.id, ts, res.p_ensemble, res.dominant, res.p_dominant,
             res.decision, json.dumps(res.arbiter, ensure_ascii=False),
             json.dumps(res.weights, ensure_ascii=False), res.spread))
        # первая оценка — фаза "generate", итоговая (после обсуждения или без него) — "final"
        for phase, phase_map in (("generate", res.first), ("final", res.final)):
            for f in phase_map.values():
                self.db.execute("INSERT INTO forecasts VALUES (?,?,?,?,?,?,?,?)",
                                (res.run_id, res.question.id, f.agent, phase, f.probability,
                                 f.confidence, f.argument if f.ok else f"ОШИБКА: {f.error}", ts))
        self.db.commit()

    def add_external_forecast(self, qid, agent, p, ts, phase="final", argument=""):
        """Прогноз из внешнего источника (например, лист «Прогнозы агентов»)."""
        run_id = f"ext:{qid}:{agent}:{ts}"
        self.db.execute("DELETE FROM forecasts WHERE run_id=? AND agent=?", (run_id, agent))
        self.db.execute("INSERT INTO forecasts VALUES (?,?,?,?,?,?,?,?)",
                        (run_id, qid, agent, phase, p, None, argument, ts))
        self.db.commit()

    def current_dominant(self, qid):
        r = self.db.execute("SELECT dominant FROM runs WHERE qid=? AND dominant IS NOT NULL "
                            "ORDER BY ts DESC LIMIT 1", (qid,)).fetchone()
        return r["dominant"] if r else None

    # ── точность ────────────────────────────────────────
    def _last_forecasts(self, phase_filter=("final",)):
        """Последний итоговый прогноз каждого агента по каждому закрытому вопросу."""
        q = ("SELECT f.qid, f.agent, f.p, q.outcome, q.topic, f.ts, q.resolved_on FROM forecasts f "
             "JOIN questions q ON q.id=f.qid WHERE q.outcome IS NOT NULL AND f.p IS NOT NULL "
             f"AND f.phase IN ({','.join('?' * len(phase_filter))}) "
             "AND (q.resolved_on IS NULL OR substr(f.ts,1,10) <= q.resolved_on) ORDER BY f.ts")
        last = {}
        for r in self.db.execute(q, phase_filter):
            last[(r["qid"], r["agent"])] = r
        return list(last.values())

    def agent_scores(self, topic=None, phase="final"):
        """{агент: (средний Брайер, число закрытых вопросов)}; phase="generate" —
        точность первых оценок (до обсуждения), чтобы видеть, помогает ли обсуждение."""
        acc = {}
        for r in self._last_forecasts((phase,)):
            if topic and r["topic"] != topic:
                continue
            acc.setdefault(r["agent"], []).append(brier(r["p"], r["outcome"]))
        return {a: (sum(v) / len(v), len(v)) for a, v in acc.items()}

    def system_scores(self):
        """Точность сводной оценки и доминанты по закрытым вопросам."""
        rows = self.db.execute(
            "SELECT r.qid, r.p_ensemble, r.p_dominant, q.outcome, r.ts FROM runs r JOIN questions q "
            "ON q.id=r.qid WHERE q.outcome IS NOT NULL ORDER BY r.ts").fetchall()
        last = {r["qid"]: r for r in rows}
        out = {}
        for key in ("p_ensemble", "p_dominant"):
            v = [brier(r[key], r["outcome"]) for r in last.values() if r[key] is not None]
            out[key] = (sum(v) / len(v), len(v)) if v else (None, 0)
        return out
