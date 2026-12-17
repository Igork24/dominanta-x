"""Тесты аналитического модуля (без сети: заглушки и файловый поставщик).

Запуск: python -m unittest discover -s tests
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dx_module import Engine, Ledger, Question  # noqa: E402
from dx_module.engine import parse_json, summary  # noqa: E402
from dx_module.providers import ProviderError, AnthropicProvider  # noqa: E402

MOCKS = [
    {"name": "A", "provider": "mock", "probability": 0.20, "shift_on_discuss": 0.05},
    {"name": "B", "provider": "mock", "probability": 0.30},
    {"name": "C", "provider": "mock", "probability": 0.60, "shift_on_discuss": -0.10},
]


def q(**kw):
    base = dict(text="Будет ли событие X?", criteria="официальное сообщение", deadline="2027-01-31",
                topic="тест")
    base.update(kw)
    return Question(**base)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.led = Ledger(os.path.join(self.tmp.name, "l.sqlite"))

    def tearDown(self):
        self.led.db.close()
        self.tmp.cleanup()

    def test_full_cycle_rules_arbiter(self):
        res = Engine(MOCKS, self.led).run(q(), "факты")
        self.assertEqual(res.question.id, "Q0001")
        self.assertAlmostEqual(res.first["A"].probability, 0.20)
        self.assertAlmostEqual(res.final["A"].probability, 0.25)   # пересмотр в обсуждении
        self.assertAlmostEqual(res.final["C"].probability, 0.50)
        self.assertTrue(0.25 < res.p_ensemble < 0.50)
        self.assertEqual(res.decision, "SWITCH")                    # доминанты ещё не было
        self.assertIn(res.dominant, ("A", "B", "C"))
        self.assertIn("Сводная оценка", summary(res))

    def test_second_run_holds_dominant(self):
        e = Engine(MOCKS, self.led)
        r1 = e.run(q(id="Q-H"))
        r2 = e.run(q(id="Q-H"))
        self.assertEqual(r2.decision, "HOLD")
        self.assertEqual(r2.dominant, r1.dominant)

    def test_freeze_on_large_spread(self):
        wide = [{"name": "A", "provider": "mock", "probability": 0.05},
                {"name": "B", "provider": "mock", "probability": 0.90}]
        res = Engine(wide, self.led, discuss=False).run(q())
        self.assertEqual(res.decision, "FREEZE")

    def test_learning_changes_weights(self):
        e = Engine(MOCKS, self.led, discuss=False)
        for i in range(4):
            r = e.run(q(id=f"Q-L{i}"))
            self.led.resolve(r.question.id, 0)   # событие не произошло — точнее всех A (20%)
        w = e.weights()
        self.assertGreater(w["A"], w["C"])
        sc = self.led.agent_scores()
        self.assertLess(sc["A"][0], sc["C"][0])
        self.assertEqual(sc["A"][1], 4)

    def test_agent_failure_is_reported_not_fatal(self):
        bad = MOCKS[:2] + [{"name": "D", "provider": "anthropic", "model": "x",
                            "api_key_env": "DX_TEST_MISSING_KEY"}]
        os.environ.pop("DX_TEST_MISSING_KEY", None)
        res = Engine(bad, self.led).run(q())
        self.assertFalse(res.first["D"].ok)
        self.assertTrue(any("D" in n for n in res.notes))
        self.assertIsNotNone(res.p_ensemble)

    def test_file_provider_and_ai_arbiter(self):
        answers = {
            "Скептик|generate": {"probability": 0.1, "argument": "база низкая"},
            "Скептик|discuss": {"probability": 0.12, "argument": "чуть выше"},
            "Политолог|generate": "```json\n{\"probability\": 40, \"argument\": \"переговоры\"}\n```",
            "Политолог|discuss": {"probability": 0.35, "argument": "учёл базу"},
        }
        path = os.path.join(self.tmp.name, "answers.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(answers, f, ensure_ascii=False)
        agents = [{"name": n, "provider": "file", "path": path} for n in ("Скептик", "Политолог")]
        arb_path = os.path.join(self.tmp.name, "arb.json")
        with open(arb_path, "w", encoding="utf-8") as f:
            json.dump({"arbiter|generate": {"decision": "SWITCH", "dominant": "Политолог",
                                            "confidence": 0.7, "reasoning": "тест"}}, f,
                      ensure_ascii=False)
        res = Engine(agents, self.led, arbiter={"provider": "file", "path": arb_path}).run(q())
        self.assertAlmostEqual(res.first["Политолог"].probability, 0.40)   # «40» → 0,40
        self.assertEqual(res.dominant, "Политолог")
        self.assertEqual(res.arbiter["source"], "ИИ")

    def test_file_provider_per_question(self):
        path = os.path.join(self.tmp.name, "a.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"V1|X|generate": {"probability": 0.8}, "V2|X|generate": {"probability": 0.1},
                       "V1|Y|generate": {"probability": 0.7}, "V2|Y|generate": {"probability": 0.2}}, f)
        agents = [{"name": n, "provider": "file", "path": path} for n in ("X", "Y")]
        e = Engine(agents, self.led, discuss=False)
        r1, r2 = e.run(q(id="V1")), e.run(q(id="V2"))
        self.assertGreater(r1.p_ensemble, 0.7)
        self.assertLess(r2.p_ensemble, 0.2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Engine(MOCKS, self.led).run(q(criteria=" "))
        with self.assertRaises(ValueError):
            Engine(MOCKS, self.led).run(q(deadline="31.01.2027"))


class ParseTests(unittest.TestCase):
    def test_parse_json_variants(self):
        self.assertEqual(parse_json('Ответ: {"a": {"b": 1}} конец')["a"]["b"], 1)
        with self.assertRaises(ValueError):
            parse_json("нет json")

    def test_missing_key(self):
        os.environ.pop("DX_TEST_MISSING_KEY", None)
        with self.assertRaises(ProviderError):
            AnthropicProvider(model="x", api_key_env="DX_TEST_MISSING_KEY").complete("s", "u")


if __name__ == "__main__":
    unittest.main()
