import json
import unittest
from pathlib import Path

from solution.metrics import compute, f1
from solution.pipeline import Assistant

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "data/schema/prediction.schema.json").read_text(encoding="utf-8"))
KB_IDS = {t["ticket_id"] for t in json.loads((ROOT / "data/tickets/past_tickets.json").read_text(encoding="utf-8"))}
KB_IDS |= {f"MOD-{m.upper()}" for m in ["finance", "inventory", "sales", "procurement", "hr_payroll"]}


def load_validator():
    import importlib.util
    spec = importlib.util.spec_from_file_location("vs", ROOT / "validation/validate_submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.validate


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = Assistant()
        cls.validate = staticmethod(load_validator())
        lines = (ROOT / "tests/extra_tickets.jsonl").read_text(encoding="utf-8").splitlines()
        cls.extra = [json.loads(l) for l in lines if l.strip().startswith("{")]
        cls.preds = [cls.bot.predict(t) for t in cls.extra]

    def test_schema(self):
        for p in self.preds:
            self.assertEqual(self.validate(p, SCHEMA), [], p["ticket_id"])

    def test_citations_exist(self):
        for p in self.preds:
            for c in p["citations"]:
                self.assertIn(c["id"], KB_IDS)

    def test_out_of_scope(self):
        by_id = {p["ticket_id"]: p for p in self.preds}
        for tid in ("T-30003", "T-30004"):
            self.assertFalse(by_id[tid]["solvable_by_ai"]["value"], tid)
            self.assertEqual(by_id[tid]["visibility"], "manual")
            self.assertIsNone(by_id[tid]["solution"])

    def test_vague_ticket_unclear(self):
        p = {p["ticket_id"]: p for p in self.preds}["T-30002"]
        self.assertFalse(p["clarity"]["is_clear"])
        self.assertTrue(p["clarity"]["missing_information"])
        self.assertTrue(p["clarity"]["suggested_rewrite"])

    def test_empty_ticket_does_not_crash(self):
        p = {p["ticket_id"]: p for p in self.preds}["T-30007"]
        self.assertFalse(p["clarity"]["is_clear"])

    def test_latency(self):
        for p in self.preds:
            self.assertLess(p["telemetry"]["latency_ms"], 15000)

    def test_f1_special_cases(self):
        self.assertEqual(f1([False, False], [False, False]), 1.0)
        self.assertEqual(f1([True, False], [False, False]), 0.0)
        self.assertAlmostEqual(f1([True, True, False], [True, False, True]), 0.5)

    def test_metric_shape(self):
        gold = [{"solvable_by_ai": True, "is_clear": True, "requires_technical_team": False,
                 "relevant_source_ids": []}]
        m = compute(gold, self.preds[:1])
        self.assertEqual(m["citation_hit_rate"], 0.0)
        self.assertEqual(set(m), {"solvability_accuracy", "clarity_f1", "technical_routing_f1",
                                  "citation_hit_rate", "avg_cost_usd_per_ticket"})


if __name__ == "__main__":
    unittest.main()
