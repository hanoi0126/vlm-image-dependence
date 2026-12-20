"""CPU checks for analysis of new paired runs."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from analysis.compare import compare, conditions


class CompareTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.run_dir = Path(root.name)

    def save(self, rows: list[dict], study="format"):
        data = b"".join((json.dumps(row) + "\n").encode() for row in rows)
        settings = dict(model_id="model", study=study, depth=64, images=2, measurements=len(rows))
        complete = dict(sha256=hashlib.sha256(data).hexdigest(), rows=len(rows))
        (self.run_dir / "settings.json").write_text(json.dumps(settings))
        (self.run_dir / "results.jsonl").write_bytes(data)
        (self.run_dir / "complete.json").write_text(json.dumps(complete))

    @staticmethod
    def rows(study="format"):
        return [
            dict(
                model_id="model",
                comparison=group,
                arm=arm,
                item_id=str(i),
                image_sha256=str(i) * 64,
                strict_correct=arm in ("full", "none", "self", "irrelevant") and i == 1,
                parsed_answer="2" if arm == "target_b" else "0",
                donor_answer={"target_a": "1", "target_b": "2"}.get(arm, "0"),
            )
            for group, arms in conditions(study, 64).items()
            for arm in arms
            for i in (1, 2)
        ]

    def test_accuracy_loss(self):
        self.save(self.rows()[::-1])
        results = list(compare(self.run_dir))
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0], ("direct", "T0", 2, "accuracy_loss_pp", 50, 0, 50, 0, 100))

    def test_same_donor_for_both_arms(self):
        self.save(self.rows("swap"), "swap")
        results = [r for r in compare(self.run_dir) if r.metric == "donor_shift_pp"]
        self.assertEqual([r.estimate_pp for r in results], [0, 100, 0, 100])
        self.assertTrue(all(r.baseline_pct == 0 for r in results))

    def test_fail_closed(self):
        rows = self.rows()
        for invalid, reason in [
            (rows[:-1], "Incomplete"),
            (rows + [rows[0]], "Duplicate"),
            ([dict(rows[0], comparison="swap_before"), *rows[1:]], "Mismatched"),
            ([dict(rows[0], model_id="other"), *rows[1:]], "Mismatched"),
            ([dict(rows[0], image_sha256="f" * 64), *rows[1:]], "Inconsistent"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.save(invalid)
                list(compare(self.run_dir))

    def test_integrity(self):
        self.save(self.rows())
        path = self.run_dir / "results.jsonl"
        path.write_bytes(b" " + path.read_bytes())
        with self.assertRaisesRegex(ValueError, "digest"):
            list(compare(self.run_dir))

    def test_study_sizes(self):
        for study, size in {
            "direct": 49,
            "cot": 65,
            "format": 6,
            "descriptions": 24,
            "history": 42,
            "stages": 3,
            "swap": 10,
        }.items():
            self.assertEqual(sum(map(len, conditions(study, 64).values())), size)
        with self.assertRaisesRegex(ValueError, "table_1"):
            conditions("replay", 64)
