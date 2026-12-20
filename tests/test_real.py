"""Checks on the real-image protocol without downloading any datasets."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import prepare_real as real


class TestRealInputs(unittest.TestCase):
    def test_disjoint_unique_images(self):
        seen = set()
        for dataset, n in [("gqa", 50), ("tallyqa", 100)]:
            with (real.INDEX_DIR / f"{dataset}.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), n)
            self.assertEqual(len({r["image_sha256"] for r in rows}), n)
            for row in rows:
                self.assertRegex(row["image_id"], r"^\d+$")
                self.assertRegex(row["image_sha256"], r"^[a-f0-9]{64}$")
                self.assertNotIn(row["image_id"], seen)
                seen.add(row["image_id"])

    def test_partial_keeps_relations_and_non_color_attributes(self):
        obj = {
            "name": "box",
            "attributes": ["dark blue", "small", "striped"],
            "x": 1,
            "y": 2,
            "w": 3,
            "h": 4,
            "relations": [{"name": "on", "object": "2"}],
        }
        graph = {"objects": {"1": obj}}
        partial = real.describe(graph, partial=True)
        self.assertIn("attributes=dark blue, small, striped;", real.describe(graph))
        self.assertIn("attributes=small; box=(1,2,3,4).", partial)
        self.assertIn("Object 1 -- on --> Object 2.", partial)
        self.assertNotIn("blue", partial)

    def test_distractors(self):
        choices = real.gqa_choices("1234", "pink")
        self.assertEqual(list(choices), list("ABCDE"))
        self.assertEqual(len(set(choices.values())), 5)
        self.assertIn("pink", choices.values())
        self.assertEqual(choices, real.gqa_choices("1234", "pink"))

    def test_tallyqa_integer_and_image_identity(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "question_id": 1,
                            "issimple": True,
                            "image": "source/42.jpg",
                            "question": "How many boxes?",
                            "answer": 2,
                        }
                    ]
                )
            )
            index = [{"image_id": "42", "question_id": "1"}]
            (row,) = real.tally_items(index, path)
            self.assertEqual((row["answer_type"], row["answer"]), ("integer", "2"))
            index[0]["image_id"] = "43"
            with self.assertRaises(ValueError):
                list(real.tally_items(index, path))
