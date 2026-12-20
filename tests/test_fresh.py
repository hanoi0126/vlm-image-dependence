"""Reference and invariant tests for the count-balanced confirmation generator."""

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import prepare_fresh as fresh


class TestFreshSet(unittest.TestCase):
    def test_target_balance_and_answers(self):
        counts = Counter()
        for index in range(100):
            objects, color, choices, key = fresh.make_scene(index)
            count = sum(o["color"] == color for o in objects)
            self.assertIn(len(objects), (6, 7))
            self.assertEqual(choices[key], str(count))
            self.assertEqual(set(choices.values()), set("12345"))
            counts[count] += 1
        self.assertEqual(counts, {1: 20, 2: 20, 3: 20, 4: 20, 5: 20})

    def test_original_inputs(self):
        with TemporaryDirectory() as directory:
            path = fresh.prepare(Path(directory))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 100)
            self.assertEqual(len({r["image_sha256"] for r in rows}), 100)
            self.assertEqual(rows[0]["question"], "How many green objects are there in the image?")
            self.assertEqual(rows[0]["choices"], dict(zip("ABCDE", "35421")))
            self.assertEqual(
                rows[0]["image_sha256"], "1485441b6d68cd5c6c2fc73dfeee96fd29f1a763abfc829f5d1d1b76fdd91552"
            )
            self.assertEqual(rows[-1]["answer"], "C")
            for row in rows:
                self.assertFalse(Path(row["image_path"]).is_absolute())
                data = (path.parent / row["image_path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["image_sha256"])
