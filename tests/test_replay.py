"""Table 1 integration and adversarial input checks. No model or network needed."""

import hashlib
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from analysis.tables.table_1 import read_reference, render
from vlm_image_dependence.evaluation.paired import paired_bootstrap
from vlm_image_dependence.evaluation.replay import (
    read_correctness,
    read_replay,
    read_replay_run,
    summarize,
    write_correctness,
)
from vlm_image_dependence.models.registry import MODELS


def make_rows() -> list[dict]:
    return [
        {
            "item_id": "toy",
            "image_sha256": "a" * 64,
            "forced_prefix_source": "question_blocked" if source else "question_allowed",
            "block_question_image_access": question,
            "block_answer_image_access": cutoff,
            "answer_image_access_cutoff": 64 if cutoff else None,
            "generated_token_ids": [int(source)] * 64 + [int(question), int(cutoff)],
            "strict_correct": not (question and cutoff),
        }
        for source, question, cutoff in product((False, True), repeat=3)
    ]


class ReplayTest(unittest.TestCase):
    def test_published_table(self):
        outcomes = read_reference()
        self.assertEqual(outcomes.shape, (100, 2, 2, 2))
        self.assertEqual(outcomes.sum(axis=0).tolist(), [[[87, 81], [80, 66]], [[83, 67], [69, 33]]])
        self.assertEqual(
            summarize(outcomes),
            {
                ("allowed", "allowed"): (6, 2, 11),
                ("allowed", "blocked"): (14, 8, 21),
                ("allowed", "difference"): (8, 1, 15),
                ("blocked", "allowed"): (16, 8, 25),
                ("blocked", "blocked"): (36, 26, 46),
                ("blocked", "difference"): (20, 9, 31),
            },
        )

    def test_paired_contrast(self):
        # If the loss varies across images but is identical under the two
        # replay conditions, the paired contrast has zero uncertainty.
        x = np.zeros((2, 2, 2, 2), dtype=bool)
        x[0, :, :, 0] = True
        x[1, :, :, 1] = True
        self.assertEqual(summarize(x)["allowed", "difference"], (0, 0, 0))

    def test_invalid_contrasts(self):
        for values in [[], [[1], [2]], [np.nan], [np.inf]]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                paired_bootstrap(np.asarray(values, dtype=float))

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "results.jsonl"
            path.write_text(
                "".join(json.dumps(r) + "\n" for r in reversed(make_rows())),
                encoding="utf-8",
            )
            data = read_replay([path])
            self.assertEqual(data.tolist(), [[[[1, 1], [1, 0]], [[1, 1], [1, 0]]]])
            self.assertIn("100 [100, 100]", render(data))
            csv_path = Path(root) / "toy.csv"
            write_correctness(csv_path, data)
            np.testing.assert_array_equal(data, read_correctness(csv_path))
            with self.assertRaises(FileExistsError):
                write_correctness(csv_path, data)
            with csv_path.open("a", encoding="utf-8") as stream:
                stream.write("2,0,0,0,0,0,0,0,3\n")
            with self.assertRaisesRegex(ValueError, "sample 2"):
                read_correctness(csv_path)

    def test_completed_run(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            results = directory / "results.jsonl"
            settings = directory / "settings.json"
            complete = directory / "complete.json"
            model = MODELS["32b"]
            rows = [
                dict(row, model_id=model.model_id, comparison="replay", arm="replay") for row in make_rows()
            ]
            data = "".join(json.dumps(row) + "\n" for row in rows).encode()
            results.write_bytes(data)
            config = dict(
                study="replay",
                model_id=model.model_id,
                revision=model.revision,
                depth=model.depth,
                images=1,
                measurements=8,
                limit=1,
                max_visual_tokens=1280,
                input_set="replay",
            )

            def finish(**changes):
                settings.write_text(json.dumps({**config, **changes}))
                complete.write_text(
                    json.dumps(
                        dict(
                            settings_sha256=hashlib.sha256(settings.read_bytes()).hexdigest(),
                            sha256=hashlib.sha256(data).hexdigest(),
                            rows=8,
                        )
                    )
                )

            with self.assertRaisesRegex(ValueError, "Incomplete"):
                read_replay_run(directory)
            with self.assertRaisesRegex(ValueError, "--run"):
                read_replay([results])
            for changes, reason in [
                (dict(limit=None), "100"),
                (dict(measurements=800), "counts"),
                (dict(study="stages"), "checkpoint"),
                (dict(revision="other"), "checkpoint"),
            ]:
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                    finish(**changes)
                    read_replay_run(directory)
            finish()
            self.assertEqual(read_replay_run(directory).shape, (1, 2, 2, 2))
            settings.write_text(settings.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "Settings digest"):
                read_replay_run(directory)
            finish()
            results.write_bytes(b" " + data)
            with self.assertRaisesRegex(ValueError, "Results digest"):
                read_replay_run(directory)

    def test_reject_invalid_shards(self):
        rows = make_rows()
        cases = [
            (rows[:-1], "Incomplete"),
            (rows + [rows[0]], "Duplicate"),
            ([], "Empty"),
            ([dict(rows[0], generated_token_ids=[1] * 64), *rows[1:]], "Non-identical"),
            ([dict(rows[0], generated_token_ids=[0] * 63), *rows[1:]], "64"),
            ([dict(rows[0], answer_image_access_cutoff=0), *rows[1:]], "cutoff"),
            ([dict(rows[0], generation_selected_edges=8), *rows[1:]], "contradicts"),
            ([dict(rows[0], image_sha256="b" * 64), *rows[1:]], "Image changed"),
            ([dict(rows[0], strict_correct="False"), *rows[1:]], "boolean"),
            ([dict(rows[0], model_id="another"), *rows[1:]], "one model"),
        ]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "broken.jsonl"
            for invalid, reason in cases:
                with (
                    self.subTest(reason=reason),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    path.write_text("".join(json.dumps(r) + "\n" for r in invalid), encoding="utf-8")
                    read_replay([path])
