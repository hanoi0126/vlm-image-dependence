"""Regression checks against the paper and CPU-only cache intervention tests."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.supplementary.analyze import (
    DEFAULT_DATA,
    estimate,
    observations,
    patch_cells,
    replay_cells,
    rows,
)
from vlm_image_dependence.models.registry import MODELS


class AppendixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(DEFAULT_DATA.read_text(encoding="utf-8"))

    def test_all_inputs(self):
        for fig, cells in self.data.items():
            with self.subTest(fig=fig):
                values = list(rows(fig, cells, draws=5))
                self.assertGreaterEqual(len(values), len(cells))
                self.assertTrue(all(r[3] > 0 and -100 <= r[6] <= 100 for r in values))

    def test_confirmatory_estimates(self):
        for fig, label, n, expected in [
            ("B.1", "direct/question-L0", 100, 59),
            ("B.2", "single/partial_description/allowed/t0", 50, 26),
            ("B.4", "tallyqa/direct", 100, -1),
            ("B.4", "synthetic/cot", 100, 33),
            ("B.5", "gqa/blocked/partial_description", 50, 16),
            ("B.7", "allowed/before/target_b", 79, 84.8101),
            ("B.7", "blocked/before/knockout", 91, 35.1648),
            ("C.1", "synthetic/cot", 100, 26),
            ("C.4", "allowed/before", 66, 24.2424),
            ("C.4", "blocked/after", 66, 1.5152),
            ("C.5", "allowed/complete", 100, 42),
            ("C.6", "allowed/before/target_a", 79, 63.2911),
            ("C.9", "blocked/question_last_half", 100, 61),
            ("C.10", "prefix/allowed/color_masked", 42, 14.2857),
            ("C.10", "prefix/blocked/color_masked", 42, 23.8095),
            ("C.10", "list/blocked/counterfactual", 100, 91),
        ]:
            values = observations(self.data[fig][label])
            self.assertEqual(len(values), n)
            self.assertAlmostEqual(float(values.mean()) * 100, expected, places=4)

    def test_paired_contrasts(self):
        for fig, label, expected in [
            ("B.3", "label/blocked-allowed/t0", 17),
            ("B.6", "label/blocked-allowed/t0", 31),
            ("C.7", "same_color/blocked/partial-complete", 20),
            ("C.8", "46/withheld-stated", 20),
            ("C.9", "donor/target-outside", 16.6667),
        ]:
            result = {r[1]: r[6] for r in rows(fig, self.data[fig], draws=5)}
            self.assertAlmostEqual(result[label], expected)
        self.assertEqual(
            estimate(observations(self.data["C.10"]["list/allowed/counterfactual"])),
            (55.5, 51, 60),
        )

    def test_replay_reuse(self):
        data = replay_cells(DEFAULT_DATA.parents[1] / "table_1/correctness.csv")
        self.assertEqual(observations(data["source_allowed/replay_blocked"]).sum(), 14)

    def test_patch_reader(self):
        logits = {digit: -int(digit) for digit in "0123456"}
        records = [
            dict(
                item="image",
                revision=MODELS["32b"].revision,
                image_sha256="a" * 64,
                arm=arm,
                condition=cond,
                target="0",
                pred="0",
                logits=logits,
            )
            for arm in ("blocked", "allowed")
            for cond in (
                "unpatched",
                "self",
                "question_all",
                "question_first_half",
                "question_last_half",
                "control_suffix",
            )
        ]
        self.assertEqual(len(list(rows("C.9", patch_cells(records), draws=10))), 12)
        other = [dict(r, item="other", image_sha256="b" * 64) for r in records]
        self.assertEqual(len(patch_cells(records + other)["blocked/self"]["reference"]), 2)
        self.assertEqual(patch_cells([dict(r, planned_images=1) for r in records]), patch_cells(records))
        for broken in (
            [dict(r, planned_images=100) for r in records],
            [dict(records[0], planned_images=1), *records[1:]],
            records + [dict(r, item="copy") for r in records],
            [dict(records[0], image_sha256="b" * 64), *records[1:]],
            [dict(records[0], revision="b" * 40), *records[1:]],
            [dict(r, revision="b" * 40) for r in records],
            [{k: v for k, v in r.items() if k != "revision"} for r in records],
            [{k: v for k, v in r.items() if k != "image_sha256"} for r in records],
            [dict(r, image_sha256="not-a-digest") for r in records],
            records[:-1],
            records + records[:1],
            [dict(r, logits={**logits, "1": -5}) if r["condition"] == "self" else r for r in records],
        ):
            with self.assertRaises(ValueError):
                patch_cells(broken)

    def test_grouping(self):
        cell = {"reference": "0010", "intervention": "1101", "metric": "edited-shift"}
        np.testing.assert_array_equal(observations(cell), [1, 0])
        for ref in ("", "001", "011x"):
            with self.assertRaises(ValueError):
                observations(dict(cell, reference=ref))


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None and importlib.util.find_spec("PIL") is not None,
    "requires torch and Pillow",
)
class QuestionPatchingTests(unittest.TestCase):
    def test_verified_image(self):
        from PIL import Image

        from experiments.supplementary.question_patching import verified_image

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "image.png"
            Image.new("RGB", (1, 1), "blue").save(path)
            item = {"item_id": "toy", "image_path": path.name}
            with self.assertRaisesRegex(ValueError, "image hash"):
                verified_image(root, item)
            item["image_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            with verified_image(root, item) as image:
                self.assertEqual(image.getpixel((0, 0)), (0, 0, 255))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "image hash"):
                verified_image(root, item)

    def test_mask(self):
        import torch

        from experiments.supplementary.question_patching import attention_mask

        mask = attention_mask(3, 2, torch.tensor([1]), True, torch.float32)
        self.assertEqual((mask[0, 0] == 0).int().tolist(), [[1, 0, 1, 1, 0], [1, 0, 1, 1, 1]])

    def test_recompute_filler(self):
        import torch

        from experiments.supplementary.question_patching import patch_trials

        class Cache:
            def __init__(self):
                self.key_cache = [torch.zeros(1, 1, 1, 1) for _ in range(2)]
                self.value_cache = [torch.zeros(1, 1, 1, 1) for _ in range(2)]

            def get_seq_length(self):
                return self.key_cache[0].shape[2]

            def crop(self, stop):
                for bank in [self.key_cache, self.value_cache]:
                    for i, t in enumerate(bank):
                        bank[i] = t[:, :, :stop, :]

        def step(cache, tokens, blocked):
            for bank in [cache.key_cache, cache.value_cache]:
                for i, t in enumerate(bank):
                    x = (t[:, :, -1:, :] + 1) if blocked else torch.full_like(t[:, :, -1:, :], 7)
                    bank[i] = torch.cat([t, x], dim=2)
            return cache, torch.stack(cache.value_cache)[:, :, :, -1, :].flatten()

        common = Cache()
        paths = {(a, k): v.tolist() for a, k, v in patch_trials(common, [1], [2], [3], step)}
        self.assertEqual(len(paths), 12)
        self.assertEqual(paths["blocked", "unpatched"], [3, 3])
        self.assertEqual(paths["blocked", "question_last_half"], [3, 9])
        self.assertEqual(paths["allowed", "question_first_half"], [3, 9])
        self.assertEqual(paths["allowed", "control_suffix"], [3, 3])
        self.assertEqual(common.get_seq_length(), 1)
