"""Check the registered designs and audit semantics without downloading weights."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from experiments.cli import items
from experiments.registry import STUDIES, conditions, plan, validate_manifest
from scripts import prepare_fresh
from vlm_image_dependence.interventions.policies import AttentionKnockout as KO
from vlm_image_dependence.models.registry import MODELS

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "inputs"


def records(name):
    return [json.loads(line) for line in (ASSETS / f"{name}.jsonl").read_text().splitlines()]


class RegistryTests(unittest.TestCase):
    def test_checkpoints(self):
        for spec in MODELS.values():
            self.assertRegex(spec.revision, "^[a-f0-9]{40}$")
            self.assertGreater(spec.depth, 0)
        self.assertEqual(MODELS["32b"].depth, 64)

    def test_entry_points_use_the_registered_studies(self):
        # The first key is the default when --study is omitted.
        expected = {
            "response_format": ("format", "direct", "cot"),
            "description_type": ("descriptions",),
            "question_access": ("replay", "history"),
            "attribute_expression": ("stages", "swap"),
        }
        seen = set()
        for folder, names in expected.items():
            entry = import_module(f"experiments.{folder}.run")
            self.assertEqual(tuple(entry.STUDIES), names)
            for name, study in entry.STUDIES.items():
                self.assertNotIn(name, seen)
                self.assertIs(STUDIES[name], study)
                seen.add(name)
        self.assertEqual(seen, set(STUDIES))

    def test_study_sizes(self):
        depth = MODELS["32b"].depth
        design = {
            "direct": ("direct", 4900),
            "format": ("fresh", 600),
            "cot": ("single", 3250),
            "descriptions": ("followup", 1200),
            "history": ("replay", 4200),
            "replay": ("replay", 800),
            "stages": ("replay", 255),
            "swap": ("replay", 790),
        }
        self.assertEqual(set(design), set(STUDIES))
        for name, (split, expected) in design.items():
            with self.subTest(name=name):
                if split == "fresh":
                    with tempfile.TemporaryDirectory() as root:
                        path = prepare_fresh.prepare(Path(root))
                        rows = [json.loads(line) for line in path.read_text().splitlines()]
                        self.assertEqual(validate_manifest(name, rows), "fresh")
                else:
                    rows = records(split)
                for row in rows:
                    # The data preparation step fills these in after rendering.
                    for image in (row, *row.get("donors", {}).values()):
                        image["image_path"] = "placeholder.png"
                count = sum(len(batch.policies) for row in rows for batch in plan(name, row, depth))
                self.assertEqual(count, expected)
                if name != "replay":
                    observed = {}
                    for row in rows:
                        for batch in plan(name, row, depth):
                            self.assertEqual(batch.run_individually, name in {"direct", "swap"})
                            observed[batch.name] = observed.get(batch.name, ()) + batch.labels
                        if observed:
                            break
                    self.assertEqual(observed, conditions(name, depth))

    def test_manifest_identity(self):
        rows = records("direct")
        self.assertEqual(validate_manifest("direct", rows), "direct")
        self.assertIn("tallyqa", STUDIES["format"].inputs)
        with self.assertRaisesRegex(ValueError, "fresh, tallyqa.*direct"):
            validate_manifest("format", rows)
        self.assertEqual(validate_manifest("format", rows, allow_custom=True), "custom")
        for other in (rows[:-1], rows[::-1], [*rows[:-1], dict(rows[-1], answer="wrong")]):
            with self.assertRaisesRegex(ValueError, "custom"):
                validate_manifest("direct", other)

    def test_choice_order_is_part_of_the_prompt(self):
        rows = records("single")
        self.assertEqual(validate_manifest("cot", rows), "single")
        rows[0]["choices"] = dict(reversed(rows[0]["choices"].items()))
        with self.assertRaisesRegex(ValueError, "custom"):
            validate_manifest("cot", rows)

    def test_replay_crosses_prefix_question_and_cutoff(self):
        row = records("replay")[0]
        combinations = {
            (s, p.question_access, p.answer_cutoff)
            for batch in plan("replay", row, MODELS["32b"].depth)
            for p, s in zip(batch.policies, batch.sources, strict=True)
            if isinstance(p, KO)
        }
        self.assertEqual(len(combinations), 8)
        row["prefixes"]["question_allowed"].pop()
        with self.assertRaises(ValueError):
            list(plan("replay", row, MODELS["32b"].depth))

    def test_layer_sweeps_follow_model_depth(self):
        for key, direct, cot in (("32b", 49, 65), ("7b", 22, 29), ("3b", 28, 37), ("internvl3-14b", 37, 49)):
            with self.subTest(model=key):
                depth = MODELS[key].depth
                self.assertEqual(len(conditions("direct", depth)["direct"]), direct)
                self.assertEqual(len(conditions("cot", depth)["cot"]), cot)

    def test_images_relative_to_manifest_and_content_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "x.png"
            image.write_bytes(b"example")
            row = {
                **records("single")[0],
                "image_path": image.name,
                "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            }
            depth = MODELS["7b"].depth
            with patch("experiments.cli.plan", wraps=plan) as planner:
                item = next(items([row.copy()], Path(folder), "cot", depth=depth))
                planner.assert_called_once_with("cot", item, depth)
            self.assertEqual(item["image_path"], str(image))
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(items([row.copy()], Path(folder), "cot", depth=depth))


@unittest.skipUnless(
    importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
    "Install the inference extra",
)
class AuditTests(unittest.TestCase):
    def test_cutoff_counts_predictions(self):
        from vlm_image_dependence.generation.runner import audit_mask

        policy = KO(False, 64).measurement(64, "sample")
        edges = dict(question_selected_edges=1, header_selected_edges=0, decode_selected_edges=0)
        self.assertFalse(audit_mask(policy, 64, edges)["answer_intervention_applied"])
        with self.assertRaisesRegex(RuntimeError, "decode"):
            audit_mask(policy, 65, edges)
        edges["decode_selected_edges"] = 2
        self.assertTrue(audit_mask(policy, 65, edges)["answer_intervention_applied"])
        with self.assertRaisesRegex(RuntimeError, "question"):
            audit_mask(KO().measurement(64, "sample"), 65, edges)

    def test_header_only(self):
        from vlm_image_dependence.generation.inputs import intervention_edges
        from vlm_image_dependence.generation.runner import audit_mask

        cell = {
            "attention_audit": {
                "phases": {
                    "cached_query_append": {
                        "selected_edge_count": 6,
                        "per_layer": {
                            "0": {"selected_edge_count": 6, "selected_query_absolute_rows": [8, 9]}
                        },
                    },
                    "assistant_decode": {"selected_edge_count": 0},
                }
            },
            "turn2_transition": {"full_transcript_length": 10, "assistant_header_row_count": 2},
        }
        edges = intervention_edges(cell)
        self.assertEqual(edges["header_selected_edges"], 6)
        policy = KO(row_group="header", layer_start=0).measurement(64, "sample")
        flags = audit_mask(policy, 2, edges)
        self.assertTrue(flags["block_answer_image_access"])
        self.assertFalse(flags["block_question_image_access"])

    def test_prompt_order(self):
        from vlm_image_dependence.generation.inputs import first_turn_question

        for row in records("followup"):
            for key in ("accurate_description", "partial_description", "unrelated_description"):
                self.assertEqual(
                    first_turn_question(row, key),
                    row["turn1_question"] + "\n\nAdditional information:\n" + row[key],
                )
