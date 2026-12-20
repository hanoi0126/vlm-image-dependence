"""CPU checks for Qwen3-VL. Adapter tests require PyTorch; no checkpoint needed."""

import json
import tempfile
import types
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

from experiments.supplementary.qwen3_run import digest, load_jobs, make_cells, run_job
from vlm_image_dependence.datasets.prompts import score_continuation
from vlm_image_dependence.evaluation.stages import classify

try:
    import torch
except ModuleNotFoundError:
    HAS_TORCH = False
else:
    from vlm_image_dependence.models.qwen3 import AttentionState, Engine, Layout, blocked_rows

    HAS_TORCH = True


@unittest.skipUnless(HAS_TORCH, "PyTorch is optional")
class MaskTest(unittest.TestCase):
    def test_question_excludes_image_history_and_header(self):
        p = torch.arange(12)
        got = blocked_rows(p, 0, {"block_question_image_access": True}, 5, 8, 10)
        self.assertEqual(got.nonzero().flatten().tolist(), [5, 6, 7])

    def test_answer_onset_includes_header(self):
        got = blocked_rows(torch.arange(12), 0, {"answer_image_access_cutoff": 0}, 5, 8, 10)
        self.assertEqual(got.nonzero().flatten().tolist(), [8, 9, 10, 11])

    def test_token_cutoff_prediction_row(self):
        got = blocked_rows(torch.arange(15), 0, {"answer_image_access_cutoff": 3}, 5, 8, 10)
        self.assertEqual(got.nonzero().flatten().tolist(), [12, 13, 14])

    def test_layer_and_token_union(self):
        c = {"blocked_layer_start": 60, "answer_image_access_cutoff": 3}
        self.assertEqual(
            blocked_rows(torch.arange(15), 59, c, 5, 8, 10).nonzero().flatten().tolist(), [12, 13, 14]
        )
        self.assertEqual(
            blocked_rows(torch.arange(15), 60, c, 5, 8, 10).nonzero().flatten().tolist(),
            list(range(8, 15)),
        )

    def test_disjoint_row_groups(self):
        for name, want in [("question", [5, 6, 7]), ("header", [8, 9]), ("decode", [10, 11])]:
            c = {
                "row_group_layer_starts": {
                    k: (4 if k == name else None) for k in ["question", "header", "decode"]
                }
            }
            self.assertFalse(blocked_rows(torch.arange(12), 3, c, 5, 8, 10).any())
            self.assertEqual(
                blocked_rows(torch.arange(12), 4, c, 5, 8, 10).nonzero().flatten().tolist(), want
            )

    def test_cap_excludes_eos_on_last_token(self):
        item = dict(image_sha256="a" * 64, answer="A", choices={"A": "red"})
        engine = Mock()
        engine.proc.tokenizer.decode.return_value = "Answer: A"
        for eos, last, hit in [(7, 7, False), ([7, 8], 8, False), ([7, 8], 9, True), (None, 9, True)]:
            with self.subTest(eos=eos, last=last):
                engine.model.generation_config.eos_token_id = eos
                engine.generate.return_value = ([1] * 23 + [last], {})
                record = Engine.record(engine, item, None, {"decode_mode": "direct"})
                self.assertIs(record["cap_hit"], hit)

    def test_noop(self):
        self.assertFalse(blocked_rows(torch.arange(12), 63, {}, 5, 8, 10).any())


@unittest.skipUnless(HAS_TORCH, "PyTorch is optional")
class SwapTest(unittest.TestCase):
    def engine(self, pos, step):
        e = Engine.__new__(Engine)
        m = types.SimpleNamespace(layer_idx=0)
        e.attention_ids = {id(m)}

        def attention(mod, q, k, v, mask, **kwargs):
            scores = q @ k.transpose(-1, -2)
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf"))
            return (scores.softmax(-1) @ v).transpose(1, 2), None

        e.original_sdpa = attention
        e.state = AttentionState(
            layout=Layout(qstart=1, header=2, prompt=4, vfirst=0, vlast=0),
            cell={},
            pos=torch.tensor(pos),
            swap_step=step,
            donor={0: (torch.ones(1, 1, 1, 1), torch.full((1, 1, 1, 1), 9.0))},
        )
        return e, m

    def test_vision_attention_keyword_is_forwarded(self):
        e = Engine.__new__(Engine)
        e.attention_ids = set()
        seen = []
        e.original_sdpa = lambda *a, **kw: seen.append((a, kw)) or ("ok", None)
        mod = object()
        mask = object()
        self.assertEqual(e.attention(mod, 1, 2, 3, attention_mask=mask, is_causal=False), ("ok", None))
        self.assertIs(seen[0][0][4], mask)
        self.assertFalse(seen[0][1]["is_causal"])

    def test_prefill_swap_preserves_earlier_queries(self):
        e, m = self.engine([0, 1, 2, 3], 0)
        q = k = torch.ones(1, 1, 4, 1)
        v = torch.arange(4.0).view(1, 1, 4, 1)
        mask = torch.ones(1, 1, 4, 4, dtype=torch.bool).tril()
        ref = e.original_sdpa(m, q, k.clone(), v.clone(), mask)[0]
        got = e.attention(m, q, k.clone(), v, mask)[0]
        torch.testing.assert_close(got[:, :2], ref[:, :2])
        self.assertTrue((got[:, 2:] > ref[:, 2:]).all())
        self.assertEqual(v[0, 0, 0, 0].item(), 9)
        assert e.state is not None
        self.assertEqual(e.state.swapped, {0})

    def test_swap_not_before_requested_prediction(self):
        e, m = self.engine([4], 3)
        q = torch.ones(1, 1, 1, 1)
        k = v = torch.ones(1, 1, 5, 1)
        e.attention(m, q, k, v, None)
        assert e.state is not None
        self.assertEqual(e.state.swapped, set())
        e.state.pos = torch.tensor([6])
        e.attention(m, q, k, v, None)
        assert e.state is not None
        self.assertEqual(e.state.swapped, {0})

    def test_scoped_hooks_restore_after_failure(self):
        try:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        except ImportError:
            self.skipTest("Transformers is optional")
        config = types.SimpleNamespace(_attn_implementation="sdpa")

        class DummyLayer(torch.nn.Module):
            def __init__(self, cfg: types.SimpleNamespace):
                super().__init__()
                self.config = cfg

        layer = DummyLayer(config)
        engine = Engine.__new__(Engine)
        engine.layers = [types.SimpleNamespace(self_attn=layer)]
        original = ALL_ATTENTION_FUNCTIONS["sdpa"]
        old_keys = set(ALL_ATTENTION_FUNCTIONS)
        initial = torch.are_deterministic_algorithms_enabled()
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with engine.interventions():
                self.assertIs(ALL_ATTENTION_FUNCTIONS["sdpa"], original)
                self.assertNotEqual(layer.config._attn_implementation, "sdpa")
                self.assertEqual(len(layer._forward_pre_hooks), 1)
                raise RuntimeError("intentional")
        self.assertIs(layer.config, config)
        self.assertEqual(len(layer._forward_pre_hooks), 0)
        self.assertEqual(set(ALL_ATTENTION_FUNCTIONS), old_keys)
        self.assertEqual(torch.are_deterministic_algorithms_enabled(), initial)

    def test_transformers_text_layer_on_cpu(self):
        try:
            config_module = import_module("transformers.models.qwen3_vl.configuration_qwen3_vl")
            model_module = import_module("transformers.models.qwen3_vl.modeling_qwen3_vl")
        except ModuleNotFoundError:
            self.skipTest("Qwen3 requires its own Transformers environment")
        config = config_module.Qwen3VLTextConfig(
            hidden_size=16, num_attention_heads=2, num_key_value_heads=2, head_dim=8, num_hidden_layers=1
        )
        config._attn_implementation = "sdpa"
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(2)
            module = model_module.Qwen3VLTextAttention(config, layer_idx=0).eval()
            engine = Engine.__new__(Engine)
            engine.layers = [types.SimpleNamespace(self_attn=module)]
            engine.attention_ids = {id(module)}
            x = torch.randn(1, 8, 16)
            rot = torch.ones(1, 8, 8)

            def forward():
                return module(
                    x,
                    position_embeddings=(rot, torch.zeros_like(rot)),
                    attention_mask=None,
                    cache_position=torch.arange(8),
                )[0]

            original = forward()
            with engine.interventions():
                engine.state = AttentionState(
                    Layout(qstart=3, header=6, prompt=8, vfirst=1, vlast=2), cell={}
                )
                torch.testing.assert_close(original, forward())
                engine.state.cell = {"answer_image_access_cutoff": 0}
                masked = forward()
                torch.testing.assert_close(masked[:, :6], original[:, :6])
                self.assertFalse(torch.allclose(masked[:, 6:], original[:, 6:]))
            torch.testing.assert_close(original, forward())


class InputTest(unittest.TestCase):
    def test_onset_and_history(self):
        item = dict(item_id="example", question="How many?", answer_type="integer")
        cells = make_cells(item, "format")
        self.assertEqual(len(cells), 6)
        self.assertEqual({r["answer_image_access_cutoff"] for r in cells}, {0, "full"})
        self.assertEqual(len(make_cells(item, "history")), 14)
        with self.assertRaises(ValueError):
            make_cells({**item, "cells": [{"answer_image_access_cutoff": -1}]}, "custom")

    def test_custom_group_starts(self):
        item = dict(item_id="toy", question="How many?", answer_type="integer")

        def cells(groups):
            return make_cells({**item, "cells": [{"row_group_layer_starts": groups}]}, "custom")

        for value in (None, 64, -1, True, 3.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cells({"question": value})
        with self.assertRaises(ValueError):
            cells({"question": 0, "header": 64})
        pairs = cells({"question": 0, "header": None, "decode": 63})
        self.assertEqual(len(pairs), 2)
        self.assertNotIn("row_group_layer_starts", pairs[0])
        self.assertEqual(pairs[0]["blocked_layer_start"], 64)

    def test_relative_file_and_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "image.bin"
            image.write_bytes(b"image bytes")
            item = dict(
                item_id="toy",
                image_path=image.name,
                image_sha256=digest(image),
                question="Color?",
                choices={"A": "blue"},
                answer="A",
                turn_structure="single",
            )
            path = root / "toy.jsonl"
            path.write_text(json.dumps(item))
            with self.assertRaisesRegex(ValueError, "fresh, tallyqa"):
                load_jobs(path, "format")
            path.write_text(json.dumps({**item, "cells": [{}]}))
            job = load_jobs(path, "custom")[0]
            self.assertEqual(job["budget"], 256)
            image.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_jobs(path, "custom")

    def scene(self):
        return dict(
            anchor_quadrant="upper_left",
            target_color="blue",
            turn2_answer=1,
            objects=[
                dict(quadrant="upper_left", role="anchor", color="red", shape="star"),
                dict(quadrant="upper_left", role="other", color="blue", shape="circle"),
                dict(quadrant="upper_left", role="other", color="green", shape="square"),
            ],
        )

    def test_donor_answer_matches_parsed_answer_in_jsonl(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "image"
            path.write_bytes(b"image")
            item = dict(
                item_id="toy",
                image_path=str(path),
                image_sha256=digest(path),
                answer_type="integer",
                answer="1",
                choices={"0": "0", "1": "1", "2": "2"},
            )
            engine = Mock()
            engine.proc.tokenizer.decode.return_value = "a blue circle and a green square"
            engine.build.return_value.input_ids = [Mock()]
            engine.build.return_value.input_ids[0].tolist.return_value = [1]
            engine.donor_cache.return_value = ({}, engine.layout, [1])
            engine.record.return_value = {
                "generated_token_ids": [1, 2],
                **score_continuation("Answer: 0", item, "cot"),
            }
            donors = {
                kind: dict(image_path=str(path), sha256=digest(path), answer=count)
                for kind, count in [("self", 1), ("target_a", 0), ("target_b", 2), ("irrelevant", 1)]
            }
            output = Path(temp) / "result.jsonl"
            job = dict(
                id="toy",
                item=item,
                budget=256,
                kind="replay_stage_swap",
                donors=donors,
                scene=self.scene(),
                cutoffs=[],
            )
            run_job(engine, job, output)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
        swaps = [r for r in rows if "donor_answer" in r]
        self.assertEqual(len(swaps), 16)
        for row in swaps:
            self.assertIsInstance(row["donor_answer"], str)
            self.assertEqual(row["parsed_answer"] == row["donor_answer"], row["swap"] == "target_a")

    def test_stage_annotations(self):
        scene = self.scene()
        self.assertEqual(classify("a red star", scene)["cat"], "none")
        self.assertEqual(classify("a blue circle", scene)["cat"], "partial")
        self.assertEqual(classify("a blue circle and a green square", scene)["cat"], "complete")
        self.assertEqual(classify("a yellow circle", scene)["cat"], "incorrect")
