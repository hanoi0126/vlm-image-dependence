"""CPU invariants and real tiny-Qwen parity for batched interventions."""

import unittest
from dataclasses import replace
from typing import TypedDict

try:
    import torch
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLForConditionalGeneration,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "transformers"}:
        raise
    raise unittest.SkipTest("Requires the inference extra") from exc

from vlm_image_dependence.generation.batched_access import (
    compare_native_access_reference,
    repeat_stage_a_cache,
    run_access_batch,
    run_native_access_batch_reference,
)
from vlm_image_dependence.generation.cached_session import CachedSessionInvariantError
from vlm_image_dependence.generation.continuation import run_access_cell, stage_a_cache_digest
from vlm_image_dependence.generation.gold_prefill import GoldTurnPrefillSession
from vlm_image_dependence.interventions.attention_knockout import (
    image_access_condition,
    row_group_layer_condition,
)

TINY_LAYERS = 4
TINY_HEADS = 4
_TINY_PROMPT_LENGTH = 6

# Turn-2 prefix as [user question rows ..., assistant header row].  The header is
# one token so the split leaves two user rows behind, which is the smallest shape
# where "only the targeted rows" is not vacuous.
_TINY_TURN2_PREFIX = torch.tensor([[30, 31, 32]], dtype=torch.long)
_TINY_ASSISTANT_HEADER = torch.tensor([[32]], dtype=torch.long)


class _TinyTokenizer:
    eos_token_id = 63
    pad_token_id = 0

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|vision_start|>": 10, "<|vision_end|>": 11}.get(token, -1)

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        del skip_special_tokens
        return " ".join(str(token_id) for token_id in token_ids)


def _tiny_qwen(num_layers: int = TINY_LAYERS) -> Qwen2_5_VLForConditionalGeneration:
    torch.manual_seed(0)
    text_config = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": num_layers,
        "num_attention_heads": TINY_HEADS,
        "num_key_value_heads": 2,
        "max_position_embeddings": 512,
        "use_sliding_window": False,
        "attention_dropout": 0.0,
        "image_token_id": 12,
        "video_token_id": 13,
        "rope_scaling": {"type": "mrope", "mrope_section": [1, 1]},
        "pad_token_id": 0,
        "eos_token_id": 63,
        "_attn_implementation": "eager",
    }
    vision_config = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 4,
        "in_channels": 3,
        "patch_size": 2,
        "spatial_merge_size": 2,
        "temporal_patch_size": 1,
        "window_size": 4,
        "out_hidden_size": 16,
        "fullatt_block_indexes": [0],
    }
    config = Qwen2_5_VLConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_id=12,
        video_token_id=13,
        vision_start_token_id=10,
        vision_end_token_id=11,
        pad_token_id=0,
        eos_token_id=63,
        hidden_size=16,
        vocab_size=64,
    )
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    return Qwen2_5_VLForConditionalGeneration(config).eval()


def _tiny_batch() -> dict[str, torch.Tensor]:
    input_ids = torch.tensor([[1, 10, 12, 11, 20, 21]], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "pixel_values": torch.arange(48, dtype=torch.float32).reshape(4, 12) / 48.0,
        "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
    }


def conditions():
    return [
        image_access_condition(
            block_question_image_access=q,
            block_answer_image_access=True,
            answer_image_access_cutoff=t,
            blocked_layer_start=layer,
        )
        for q, t, layer in [(False, "full", 4), (True, 0, 4), (False, 1, 2), (True, 3, 2)]
    ]


class _AccessInputs(TypedDict):
    session: GoldTurnPrefillSession
    stage_a_batch: dict[str, torch.Tensor]
    templated_prompt: str
    gold_reply_input_ids: torch.Tensor
    stage_b_user_and_assistant_prefix_input_ids: torch.Tensor
    expected_num_layers: int
    assistant_header_row_count: int
    max_new_tokens: int


class BatchedAccessTest(unittest.TestCase):
    def setUp(self):
        self.model = _tiny_qwen()
        self.session = GoldTurnPrefillSession(model=self.model, tokenizer=_TinyTokenizer())
        self.kwargs = _AccessInputs(
            session=self.session,
            stage_a_batch=_tiny_batch(),
            templated_prompt="tiny",
            gold_reply_input_ids=torch.tensor([[23, 63]]),
            stage_b_user_and_assistant_prefix_input_ids=torch.tensor([[30, 31, 32]]),
            expected_num_layers=4,
            assistant_header_row_count=1,
            max_new_tokens=5,
        )

    def test_real_qwen_batch_one_two_four_and_reversed_order_match(self):
        policies = conditions()
        singles = [run_access_cell(condition=c, retain_continuation=True, **self.kwargs) for c in policies]
        for size in (1, 2, 4):
            for order in (list(range(4)), list(reversed(range(4)))):
                rows = []
                for offset in range(0, 4, size):
                    rows.extend(
                        run_access_batch(
                            conditions=[policies[i] for i in order[offset : offset + size]], **self.kwargs
                        )
                    )
                for index, actual in zip(order, rows, strict=True):
                    expected = singles[index]
                    self.assertEqual(actual["generated_token_ids"], expected["generated_token_ids"])
                    self.assertEqual(actual["stage_a"], expected["stage_a"])
                    self.assertEqual(actual["vision_encoder_calls"], 0)
                    torch.testing.assert_close(
                        actual["first_token_logits"],
                        expected["_continuation"].first_token_logits,
                        atol=1e-6,
                        rtol=1e-6,
                    )
                    for phase in ("cached_query_append", "assistant_decode"):
                        e, a = (
                            expected["attention_audit"]["phases"][phase],
                            actual["attention_audit"]["phases"][phase],
                        )
                        for field in (
                            "selected_edge_count",
                            "eligible_edge_count",
                            "selected_query_absolute_rows",
                            "forward_layer_rows",
                        ):
                            self.assertEqual(a[field], e[field])
                        for layer in range(4):
                            self.assertEqual(
                                a["per_layer"][str(layer)]["selected_query_absolute_rows"],
                                e["per_layer"][str(layer)]["selected_query_absolute_rows"],
                            )

    def test_blocked_layers_are_the_union_of_observed_masks(self):
        all_layers = list(range(TINY_LAYERS))
        policies = [
            image_access_condition(),
            row_group_layer_condition(question_from=3, num_layers=TINY_LAYERS),
            row_group_layer_condition(header_from=3, decode_from=2, num_layers=TINY_LAYERS),
            image_access_condition(
                block_answer_image_access=True, blocked_layer_start=2, answer_image_access_cutoff=3
            ),
        ]
        # Stop after two decode steps, just before the temporal cutoff.
        self.kwargs["max_new_tokens"] = 3
        prefix = [41, 42]
        singles = [
            run_access_cell(condition=c, forced_prefix_token_ids=prefix, **self.kwargs) for c in policies
        ]
        batch = run_access_batch(conditions=policies, forced_prefix_token_ids=[prefix] * 4, **self.kwargs)
        for rows in (singles, batch):
            for row, planned, actual in zip(
                rows, [[], [3], [2, 3], all_layers], [[], [3], [2, 3], [2, 3]], strict=True
            ):
                audit = row["attention_audit"]
                for record in (row, audit):
                    self.assertEqual(record["planned_blocked_layer_indices"], planned)
                    self.assertEqual(record["planned_blocked_layer_count"], len(planned))
                    self.assertEqual(record["blocked_layer_indices"], actual)
                    self.assertEqual(record["blocked_layer_count"], len(actual))
                self.assertEqual(audit["blocks_every_layer"], actual == all_layers)
            decode = rows[-1]["attention_audit"]["phases"]["assistant_decode"]
            self.assertEqual(decode["planned_blocked_layer_count"], 4)
            self.assertEqual(decode["blocked_layer_count"], 2)

    def test_eos_before_cutoff_never_counts_scheduled_layers_as_blocked(self):
        policy = image_access_condition(block_answer_image_access=True, answer_image_access_cutoff=2)

        def stop_early(_model, _args, kwargs, output):
            if kwargs.get("pixel_values") is None:
                output.logits.fill_(-100)
                output.logits[:, -1, 63] = 100
                # Keep the second row alive so that it reaches the cutoff.
                if output.logits.shape[0] > 1:
                    output.logits[1, -1, 41] = 200
            return output

        single = self._hooked(stop_early, lambda: run_access_cell(condition=policy, **self.kwargs))
        early, late = self._hooked(
            stop_early, lambda: run_access_batch(conditions=[policy, policy], **self.kwargs)
        )
        for row in (single, early):
            self.assertEqual(row["generated_token_ids"], [63])
            self.assertEqual(row["planned_blocked_layer_count"], TINY_LAYERS)
            self.assertEqual(row["blocked_layer_count"], 0)
            self.assertFalse(row["attention_audit"]["blocks_every_layer"])
            decode = row["attention_audit"]["phases"]["assistant_decode"]
            self.assertTrue(decode["planned_blocked"])
            self.assertFalse(decode["blocked"])
            self.assertEqual(decode["blocked_layer_count"], 0)
        self.assertEqual(late["blocked_layer_count"], TINY_LAYERS)
        self.assertTrue(late["attention_audit"]["blocks_every_layer"])

    def test_eos_and_cap_are_per_row_and_finished_rows_are_not_audited(self):
        steps = []

        def choose_tokens(_model, _args, kwargs, output):
            if kwargs.get("pixel_values") is not None:
                return output
            step = len(steps)
            steps.append(kwargs["input_ids"].clone())
            output.logits.fill_(-100)
            # Row zero terminates immediately, one on step 2, two hits cap,
            # three emits EOS at the cap and therefore must not be cap_hit.
            stops = [0, 2, 99, 4]
            for index, stop in enumerate(stops):
                output.logits[index, -1, 63 if step >= stop else 40 + index] = 100
            return output

        handle = self.model.register_forward_hook(choose_tokens, with_kwargs=True)
        try:
            rows = run_access_batch(conditions=conditions(), **self.kwargs)
        finally:
            handle.remove()
        self.assertEqual([r["turn2_new_tokens"] for r in rows], [1, 3, 5, 5])
        self.assertEqual([r["cap_hit"] for r in rows], [False, False, True, False])
        self.assertEqual([r["batch_execution"]["active_forward_count"] for r in rows], [1, 3, 5, 5])
        self.assertEqual([r["attention_audit"]["assistant_decode_event_count"] for r in rows], [0, 2, 4, 4])
        self.assertTrue(all(int(tokens[0, 0]) == 0 for tokens in steps[1:]))

    def test_cache_copies_are_independent_and_source_remains_reusable(self):
        state = self.session.prefill_gold_stage_a(
            _tiny_batch(), gold_reply_input_ids=torch.tensor([[23, 63]])
        )
        before = stage_a_cache_digest(state.past_key_values)
        copied = repeat_stage_a_cache(state, 4)
        original_other = copied.key_cache[0][1].clone()
        copied.key_cache[0][0].fill_(123)
        torch.testing.assert_close(copied.key_cache[0][1], original_other, rtol=0, atol=0)
        self.assertEqual(stage_a_cache_digest(state.past_key_values), before)
        self.assertFalse(state.consumed)
        with self.assertRaises(CachedSessionInvariantError):
            repeat_stage_a_cache(replace(state, consumed=True), 2)
        with self.assertRaises(CachedSessionInvariantError):
            repeat_stage_a_cache(state, 0)

    def test_repetition_penalty_uses_each_rows_own_history(self):
        config = self.model.generation_config
        if config is None:
            self.fail("The tiny model must expose a generation configuration")
        config.repetition_penalty = 2.0
        self.session = GoldTurnPrefillSession(model=self.model, tokenizer=_TinyTokenizer())
        self.kwargs.update(session=self.session, max_new_tokens=3)
        step = [0]

        def score_tokens(_model, _args, kwargs, output):
            if kwargs.get("pixel_values") is not None:
                return output
            output.logits.fill_(-100)
            if step[0] == 0:
                for index in range(4):
                    output.logits[index, -1, 40 + index] = 10
            else:
                output.logits[:, -1, 40] = 10
                output.logits[:, -1, 50] = 6
            step[0] += 1
            return output

        handle = self.model.register_forward_hook(score_tokens, with_kwargs=True)
        try:
            rows = run_access_batch(conditions=conditions(), **self.kwargs)
        finally:
            handle.remove()
        self.assertEqual(rows[0]["generated_token_ids"], [40, 50, 40])
        self.assertEqual(rows[1]["generated_token_ids"], [41, 40, 50])

    def test_full_row_in_mixed_batch_matches_native_attention(self):
        full = image_access_condition()
        policies = [full, *conditions()[1:]]
        actual = run_access_batch(conditions=policies, **self.kwargs)
        reference = run_native_access_batch_reference(batch_size=4, **self.kwargs)
        self.assertTrue(compare_native_access_reference(actual[0], reference[0])["passed"])
        self.assertEqual(reference[0]["attention_audit"], {})
        self.assertFalse(
            compare_native_access_reference({**actual[0], "generated_token_ids": [999]}, reference[0])[
                "passed"
            ]
        )
        with self.assertRaisesRegex(ValueError, "intervention"):
            run_access_batch(conditions=policies, _native_reference=True, **self.kwargs)

    def _hooked(self, choose, run):
        handle = self.model.register_forward_hook(choose, with_kwargs=True)
        try:
            return run()
        finally:
            handle.remove()

    def test_forcing_each_rows_own_greedy_output_reproduces_free_decoding(self):
        steps = []

        def varied(_model, _args, kwargs, output):
            if kwargs.get("pixel_values") is not None:
                return output
            step = len(steps)
            steps.append(step)
            output.logits.fill_(-100)
            for index in range(output.logits.shape[0]):
                output.logits[index, -1, 63 if step >= 4 else 40 + 4 * step + index] = 100
            return output

        for choose in (None, varied):
            with self.subTest(hooked=choose is not None):
                steps.clear()
                free_run = lambda: run_access_batch(conditions=conditions(), **self.kwargs)  # noqa: E731
                free = self._hooked(choose, free_run) if choose else free_run()
                prefixes = [row["generated_token_ids"][:3] for row in free]
                steps.clear()

                def forced_run():
                    return run_access_batch(
                        conditions=conditions(), forced_prefix_token_ids=prefixes, **self.kwargs
                    )  # noqa: E731

                forced = self._hooked(choose, forced_run) if choose else forced_run()
                for plain, teacher in zip(free, forced, strict=True):
                    self.assertNotIn("forced_generated_prefix", plain)
                    for field in (
                        "generated_token_ids",
                        "attention_audit",
                        "stage_a",
                        "turn2_transition",
                        "batch_execution",
                    ):
                        self.assertEqual(teacher[field], plain[field])
                    torch.testing.assert_close(
                        teacher["first_token_logits"], plain["first_token_logits"], rtol=0, atol=0
                    )
                    self.assertEqual(
                        teacher["first_token_selection_argmax_id"], plain["first_token_selection_argmax_id"]
                    )
                    record = teacher["forced_generated_prefix"]
                    self.assertEqual((record["length"], record["argmax_agreement"]), (3, 3))
                    self.assertIsNone(record["first_argmax_divergence_step"])
                    self.assertTrue(record["output_starts_with_prefix"])

    def test_forced_tokens_do_not_move_the_answer_cutoff(self):
        steps = []

        def prefer(_model, _args, kwargs, output):
            if kwargs.get("pixel_values") is not None:
                return output
            step = len(steps)
            steps.append(step)
            output.logits.fill_(-100)
            output.logits[:, -1, 63 if step >= 4 else 50] = 100
            return output

        free = self._hooked(prefer, lambda: run_access_batch(conditions=conditions(), **self.kwargs))
        steps.clear()
        forced = self._hooked(
            prefer,
            lambda: run_access_batch(
                conditions=conditions(), forced_prefix_token_ids=[[41, 42]] * 4, **self.kwargs
            ),
        )
        structural = (
            "selected_edge_count",
            "eligible_edge_count",
            "selected_query_absolute_rows",
            "forward_layer_rows",
            "blocked",
        )
        for plain, teacher in zip(free, forced, strict=True):
            self.assertEqual(plain["generated_token_ids"], [50, 50, 50, 50, 63])
            self.assertEqual(teacher["generated_token_ids"], [41, 42, 50, 50, 63])
            self.assertEqual(teacher["first_token_selection_argmax_id"], 50)
            record = teacher["forced_generated_prefix"]
            self.assertEqual((record["argmax_agreement"], record["first_argmax_divergence_step"]), (0, 0))
            for key in (
                "blocked_query_absolute_positions",
                "decode_start_steps_by_layer",
                "assistant_decode_event_count",
            ):
                self.assertEqual(teacher["attention_audit"][key], plain["attention_audit"][key])
            for phase in ("cached_query_append", "assistant_decode"):
                for field in structural:
                    self.assertEqual(
                        teacher["attention_audit"]["phases"][phase][field],
                        plain["attention_audit"]["phases"][phase][field],
                    )
                for layer in range(4):
                    self.assertEqual(
                        teacher["attention_audit"]["phases"][phase]["per_layer"][str(layer)][
                            "selected_query_absolute_rows"
                        ],
                        plain["attention_audit"]["phases"][phase]["per_layer"][str(layer)][
                            "selected_query_absolute_rows"
                        ],
                    )

    def test_forced_prefix_enters_repetition_history(self):
        config = self.model.generation_config
        if config is None:
            self.fail("The tiny model must expose a generation configuration")
        config.repetition_penalty = 2.0
        self.session = GoldTurnPrefillSession(model=self.model, tokenizer=_TinyTokenizer())
        self.kwargs.update(session=self.session, max_new_tokens=3)

        def score_tokens(_model, _args, kwargs, output):
            if kwargs.get("pixel_values") is not None:
                return output
            output.logits.fill_(-100)
            output.logits[:, -1, 40] = 10
            output.logits[:, -1, 50] = 6
            return output

        rows = self._hooked(
            score_tokens,
            lambda: run_access_batch(
                conditions=conditions(), forced_prefix_token_ids=[[40], [41], [40], [41]], **self.kwargs
            ),
        )
        # A forced 40 is penalized in later steps exactly like a generated 40.
        self.assertEqual(
            [r["generated_token_ids"] for r in rows], [[40, 50, 40], [41, 40, 50], [40, 50, 40], [41, 40, 50]]
        )

    def test_forced_prefix_is_validated(self):
        for prefixes, message in [
            ([[40]] * 3, "every batch row"),
            ([[40, 63]] * 4, "terminal"),
            ([[40] * 5] * 4, "freely generated"),
            ([[]] * 4, "freely generated"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                run_access_batch(conditions=conditions(), forced_prefix_token_ids=prefixes, **self.kwargs)

    def test_native_reference_forces_the_same_prefix(self):
        policies = [image_access_condition(), *conditions()[1:]]
        prefixes = [[41, 42], [43], [44, 45], [46]]
        actual = run_access_batch(conditions=policies, forced_prefix_token_ids=prefixes, **self.kwargs)
        reference = run_native_access_batch_reference(
            batch_size=4, forced_prefix_token_ids=prefixes, **self.kwargs
        )
        self.assertEqual(reference[0]["generated_token_ids"][:2], [41, 42])
        self.assertTrue(compare_native_access_reference(actual[0], reference[0])["passed"])
        free_reference = run_native_access_batch_reference(batch_size=4, **self.kwargs)
        self.assertFalse(compare_native_access_reference(actual[0], free_reference[0])["tokens_equal"])

    def test_bad_inputs_fail_closed_and_restore_model(self):
        original = self.model.model.rope_deltas
        bad_batch = _tiny_batch()
        bad_batch["attention_mask"][0, 0] = 0
        invalid = self.kwargs.copy()
        invalid["stage_a_batch"] = bad_batch
        with self.assertRaises(CachedSessionInvariantError):
            run_access_batch(conditions=conditions(), **invalid)
        with self.assertRaises(ValueError):
            run_access_batch(conditions=[], **self.kwargs)
        self.assertIs(self.model.model.rope_deltas, original)


class InternVLTilingTest(unittest.TestCase):
    def test_paper_tile_count_at_aspect_ratio_tie(self):
        from PIL import Image

        from vlm_image_dependence.models.tiling import _dynamic_preprocess

        for width, count in ((599, 1), (600, 1), (601, 3)):
            with self.subTest(width=width):
                image = Image.new("RGB", (width, 400))
                tiles = _dynamic_preprocess(image, max_num=4, use_thumbnail=True)
                self.assertEqual(len(tiles), count)


if __name__ == "__main__":
    unittest.main()
