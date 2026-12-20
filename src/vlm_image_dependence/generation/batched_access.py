"""Batched access."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any, cast

import torch
from transformers.cache_utils import DynamicCache

from vlm_image_dependence.generation.cached_session import (
    CachedSessionInvariantError,
    StageACacheState,
    StageBForwardEvent,
    StageBForwardPhase,
    _cache_seq_length,
    _count_vision_forwards,
    _isolated_rope_deltas,
    token_ids_sha256,
)
from vlm_image_dependence.generation.continuation import (
    _cache_layer_tensors,
    prepare_access_controller,
    stage_a_cache_digest,
)
from vlm_image_dependence.generation.gold_prefill import GoldTurnPrefillSession
from vlm_image_dependence.interventions.attention_knockout import AccessCondition
from vlm_image_dependence.interventions.phase_attention import (
    BatchedPhaseController,
    blocked_layer_summary,
    install_phase_attention_intervention,
)


def repeat_stage_a_cache(state: StageACacheState, batch_size: int) -> DynamicCache:
    """Copy every KV row without consuming or mutating the source state."""
    if batch_size < 1 or state.consumed or _cache_seq_length(state.past_key_values) != state.cache_seq_length:
        raise CachedSessionInvariantError(
            "batch needs a positive size and an unconsumed, unchanged Stage-A cache"
        )
    if type(state.past_key_values) is not DynamicCache:
        raise CachedSessionInvariantError("condition batching has only been audited with DynamicCache")
    cache = DynamicCache()
    for layer, (keys, values) in enumerate(_cache_layer_tensors(state.past_key_values)):
        if keys.shape[0] != 1 or values.shape[0] != 1 or keys.shape[-2] != state.cache_seq_length:
            raise CachedSessionInvariantError("Stage-A cache must contain exactly one unpadded transcript")
        cache.update(keys.repeat(batch_size, 1, 1, 1), values.repeat(batch_size, 1, 1, 1), layer)
    if _cache_seq_length(cache) != state.cache_seq_length:
        raise CachedSessionInvariantError("copied cache length changed")
    return cache


@torch.inference_mode()
def run_access_batch(
    *,
    session: GoldTurnPrefillSession,
    conditions: Sequence[AccessCondition],
    stage_a_batch: Mapping[str, torch.Tensor],
    templated_prompt: str,
    gold_reply_input_ids: torch.Tensor,
    stage_b_user_and_assistant_prefix_input_ids: torch.Tensor,
    expected_num_layers: int,
    max_new_tokens: int,
    assistant_header_row_count: int,
    forced_prefix_token_ids: Sequence[Sequence[int]] | None = None,
    _native_reference: bool = False,
) -> list[dict[str, Any]]:
    """Decode independent policies and stop each output/audit at its own EOS.

    Completed rows receive filler in later forwards. They cannot affect other
    rows. A fixed tensor shape keeps the GEMM schedule stable across steps.

    ``forced_prefix_token_ids`` teacher-forces each row's first outputs. A
    forced token replaces the greedy selection at its local step and is fed
    back exactly like a generated token, so masks, the generated-token counter
    and repetition history are unchanged: cutoff k still blocks from output
    k+1. Forcing a row's own greedy output therefore reproduces free decoding.
    """
    if _native_reference and any(c.query_prefill_blocked or c.assistant_decode_blocked for c in conditions):
        raise ValueError("Native reference cannot implement an intervention")
    if not conditions or max_new_tokens < 1:
        raise ValueError("conditions and token budget must be nonempty/positive")
    forced: list[list[int]] | None = None
    if forced_prefix_token_ids is not None:
        forced = [[int(token) for token in prefix] for prefix in forced_prefix_token_ids]
        if len(forced) != len(conditions):
            raise ValueError("forced prefixes must be given for every batch row")
        if any(not prefix or len(prefix) >= max_new_tokens for prefix in forced):
            raise ValueError(
                "a forced prefix must be nonempty and leave at least one freely generated output"
            )
    if getattr(session.model.config, "model_type", None) != "qwen2_5_vl":
        raise CachedSessionInvariantError("condition batching is currently audited only for Qwen2.5-VL")
    state = session.prefill_gold_stage_a(
        stage_a_batch,
        gold_reply_input_ids=gold_reply_input_ids,
        templated_prompt=templated_prompt,
    )
    digest = stage_a_cache_digest(state.past_key_values, expected_num_layers=expected_num_layers)
    prepared = [
        prepare_access_controller(
            state=state,
            condition=condition,
            stage_b_user_and_assistant_prefix_input_ids=stage_b_user_and_assistant_prefix_input_ids,
            expected_num_layers=expected_num_layers,
            assistant_header_row_count=assistant_header_row_count,
        )
        for condition in conditions
    ]
    transcript, _ = session._validate_stage_b_transcript(state, prepared[0][0], None)
    if not torch.equal(
        transcript[:, state.cache_seq_length : state.cache_seq_length + 1], state.uncached_tail_input_ids
    ):
        raise CachedSessionInvariantError("batched append must start at the exact uncached Stage-A tail")
    if state.rope_deltas.shape != (1, 1):
        raise CachedSessionInvariantError("batching requires one multimodal RoPE delta")
    if state.next_cache_position.tolist() != [state.cache_seq_length]:
        raise CachedSessionInvariantError("saved cache position does not match the Stage-A cache")
    batch_size = len(conditions)
    controller = BatchedPhaseController([entry[1] for entry in prepared])
    cache = repeat_stage_a_cache(state, batch_size)
    full_ids = transcript.repeat(batch_size, 1)
    selection_ids = full_ids
    model_ids = full_ids[:, state.cache_seq_length :]
    full_length = int(full_ids.shape[1])
    attention_mask = torch.ones_like(full_ids)
    terminal_ids = set(session.generation_policy.terminal_token_ids)
    if forced is not None and any(token in terminal_ids for prefix in forced for token in prefix):
        raise ValueError("a forced prefix cannot contain a terminal token")
    forced_agreement = [0] * batch_size
    forced_first_divergence: list[int | None] = [None] * batch_size
    filler = getattr(session.tokenizer, "pad_token_id", None)
    filler = int(filler if filler is not None else next(iter(terminal_ids), 0))
    generated: list[list[int]] = [[] for _ in conditions]
    active = [True] * batch_size
    first_logits: torch.Tensor | None = None
    first_selections: list[int] = []
    cache_before = state.cache_seq_length
    with (
        session._exclusive(),
        _count_vision_forwards(session.model) as vision_count,
        _isolated_rope_deltas(session.model, state.rope_deltas.repeat(batch_size, 1)) as rope_snapshot,
        nullcontext()
        if _native_reference
        else install_phase_attention_intervention(model=session.model, controller=controller),
    ):
        for step in range(max_new_tokens):
            position = torch.arange(cache_before, cache_before + model_ids.shape[1], device=full_ids.device)
            event = StageBForwardEvent(
                phase=StageBForwardPhase.CACHED_QUERY_APPEND
                if step == 0
                else StageBForwardPhase.ASSISTANT_DECODE,
                stage_b_local_step=step,
                cumulative_generated_step=state.stage_a_generated_tokens + step,
                cache_length_before=cache_before,
                cache_positions=tuple(position.tolist()),
            )
            controller.observe_forward(event, active)
            outputs = session.model(
                input_ids=model_ids,
                attention_mask=attention_mask,
                past_key_values=cache,
                cache_position=position,
                pixel_values=None,
                image_grid_thw=None,
                use_cache=True,
                return_dict=True,
            )
            logits = outputs.logits
            cache = outputs.past_key_values
            if logits.ndim != 3 or logits.shape[0] != batch_size or logits.shape[1] != model_ids.shape[1]:
                raise CachedSessionInvariantError("model returned incompatible batched logits")
            cache_before += int(model_ids.shape[1])
            if _cache_seq_length(cache) != cache_before:
                raise CachedSessionInvariantError(
                    "batched forward did not advance the cache by its exact input length"
                )
            scores = session._stage_b_logits_processors(
                cast(torch.LongTensor, selection_ids), logits[:, -1, :].clone()
            )
            next_tokens = torch.argmax(scores, dim=-1)
            argmax_tokens = next_tokens.tolist()
            tokens = list(argmax_tokens)
            if forced is not None:
                for index, prefix in enumerate(forced):
                    if step < len(prefix):
                        if argmax_tokens[index] == prefix[step]:
                            forced_agreement[index] += 1
                        elif forced_first_divergence[index] is None:
                            forced_first_divergence[index] = step
                        tokens[index] = prefix[step]
            if step == 0:
                first_logits = logits[:, -1, :].detach().float().cpu()
                first_selections = argmax_tokens
            for index, token in enumerate(tokens):
                if active[index]:
                    generated[index].append(token)
                    if token in terminal_ids:
                        active[index] = False
            if not any(active) or step + 1 == max_new_tokens:
                break
            model_ids = torch.tensor(
                [[token if enabled else filler] for token, enabled in zip(tokens, active, strict=True)],
                dtype=full_ids.dtype,
                device=full_ids.device,
            )
            selection_ids = torch.cat([selection_ids, model_ids], dim=1)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((batch_size, 1))], dim=1)
            del outputs, logits, scores
        rope = rope_snapshot()
    if first_logits is None or vision_count() != 0:
        raise CachedSessionInvariantError("batch must emit tokens without re-encoding the image")
    if not torch.equal(rope, state.rope_deltas.repeat(batch_size, 1)):
        raise CachedSessionInvariantError("multimodal RoPE deltas changed during batched continuation")
    if digest != stage_a_cache_digest(state.past_key_values, expected_num_layers=expected_num_layers):
        raise CachedSessionInvariantError("branching mutated the original Stage-A cache")
    audits = [{} for _ in conditions] if _native_reference else controller.finalize()
    rows = []
    for index, (condition, token_ids, audit) in enumerate(zip(conditions, generated, audits, strict=True)):
        rows.append(
            {
                "condition": condition.name,
                "generated_token_ids": token_ids,
                "generated_text": session.tokenizer.decode(token_ids, skip_special_tokens=True),
                "turn2_new_tokens": len(token_ids),
                "max_new_tokens": max_new_tokens,
                "cap_hit": len(token_ids) == max_new_tokens and token_ids[-1] not in terminal_ids,
                "first_token_selection_argmax_id": first_selections[index],
                "first_token_logits": first_logits[index : index + 1],
                "vision_encoder_calls": vision_count(),
                "stage_a": {
                    "token_sha256": state.stage_a_token_sha256,
                    "cache_digest": digest,
                    "template_sha256": state.stage_a_template_sha256,
                    "gold_reply_tokens": state.stage_a_generated_tokens,
                    "cache_seq_length": state.cache_seq_length,
                    "vision_encoder_calls": state.vision_encoder_calls,
                    "image_key_count": len(state.image_key_indices),
                },
                "turn2_transition": {
                    "full_transcript_sha256": token_ids_sha256(transcript),
                    "full_transcript_length": full_length,
                    "assistant_header_row_count": assistant_header_row_count,
                    "expected_prefill_cache_positions_match": controller.traces[index][0].cache_positions
                    == tuple(range(state.cache_seq_length, full_length)),
                },
                "attention_audit": audit,
                **({} if _native_reference else blocked_layer_summary(audit)),
                "batch_execution": {
                    "batch_size": batch_size,
                    "batch_row": index,
                    "batch_axis": "conditions_for_one_prompt",
                    "stage_a_shared": True,
                    "active_forward_count": len(controller.traces[index]),
                    "physical_forward_count": step + 1,
                    "logical_final_cache_length": full_length + len(token_ids) - 1,
                    "physical_final_cache_length": cache_before,
                    "rope_deltas": rope[index : index + 1].tolist(),
                    "repetition_penalty": session.generation_policy.repetition_penalty,
                    "terminal_token_ids": sorted(terminal_ids),
                },
            }
        )
        if forced is not None:
            prefix = forced[index]
            rows[-1]["forced_generated_prefix"] = {
                "length": len(prefix),
                "token_ids_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
                "output_starts_with_prefix": token_ids[: len(prefix)] == prefix,
                "argmax_agreement": forced_agreement[index],
                "first_argmax_divergence_step": forced_first_divergence[index],
            }
    return rows


def run_native_access_batch_reference(*, batch_size: int, **kwargs: Any) -> list[dict[str, Any]]:
    """Run the same fixed-shape cache/decode schedule with native attention.

    All rows are full access. Compare a scored full-access row at its original
    batch index against this reference; other rows cannot exchange information.
    The ordinary model attention implementation is never monkeypatched here.
    """
    if batch_size < 1:
        raise ValueError("Reference batch size must be positive")
    policy = AccessCondition("full_access", False, False, prefill_rows="assistant_header")
    return run_access_batch(conditions=[policy] * batch_size, _native_reference=True, **kwargs)


def compare_native_access_reference(actual: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Require token/cache/transcript parity and the original logit tolerance."""
    lhs, rhs = actual["first_token_logits"], reference["first_token_logits"]
    checks = {
        "tokens_equal": actual["generated_token_ids"] == reference["generated_token_ids"],
        "stage_a_equal": actual["stage_a"] == reference["stage_a"],
        "transcript_equal": actual["turn2_transition"]["full_transcript_sha256"]
        == reference["turn2_transition"]["full_transcript_sha256"],
        "first_logits_close": bool(torch.allclose(lhs, rhs, atol=0.05, rtol=0.005)),
        "no_image_reencode": actual["vision_encoder_calls"] == reference["vision_encoder_calls"] == 0,
    }
    return {
        **checks,
        "passed": all(checks.values()),
        "first_logits_bit_equal": torch.equal(lhs, rhs),
        "first_logits_max_abs_difference": float((lhs - rhs).abs().max()),
        "reference_batch_size": reference["batch_execution"]["batch_size"],
    }
