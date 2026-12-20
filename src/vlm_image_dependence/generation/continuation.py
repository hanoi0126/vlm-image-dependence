"""Continuation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vlm_image_dependence.generation.cached_session import (
    StageACacheState,
    _cache_kv_lists,
    compare_no_mask_parity,
    extract_image_kv,
    token_ids_sha256,
)
from vlm_image_dependence.generation.gold_prefill import GoldTurnPrefillSession
from vlm_image_dependence.interventions.attention_knockout import (
    AccessCondition,
    layer_token_mask_plan,
    select_prefill_rows,
)
from vlm_image_dependence.interventions.phase_attention import (
    DelayedDemandPhaseController,
    blocked_layer_summary,
    install_phase_attention_intervention,
)

CACHE_DIGEST_ALGORITHM = "kv-uint8-marginal-sums-sha256-v1"


def _cache_layer_tensors(cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per-layer (keys, values) of a Transformers cache, across API versions."""
    keys = getattr(cache, "key_cache", None)
    values = getattr(cache, "value_cache", None)
    if isinstance(keys, (list, tuple)) and isinstance(values, (list, tuple)):
        return [(key, value) for key, value in zip(keys, values, strict=True)]
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (list, tuple)) and layers:
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in layers:
            key = getattr(layer, "keys", None)
            value = getattr(layer, "values", None)
            if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
                raise TypeError("cache layer does not expose key/value tensors")
            pairs.append((key, value))
        return pairs
    raise ValueError("past_key_values does not expose per-layer key/value tensors")


def _cache_tensor_marginals(tensor: torch.Tensor) -> bytes:
    """Summarize the raw bytes with reproducible integer sums.

    Any single-bit change alters the total. Several changes can cancel in
    every marginal, so equality of these summaries does not prove identity.
    """
    if tensor.ndim != 4:
        raise ValueError(
            f"expected a [batch, head, position, dim] cache tensor, got shape {tuple(tensor.shape)}"
        )
    raw = tensor.detach().contiguous().view(torch.uint8)
    return b"".join(
        [
            f"{tuple(tensor.shape)}|{tensor.dtype}".encode(),
            raw.sum(dtype=torch.int64).reshape(1).cpu().numpy().tobytes(),
            raw.sum(dim=(0, 1, 3), dtype=torch.int64).cpu().numpy().tobytes(),
            raw.sum(dim=(0, 2, 3), dtype=torch.int64).cpu().numpy().tobytes(),
            raw.sum(dim=(0, 1, 2), dtype=torch.int64).cpu().numpy().tobytes(),
        ]
    )


def stage_a_cache_digest(cache: Any, *, expected_num_layers: int | None = None) -> dict[str, Any]:
    """Digest of a Stage-A KV cache, for the confirmatory isolation rule.

    ``stage_a_token_hash_identical_across_conditions`` only shows that every
    access condition was fed the same *tokens*.  The pre-registered isolation
    rule is stronger: Full and Block must branch off the same Turn-1 state.
    This digest is what makes that checkable, since Stage A is re-prefilled per
    cell rather than copied.
    """
    pairs = _cache_layer_tensors(cache)
    if not pairs:
        raise ValueError("cache has no layers to digest")
    if expected_num_layers is not None and len(pairs) != int(expected_num_layers):
        raise ValueError(f"cache has {len(pairs)} layers, expected {int(expected_num_layers)}")
    digest = hashlib.sha256()
    digest.update(f"{CACHE_DIGEST_ALGORITHM}|{len(pairs)}".encode())
    per_layer: list[str] = []
    for index, (keys, values) in enumerate(pairs):
        payload = b"".join(
            [
                f"|layer{index}|k".encode(),
                _cache_tensor_marginals(keys),
                b"|v",
                _cache_tensor_marginals(values),
            ]
        )
        digest.update(payload)
        per_layer.append(hashlib.sha256(payload).hexdigest()[:16])
    first_keys = pairs[0][0]
    return {
        "algorithm": CACHE_DIGEST_ALGORITHM,
        "sha256": digest.hexdigest(),
        "num_layers": len(pairs),
        "seq_length": int(first_keys.shape[2]),
        "dtype": str(first_keys.dtype),
        "per_layer_sha256_prefix": per_layer,
    }


def answer_token_readout(
    first_token_logits: torch.Tensor,
    *,
    gold_token_id: int,
    alphabet_token_ids: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """The two secondary diagnostics protocol.md §9.5 names, read off one position.

    ``first_token_logits`` are the **raw** logits of the position that emits the
    answer, before the generation policy's repetition penalty.  The penalty can
    move the selected token, so this readout and the emitted token are recorded
    side by side instead of being assumed to agree.

    ``logit_margin`` is ``logit(gold) - max logit over every other vocabulary
    entry``, so it is positive exactly when the gold answer is the raw argmax.
    ``answer_alphabet`` is a raw slice of the same logits, kept because the
    blocked cells collapse onto one label and a stored slice can be re-read
    later without defining a new metric now.
    """
    if first_token_logits.ndim != 2 or first_token_logits.shape[0] != 1:
        raise ValueError("first-token logits must have shape [1, vocab]")
    logits = first_token_logits.detach().to(device="cpu", dtype=torch.float32)[0]
    vocab_size = int(logits.shape[0])
    token = int(gold_token_id)
    if not 0 <= token < vocab_size:
        raise ValueError(f"gold token id {token} is outside the {vocab_size}-entry vocabulary")
    probabilities = torch.softmax(logits, dim=-1)
    top1 = int(torch.argmax(logits).item())
    others = logits.clone()
    others[token] = float("-inf")
    runner_up = int(torch.argmax(others).item())
    payload: dict[str, Any] = {
        "logits_source": "raw_first_token_logits_before_repetition_penalty",
        "vocab_size": vocab_size,
        "gold_token_id": token,
        "gold_token_logit": float(logits[token].item()),
        "gold_token_probability": float(probabilities[token].item()),
        "logit_margin": float(logits[token].item() - logits[runner_up].item()),
        "runner_up_token_id": runner_up,
        "top1_token_id": top1,
        "top1_token_probability": float(probabilities[top1].item()),
        "gold_is_raw_argmax": bool(top1 == token),
    }
    if alphabet_token_ids:
        payload["answer_alphabet"] = {
            str(label): {
                "token_id": int(value),
                "logit": float(logits[int(value)].item()),
                "probability": float(probabilities[int(value)].item()),
            }
            for label, value in sorted(alphabet_token_ids.items())
        }
    return payload


def prepare_access_controller(
    *,
    state: StageACacheState,
    condition: AccessCondition,
    stage_b_user_and_assistant_prefix_input_ids: torch.Tensor,
    expected_num_layers: int,
    assistant_header_row_count: int | None,
) -> tuple[torch.Tensor, DelayedDemandPhaseController, tuple[int, ...], tuple[int, ...]]:
    """Compile one condition against the exact cached transcript boundaries."""
    transcript = torch.cat(
        [
            state.full_stage_a_input_ids,
            stage_b_user_and_assistant_prefix_input_ids.to(device=state.full_stage_a_input_ids.device),
        ],
        dim=1,
    )
    prefix_length = int(stage_b_user_and_assistant_prefix_input_ids.shape[1])
    query_start = int(transcript.shape[1]) - prefix_length
    if not torch.equal(
        transcript[:, query_start:],
        stage_b_user_and_assistant_prefix_input_ids.to(device=transcript.device),
    ):
        raise ValueError("Turn-2 query/prefix is not the exact transcript suffix")
    prefix_positions = tuple(range(query_start, int(transcript.shape[1])))
    if condition.prefill_rows == "all":
        query_positions = prefix_positions
    else:
        if assistant_header_row_count is None:
            raise ValueError(
                f"condition {condition.name!r} needs assistant_header_row_count to select prefill rows"
            )
        query_positions = select_prefill_rows(
            prefix_positions,
            subset=condition.prefill_rows,
            assistant_header_row_count=assistant_header_row_count,
        )

    prefill_by_layer = None
    decode_by_layer = None
    if condition.generation_layer_cutoff is not None or condition.row_group_layer_starts is not None:
        if assistant_header_row_count is None:
            raise ValueError("Layer cutoff requires the assistant header boundary")
        prefill_by_layer, decode_by_layer = layer_token_mask_plan(
            condition,
            prefix_positions=prefix_positions,
            assistant_header_row_count=assistant_header_row_count,
            num_layers=expected_num_layers,
        )
        query_positions = prefix_positions
    controller = DelayedDemandPhaseController(
        query_prefill_blocked=condition.query_prefill_blocked,
        assistant_decode_blocked=condition.assistant_decode_blocked,
        query_prefill_absolute_positions=query_positions,
        image_key_indices=state.image_key_indices,
        expected_num_layers=expected_num_layers,
        blocked_layer_indices=condition.blocked_layer_indices,
        assistant_decode_start_step=condition.assistant_decode_start_step,
        prefill_rows_by_layer=prefill_by_layer,
        decode_start_steps_by_layer=decode_by_layer,
    )
    return transcript, controller, query_positions, prefix_positions


def run_access_cell(
    *,
    session: GoldTurnPrefillSession,
    condition: AccessCondition,
    stage_a_batch: Mapping[str, torch.Tensor],
    templated_prompt: str,
    gold_reply_input_ids: torch.Tensor,
    stage_b_user_and_assistant_prefix_input_ids: torch.Tensor,
    expected_num_layers: int,
    max_new_tokens: int,
    assistant_header_row_count: int | None = None,
    gold_answer_token_id: int | None = None,
    answer_alphabet_token_ids: Mapping[str, int] | None = None,
    retain_continuation: bool = False,
    forced_prefix_token_ids: Sequence[int] | None = None,
    kv_swap_donor_batch: Mapping[str, torch.Tensor] | None = None,
    kv_swap_step: int | None = None,
) -> dict[str, Any]:
    """Prefill a gold Turn 1, apply one access policy, and decode Turn 2.

    ``kv_swap_donor_batch``: a Stage-A batch that differs from ``stage_a_batch`` only in
    its pixels.  Its Stage-A prefill is run separately and the key/value states at the image positions are
    copied into the live cache after ``kv_swap_step`` outputs, so later decoding attends to the donor image.

    Stage A is re-prefilled per cell because the Stage-A cache is single-use.
    Teacher forcing makes that reprefill exactly reproducible, and the caller
    checks the Stage-A token hashes agree across cells.

    ``retain_continuation`` adds the live continuation object under ``_continuation``
    so a parity reference can be compared against *this* cell rather than against a
    re-run of it.  It holds GPU tensors and is not serialisable, so the caller has
    to drop it before writing the row; it stays opt-in for that reason.
    """
    state: StageACacheState = session.prefill_gold_stage_a(
        stage_a_batch,
        gold_reply_input_ids=gold_reply_input_ids,
        templated_prompt=templated_prompt,
    )
    # Digest the cache here, before Stage B mutates it in place.  Comparing
    # digests across the access conditions of one (scene, arm) is what shows
    # Full and Block branched off the same Turn-1 state rather than off two
    # prefills that merely used the same tokens.
    cache_digest = stage_a_cache_digest(state.past_key_values, expected_num_layers=expected_num_layers)
    kv_swap = None
    kv_swap_record = None
    if kv_swap_donor_batch is not None:
        if kv_swap_step is None or int(kv_swap_step) < 1:
            raise ValueError("kv_swap_step must be a positive number of outputs generated before the swap")
        donor_state: StageACacheState = session.prefill_gold_stage_a(
            kv_swap_donor_batch,
            gold_reply_input_ids=gold_reply_input_ids,
            templated_prompt=templated_prompt,
        )
        if (
            donor_state.stage_a_token_sha256 != state.stage_a_token_sha256
            or donor_state.image_key_indices != state.image_key_indices
        ):
            raise ValueError("donor Stage-A transcript or image positions differ from the original")
        donor_digest = stage_a_cache_digest(
            donor_state.past_key_values, expected_num_layers=expected_num_layers
        )
        keys_ref, _ = _cache_kv_lists(state.past_key_values)
        positions = torch.tensor(state.image_key_indices, dtype=torch.long, device=keys_ref[0].device)
        donor_keys, donor_values = extract_image_kv(donor_state.past_key_values, positions)
        live_keys, live_values = extract_image_kv(state.past_key_values, positions)
        image_kv_equal = all(torch.equal(a, b) for a, b in zip(donor_keys, live_keys, strict=True)) and all(
            torch.equal(a, b) for a, b in zip(donor_values, live_values, strict=True)
        )
        image_kv_max_abs_diff = max(
            float((a.float() - b.float()).abs().max().item())
            for a, b in [
                *zip(donor_keys, live_keys, strict=True),
                *zip(donor_values, live_values, strict=True),
            ]
        )
        del live_keys, live_values
        kv_swap = {
            "step": int(kv_swap_step),
            "positions": positions,
            "keys": donor_keys,
            "values": donor_values,
        }
        kv_swap_record = {
            "step": int(kv_swap_step),
            "image_positions": len(state.image_key_indices),
            "donor_stage_a_token_sha256": donor_state.stage_a_token_sha256,
            "donor_cache_digest": donor_digest,
            "donor_cache_equals_original": donor_digest["sha256"] == cache_digest["sha256"],
            "donor_image_kv_equals_original": bool(image_kv_equal),
            "donor_image_kv_max_abs_diff": image_kv_max_abs_diff,
        }
        del donor_state
    transcript, controller, query_positions, prefix_positions = prepare_access_controller(
        state=state,
        condition=condition,
        stage_b_user_and_assistant_prefix_input_ids=stage_b_user_and_assistant_prefix_input_ids,
        expected_num_layers=expected_num_layers,
        assistant_header_row_count=assistant_header_row_count,
    )
    expected_prefill_positions = tuple(range(state.cache_seq_length, int(transcript.shape[1])))
    with install_phase_attention_intervention(model=session.model, controller=controller):
        continuation = session.continue_cached(
            state,
            full_stage_b_input_ids=transcript,
            max_new_tokens=max_new_tokens,
            forward_observer=controller.observe_forward,
            forced_prefix_token_ids=forced_prefix_token_ids,
            kv_swap=kv_swap,
        )
    attention_audit = controller.finalize(continuation.step_trace)

    generated_token_ids = [int(value) for value in continuation.generated_token_ids[0].tolist()]
    terminal_token_ids = set(continuation.terminal_token_ids or ())
    # The generation stopped because it ran out of budget, not because the model
    # closed the turn.  ``cap hit = 0`` is a pre-registered side condition, so it
    # is recorded per cell rather than inferred from the text afterwards.
    cap_hit = bool(
        len(generated_token_ids) >= int(max_new_tokens)
        and (not generated_token_ids or generated_token_ids[-1] not in terminal_token_ids)
    )
    answer_readout = (
        None
        if gold_answer_token_id is None
        else answer_token_readout(
            continuation.first_token_logits,
            gold_token_id=int(gold_answer_token_id),
            alphabet_token_ids=answer_alphabet_token_ids,
        )
    )

    if continuation.first_token_selection_argmax_id is None:
        raise RuntimeError("Missing selected first token")
    row: dict[str, Any] = {
        "condition": condition.name,
        "query_prefill_blocked": condition.query_prefill_blocked,
        "assistant_decode_blocked": condition.assistant_decode_blocked,
        "prefill_rows": condition.prefill_rows,
        "assistant_decode_start_step": condition.assistant_decode_start_step,
        **blocked_layer_summary(attention_audit),
        "stage_a": {
            "token_sha256": state.stage_a_token_sha256,
            "cache_digest": cache_digest,
            "template_sha256": state.stage_a_template_sha256,
            "gold_reply_tokens": int(state.stage_a_generated_tokens),
            "cache_seq_length": int(state.cache_seq_length),
            "vision_encoder_calls": int(state.vision_encoder_calls),
            "image_key_count": len(state.image_key_indices),
        },
        "turn2_transition": {
            "full_transcript_sha256": token_ids_sha256(transcript),
            "full_transcript_length": int(transcript.shape[1]),
            "query_prefill_token_count": len(query_positions),
            "prefix_token_count": len(prefix_positions),
            "assistant_header_row_count": (
                None if assistant_header_row_count is None else int(assistant_header_row_count)
            ),
            "expected_prefill_cache_positions_match": continuation.prefill_cache_positions
            == expected_prefill_positions,
        },
        "generated_text": continuation.generated_text,
        "generated_token_ids": generated_token_ids,
        "turn2_new_tokens": int(continuation.generated_token_ids.shape[1]),
        "max_new_tokens": int(max_new_tokens),
        "cap_hit": cap_hit,
        # The repetition penalty is applied to *selection* only, so the emitted
        # token and the raw argmax can differ.  Both are kept.
        "first_token_selection_argmax_id": int(continuation.first_token_selection_argmax_id),
        "answer_readout": answer_readout,
        "vision_encoder_calls": int(continuation.vision_encoder_calls),
        "attention_audit": attention_audit,
    }
    if kv_swap_record is not None:
        row["kv_swap"] = {**kv_swap_record, "applied": continuation.kv_swap_applied}
    if forced_prefix_token_ids is not None:
        prefix = [int(token) for token in forced_prefix_token_ids]
        row["forced_generated_prefix"] = {
            "length": len(prefix),
            "token_ids_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
            "output_starts_with_prefix": generated_token_ids[: len(prefix)] == prefix,
        }
    if retain_continuation:
        row["_continuation"] = continuation
        row["_stage_a_token_sha256"] = state.stage_a_token_sha256
    return row


def run_schedule_matched_parity_reference(
    *,
    session: GoldTurnPrefillSession,
    stage_a_batch: Mapping[str, torch.Tensor],
    templated_prompt: str,
    gold_reply_input_ids: torch.Tensor,
    stage_b_user_and_assistant_prefix_input_ids: torch.Tensor,
    expected_num_layers: int,
    max_new_tokens: int,
    atol: float,
    rtol: float,
    patched_continuation: Any | None = None,
    patched_cache_digest: Mapping[str, Any] | None = None,
    patched_token_sha256: str | None = None,
) -> dict[str, Any]:
    """Full-access cell (hooks installed) vs the same forward schedule without hooks.

    This is protocol.md 5.3's fourth comparison carried over to the causal smoke
    path, and protocol.md 9.10 option 2.  ``run_parity_reference`` compares the
    cached path against a *monolithic* fresh prefill, which re-chunks Stage A and
    Stage B into one forward and therefore mixes the runner's chunking into the
    same number as the intervention.  On 32B that comparison has never once met
    atol=0.05 while every emitted token agreed.

    What "schedule-matched" means here is narrower than in the Turn-2 mask audit,
    and the difference is worth stating rather than inheriting the word.  There,
    Stage A is *generated*, so the reference has to replay 128 one-token forwards
    in the original order.  Here Turn 1 is teacher-forced, so Stage A is a single
    prefill forward and matching its schedule means running that one prefill
    again.  The reference is therefore the same code path as the measured cell,
    minus the attention intervention: it isolates the hooks and any run-to-run
    nondeterminism, and it is silent about chunking on purpose, because chunking
    is what 5.3.1 ruled out as the intervention's fault.

    Pass ``patched_continuation`` (with its Stage-A digest and token hash) to compare
    against the run's own scored ``full_access`` cell.  Without it the function runs
    that side itself, which costs a second prefill and, more to the point, compares a
    re-run rather than the cell whose number is reported.
    """
    if patched_continuation is not None:
        if patched_cache_digest is None or patched_token_sha256 is None:
            raise ValueError("patched_continuation needs its Stage-A cache digest and token hash")
        patched = _FullAccessRun(
            continuation=patched_continuation,
            cache_digest=patched_cache_digest,
            token_sha256=patched_token_sha256,
        )
    else:
        patched = _full_access_continuation(
            session=session,
            stage_a_batch=stage_a_batch,
            templated_prompt=templated_prompt,
            gold_reply_input_ids=gold_reply_input_ids,
            stage_b_user_and_assistant_prefix_input_ids=stage_b_user_and_assistant_prefix_input_ids,
            expected_num_layers=expected_num_layers,
            max_new_tokens=max_new_tokens,
            install_intervention=True,
        )
    reference = _full_access_continuation(
        session=session,
        stage_a_batch=stage_a_batch,
        templated_prompt=templated_prompt,
        gold_reply_input_ids=gold_reply_input_ids,
        stage_b_user_and_assistant_prefix_input_ids=stage_b_user_and_assistant_prefix_input_ids,
        expected_num_layers=expected_num_layers,
        max_new_tokens=max_new_tokens,
        install_intervention=False,
    )
    report = compare_no_mask_parity(patched.continuation, reference.continuation, atol=atol, rtol=rtol)
    # ``NoMaskParityReport.passed`` hard-codes "the reference re-encoded the image
    # exactly once", which holds only when the reference is a monolithic fresh
    # prefill.  Here the reference is itself a cached Stage-B continuation, so its
    # Turn-2 forwards must re-encode *zero* times -- the same re-derivation the
    # Turn-2 mask audit makes for its cached-vs-cached comparisons.  Reusing the
    # imported ``passed`` would fail this comparison for having behaved correctly.
    stage_a_equal = (
        patched.cache_digest == reference.cache_digest and patched.token_sha256 == reference.token_sha256
    )
    passed = bool(
        report.first_token_logits_close
        and report.first_greedy_token_equal
        and report.full_greedy_sequence_equal
        and report.rope_deltas_equal
        and int(report.cached_vision_encoder_calls) == 0
        and int(report.fresh_vision_encoder_calls) == 0
        and stage_a_equal
    )
    return {
        "comparison": "patched_cached_vs_schedule_matched",
        "atol": float(report.atol),
        "rtol": float(report.rtol),
        "max_abs_logit_difference": float(report.max_abs_logit_difference),
        "max_relative_logit_difference": float(report.max_relative_logit_difference),
        "first_token_logits_close": bool(report.first_token_logits_close),
        "first_greedy_token_equal": bool(report.first_greedy_token_equal),
        "full_greedy_sequence_equal": bool(report.full_greedy_sequence_equal),
        "rope_deltas_equal": bool(report.rope_deltas_equal),
        "cached_vision_encoder_calls": int(report.cached_vision_encoder_calls),
        "reference_vision_encoder_calls": int(report.fresh_vision_encoder_calls),
        "expected_reference_vision_encoder_calls": 0,
        "imported_passed_expecting_a_reencoding_reference": bool(report.passed),
        "passed": passed,
        "cached_text": patched.continuation.generated_text,
        "reference_text": reference.continuation.generated_text,
        # The reference must rebuild Stage A to the same bytes, or the comparison
        # is between two different Turn-1 states and says nothing about the hooks.
        "stage_a_cache_digest_equal": patched.cache_digest == reference.cache_digest,
        "stage_a_token_sha256_equal": patched.token_sha256 == reference.token_sha256,
        "intervention_installed_on_reference": False,
        "patched_side_is_the_scored_cell": patched_continuation is not None,
    }


@dataclass(frozen=True)
class _FullAccessRun:
    continuation: Any
    cache_digest: Mapping[str, Any]
    token_sha256: str


def _full_access_continuation(
    *,
    session: GoldTurnPrefillSession,
    stage_a_batch: Mapping[str, torch.Tensor],
    templated_prompt: str,
    gold_reply_input_ids: torch.Tensor,
    stage_b_user_and_assistant_prefix_input_ids: torch.Tensor,
    expected_num_layers: int,
    max_new_tokens: int,
    install_intervention: bool,
) -> _FullAccessRun:
    """One unmasked Turn-2 continuation, with or without the attention hooks."""
    state: StageACacheState = session.prefill_gold_stage_a(
        stage_a_batch,
        gold_reply_input_ids=gold_reply_input_ids,
        templated_prompt=templated_prompt,
    )
    cache_digest = stage_a_cache_digest(state.past_key_values, expected_num_layers=expected_num_layers)
    token_sha256 = state.stage_a_token_sha256
    transcript = torch.cat(
        [
            state.full_stage_a_input_ids,
            stage_b_user_and_assistant_prefix_input_ids.to(device=state.full_stage_a_input_ids.device),
        ],
        dim=1,
    )
    if not install_intervention:
        return _FullAccessRun(
            continuation=session.continue_cached(
                state,
                full_stage_b_input_ids=transcript,
                max_new_tokens=max_new_tokens,
            ),
            cache_digest=cache_digest,
            token_sha256=token_sha256,
        )
    prefix_length = int(stage_b_user_and_assistant_prefix_input_ids.shape[1])
    query_start = int(transcript.shape[1]) - prefix_length
    controller = DelayedDemandPhaseController(
        query_prefill_blocked=False,
        assistant_decode_blocked=False,
        query_prefill_absolute_positions=tuple(range(query_start, int(transcript.shape[1]))),
        image_key_indices=state.image_key_indices,
        expected_num_layers=expected_num_layers,
        blocked_layer_indices=None,
    )
    with install_phase_attention_intervention(model=session.model, controller=controller):
        continuation = session.continue_cached(
            state,
            full_stage_b_input_ids=transcript,
            max_new_tokens=max_new_tokens,
            forward_observer=controller.observe_forward,
        )
    controller.finalize(continuation.step_trace)
    return _FullAccessRun(continuation=continuation, cache_digest=cache_digest, token_sha256=token_sha256)
