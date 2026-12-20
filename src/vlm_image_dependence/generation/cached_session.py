"""Cached session."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generator, cast

import torch
from torch import nn
from transformers.generation.logits_process import (
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
)

from vlm_image_dependence.generation.schedule import (
    CumulativeStepSchedule,
    GenerationStage,
    ProtocolViolationError,
)
from vlm_image_dependence.interventions.image_positions import (
    find_vision_token_positions,
)


class CachedSessionInvariantError(ProtocolViolationError):
    """Raised when cache continuity or transcript identity cannot be proven."""


class StageBForwardPhase(str, Enum):
    """Semantically distinct forwards used by Stage-B continuation."""

    CACHED_QUERY_APPEND = "cached_query_append"
    FRESH_FULL_PREFILL = "fresh_full_prefill"
    ASSISTANT_DECODE = "assistant_decode"


@dataclass(frozen=True)
class StageBForwardEvent:
    """One forward and the Stage-B token prediction it produces."""

    phase: StageBForwardPhase
    stage_b_local_step: int
    cumulative_generated_step: int
    cache_length_before: int
    cache_positions: tuple[int, ...]


@dataclass
class StageACacheState:
    """Single-use Stage-A cache plus immutable transcript evidence.

    ``past_key_values`` is mutated in place by cached Stage-B continuation.
    The state is consequently single-use for ``continue_cached``.  The frozen
    tensors remain available for the independent fresh-reencode control.
    """

    past_key_values: Any
    cache_seq_length: int
    next_cache_position: torch.Tensor
    prompt_input_ids: torch.Tensor
    prompt_attention_mask: torch.Tensor
    generated_token_ids: torch.Tensor
    full_stage_a_input_ids: torch.Tensor
    full_stage_a_attention_mask: torch.Tensor
    uncached_tail_input_ids: torch.Tensor
    last_generated_token_id: int
    rope_deltas: torch.Tensor
    image_key_indices: tuple[int, ...]
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    stage_a_template_sha256: str
    stage_a_token_sha256: str
    vision_encoder_calls: int
    consumed: bool = False

    @property
    def stage_a_generated_tokens(self) -> int:
        """Return the exact number of Stage-A generated tokens."""
        return int(self.generated_token_ids.shape[1])


def _cache_kv_lists(cache: Any) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per-layer key and value tensors of a DynamicCache (transformers 4.52 layout, with a fallback)."""
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return list(cache.key_cache), list(cache.value_cache)
    if hasattr(cache, "layers"):
        return [layer.keys for layer in cache.layers], [layer.values for layer in cache.layers]
    raise CachedSessionInvariantError("unsupported cache type for image-KV access")


def extract_image_kv(cache: Any, positions: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Clone the key/value states at ``positions`` (absolute cache positions) for every layer."""
    keys, values = _cache_kv_lists(cache)
    if not keys or len(keys) != len(values):
        raise CachedSessionInvariantError("cache has no layers or mismatched key/value layers")
    out_k, out_v = [], []
    for k, v in zip(keys, values, strict=True):
        if int(positions.max()) >= int(k.shape[-2]):
            raise CachedSessionInvariantError("image positions exceed the cached sequence length")
        out_k.append(k[:, :, positions, :].detach().clone())
        out_v.append(v[:, :, positions, :].detach().clone())
    return out_k, out_v


def _apply_kv_swap(cache: Any, swap: Mapping[str, Any]) -> None:
    """Overwrite the cached key/value states at the image positions in every layer, in place."""
    keys, values = _cache_kv_lists(cache)
    positions = swap["positions"]
    donor_keys, donor_values = swap["keys"], swap["values"]
    if len(keys) != len(donor_keys) or len(values) != len(donor_values):
        raise CachedSessionInvariantError("donor layer count differs from the live cache")
    for layer_index, (k, v) in enumerate(zip(keys, values, strict=True)):
        if int(positions.max()) >= int(k.shape[-2]):
            raise CachedSessionInvariantError("image positions exceed the live cache length at swap time")
        dk, dv = donor_keys[layer_index], donor_values[layer_index]
        if dk.shape != k[:, :, positions, :].shape or dv.shape != v[:, :, positions, :].shape:
            raise CachedSessionInvariantError(f"donor image K/V shape differs at layer {layer_index}")
        k[:, :, positions, :] = dk.to(dtype=k.dtype, device=k.device)
        v[:, :, positions, :] = dv.to(dtype=v.dtype, device=v.device)
        if not torch.equal(k[:, :, positions, :], dk.to(dtype=k.dtype, device=k.device)) or not torch.equal(
            v[:, :, positions, :], dv.to(dtype=v.dtype, device=v.device)
        ):
            raise CachedSessionInvariantError(f"image K/V swap did not take effect at layer {layer_index}")


@dataclass(frozen=True)
class StageBContinuationResult:
    """Auditable output of cached or fresh Stage-B greedy continuation."""

    mode: str
    transcript_sha256: str
    first_token_logits: torch.Tensor
    generated_token_ids: torch.Tensor
    uncached_tail_input_ids: torch.Tensor
    generated_text: str
    first_greedy_token_id: int
    prefill_cache_positions: tuple[int, ...]
    final_cache_seq_length: int
    vision_encoder_calls: int
    rope_deltas: torch.Tensor
    terminal_token_ids: tuple[int, ...]
    repetition_penalty: float
    step_trace: tuple[StageBForwardEvent, ...]
    past_key_values: Any
    # argmax of the logits the run actually selected from, i.e. after the Stage-B
    # logits processors.  ``first_token_logits`` is the raw readout, and with
    # Qwen2.5-VL's repetition_penalty=1.05 the two disagree whenever the penalty
    # moves a transcript token past the runner-up.  Kept separate so a reader can
    # see which quantity a check compared.
    first_token_selection_argmax_id: int | None = None
    # whether the image-KV swap was applied at its step (None when no swap was requested).
    kv_swap_applied: bool | None = None


@dataclass(frozen=True)
class NoMaskParityReport:
    """Numeric and discrete checks for cached-vs-fresh equivalence."""

    atol: float
    rtol: float
    max_abs_logit_difference: float
    max_relative_logit_difference: float
    first_token_logits_close: bool
    first_greedy_token_equal: bool
    full_greedy_sequence_equal: bool
    rope_deltas_equal: bool
    cached_vision_encoder_calls: int
    fresh_vision_encoder_calls: int

    @property
    def passed(self) -> bool:
        """Return whether every mandatory no-mask parity gate passed."""
        return (
            self.first_token_logits_close
            and self.first_greedy_token_equal
            and self.full_greedy_sequence_equal
            and self.rope_deltas_equal
            and self.cached_vision_encoder_calls == 0
            and self.fresh_vision_encoder_calls == 1
        )


@dataclass(frozen=True)
class NoMaskParityArtifacts:
    """Both continuation outputs and their mandatory parity report."""

    cached: StageBContinuationResult
    fresh: StageBContinuationResult
    report: NoMaskParityReport


@dataclass(frozen=True)
class _StageBGenerationPolicy:
    """Frozen subset of HF generation policy replayed by manual Stage B."""

    terminal_token_ids: tuple[int, ...]
    repetition_penalty: float


def token_ids_sha256(token_ids: torch.Tensor) -> str:
    """Hash token IDs with explicit shape and canonical JSON serialization."""
    if not isinstance(token_ids, torch.Tensor) or token_ids.ndim != 2:
        raise CachedSessionInvariantError("token IDs must be a rank-2 tensor")
    payload = {
        "shape": [int(value) for value in token_ids.shape],
        "token_ids": token_ids.detach().to(device="cpu", dtype=torch.long).tolist(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _cache_seq_length(cache: Any) -> int:
    getter = getattr(cache, "get_seq_length", None)
    if not callable(getter):
        raise CachedSessionInvariantError(
            "past_key_values must be a Cache object exposing get_seq_length(); legacy tuple caches are not accepted"
        )
    length = int(getter())
    if length < 0:
        raise CachedSessionInvariantError("cache sequence length cannot be negative")
    return length


def _qwen_core(model: Any) -> Any:
    core = getattr(model, "model", None)
    if core is not None and hasattr(core, "rope_deltas"):
        return core
    if hasattr(model, "rope_deltas"):
        return model
    raise CachedSessionInvariantError("model does not expose Qwen multimodal rope_deltas")


def _vision_module(model: Any) -> nn.Module:
    visual = getattr(model, "visual", None)
    if isinstance(visual, nn.Module):
        return visual
    core = getattr(model, "model", None)
    visual = getattr(core, "visual", None)
    if isinstance(visual, nn.Module):
        return visual
    raise CachedSessionInvariantError("model does not expose a hookable Qwen vision encoder")


@contextmanager
def _isolated_rope_deltas(model: Any, desired: torch.Tensor | None) -> Generator[Callable[[], torch.Tensor]]:
    """Install per-item RoPE state and restore the model's prior mutable state."""
    if getattr(model, "rotary_position_scheme", None) == "text_1d":
        if desired is not None and desired.numel():
            raise CachedSessionInvariantError(
                "Text-only rotary positions cannot consume multimodal RoPE state"
            )
        yield lambda: torch.empty((0,), dtype=torch.long)
        return
    core = _qwen_core(model)
    previous = core.rope_deltas
    core.rope_deltas = None if desired is None else desired.detach().clone()

    def snapshot() -> torch.Tensor:
        current = core.rope_deltas
        if not isinstance(current, torch.Tensor):
            raise CachedSessionInvariantError("Qwen forward did not produce tensor rope_deltas")
        return current.detach().clone()

    try:
        yield snapshot
    finally:
        core.rope_deltas = previous


@contextmanager
def _count_vision_forwards(model: Any) -> Generator[Callable[[], int]]:
    """Count exact vision-encoder forward calls in one execution phase."""
    visual = _vision_module(model)
    count = [0]

    def hook(_module: nn.Module, _args: tuple[Any, ...]) -> None:
        count[0] += 1

    handle = visual.register_forward_pre_hook(hook)
    try:
        yield lambda: int(count[0])
    finally:
        handle.remove()


def image_token_mask(model: Any, tokenizer: Any, input_ids: torch.Tensor) -> torch.Tensor:
    """Use an explicitly registered image token for an embedding-injection model."""
    image_id = getattr(model, "image_context_token_id", None)
    if image_id is not None:
        if not isinstance(image_id, int) or isinstance(image_id, bool) or image_id < 0:
            raise CachedSessionInvariantError("Model image-context token ID is invalid")
        return input_ids == image_id
    return find_vision_token_positions(input_ids, tokenizer)[0]


def _normalize_token_id_set(value: Any) -> tuple[int, ...]:
    if isinstance(value, int):
        return (int(value),)
    if isinstance(value, (tuple, list, set)):
        return tuple(sorted({int(token_id) for token_id in value}))
    return ()


def _resolve_generation_policy(model: Any, tokenizer: Any) -> _StageBGenerationPolicy:
    """Freeze the checkpoint policy needed by the manual greedy continuation.

    Stage A uses ``generate`` while Stage B uses explicit forwards. Qwen's
    checkpoint generation config currently contributes a non-unit repetition
    penalty and multiple EOS IDs, so both must be replayed explicitly or the
    two stages silently use different decoding rules.
    """
    generation_config = getattr(model, "generation_config", None)
    configured_eos = _normalize_token_id_set(getattr(generation_config, "eos_token_id", None))
    terminal_token_ids = configured_eos or _normalize_token_id_set(getattr(tokenizer, "eos_token_id", None))

    raw_penalty = getattr(generation_config, "repetition_penalty", 1.0)
    repetition_penalty = 1.0 if raw_penalty is None else float(raw_penalty)
    if not repetition_penalty > 0.0:
        raise CachedSessionInvariantError("generation_config.repetition_penalty must be positive")

    unsupported: list[str] = []
    unsupported_nonzero = {
        "encoder_repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "encoder_no_repeat_ngram_size": 0,
        "diversity_penalty": 0.0,
    }
    for field_name, inactive_value in unsupported_nonzero.items():
        value = getattr(generation_config, field_name, inactive_value)
        if value is not None and value != inactive_value:
            unsupported.append(field_name)
    unsupported.extend(
        field_name
        for field_name in (
            "bad_words_ids",
            "sequence_bias",
            "suppress_tokens",
            "begin_suppress_tokens",
            "forced_bos_token_id",
            "forced_eos_token_id",
            "exponential_decay_length_penalty",
            "watermarking_config",
        )
        if getattr(generation_config, field_name, None) is not None
    )
    unsupported.extend(
        field_name
        for field_name in ("remove_invalid_values", "renormalize_logits")
        if bool(getattr(generation_config, field_name, False))
    )
    if unsupported:
        raise CachedSessionInvariantError(
            f"manual Stage-B continuation does not yet replay active generation processors: {sorted(unsupported)}"
        )

    return _StageBGenerationPolicy(
        terminal_token_ids=terminal_token_ids,
        repetition_penalty=repetition_penalty,
    )


def _require_model_output(outputs: Any) -> tuple[torch.Tensor, Any]:
    logits = getattr(outputs, "logits", None)
    cache = getattr(outputs, "past_key_values", None)
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or logits.shape[0] != 1:
        raise CachedSessionInvariantError("model forward must return rank-3 batch-one logits")
    _cache_seq_length(cache)
    return logits, cache


class QwenCachedConversationSession:
    """Batch-one, token-exact cached conversation session.

    The session is deliberately batch-one and rejects padding.  This keeps the
    transcript/cache proof independent of left-padding details and matches the
    per-item paired design.  Callers must construct the Stage-B full transcript
    at token level; decoded Stage-A text must never be silently re-tokenized.
    """

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
    ) -> None:
        if bool(getattr(model, "training", False)):
            raise CachedSessionInvariantError("model must be in eval mode before creating a cached session")
        self.model = model
        self.tokenizer = tokenizer
        self.generation_policy = _resolve_generation_policy(model, tokenizer)
        processors = LogitsProcessorList()
        if self.generation_policy.repetition_penalty != 1.0:
            processors.append(
                RepetitionPenaltyLogitsProcessor(
                    penalty=self.generation_policy.repetition_penalty,
                )
            )
        # Transformers annotates dtype-specific tensor subclasses. PyTorch
        # returns ordinary Tensors with long token IDs and floating logits.
        self._stage_b_logits_processors = cast(
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor], processors
        )
        self._active = False

    @contextmanager
    def _exclusive(self) -> Generator[None]:
        if self._active:
            raise CachedSessionInvariantError("a Qwen cached session cannot be re-entered or interleaved")
        self._active = True
        try:
            yield
        finally:
            self._active = False

    def build_stage_b_transcript(
        self,
        state: StageACacheState,
        *,
        assistant_turn_end_input_ids: torch.Tensor,
        stage_b_user_and_assistant_prefix_input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Build one canonical turn transition without re-tokenizing Stage A.

        ``assistant_turn_end_input_ids`` is the *complete* tokenized turn-end
        boundary (for Qwen, ``<|im_end|>\n``).  Fixed-length Stage-A generation
        may stop on a proper prefix of that boundary, most importantly the
        ``<|im_end|>`` EOS token.  Append only the missing boundary suffix in
        that case; append nothing when the complete boundary is already
        present.  This makes the transition canonical for open, partially
        closed, and fully closed Stage-A tails without decoding/re-tokenizing.
        """
        turn_end = assistant_turn_end_input_ids
        user_and_prefix = stage_b_user_and_assistant_prefix_input_ids
        for name, piece in (
            ("assistant_turn_end_input_ids", turn_end),
            ("stage_b_user_and_assistant_prefix_input_ids", user_and_prefix),
        ):
            if piece.ndim != 2 or piece.shape[0] != 1 or piece.shape[1] < 1:
                raise CachedSessionInvariantError(f"{name} must have shape [1, positive_length]")
        turn_end = turn_end.to(device=state.full_stage_a_input_ids.device, dtype=torch.long)
        user_and_prefix = user_and_prefix.to(device=state.full_stage_a_input_ids.device, dtype=torch.long)
        prefix_overlap_limit = min(int(user_and_prefix.shape[1]), int(turn_end.shape[1]))
        if any(
            torch.equal(user_and_prefix[:, :candidate], turn_end[:, :candidate])
            for candidate in range(1, prefix_overlap_limit + 1)
        ):
            raise CachedSessionInvariantError(
                "Stage-B user/prefix tokens must not duplicate any prefix of the assistant turn end"
            )

        maximum_overlap = min(
            int(state.full_stage_a_input_ids.shape[1]),
            int(turn_end.shape[1]),
        )
        overlap = 0
        for candidate in range(maximum_overlap, 0, -1):
            if torch.equal(
                state.full_stage_a_input_ids[:, -candidate:],
                turn_end[:, :candidate],
            ):
                overlap = candidate
                break
        missing_turn_end = turn_end[:, overlap:]
        suffix = torch.cat([missing_turn_end, user_and_prefix], dim=1)
        return torch.cat([state.full_stage_a_input_ids, suffix], dim=1)

    def _validate_stage_b_transcript(
        self,
        state: StageACacheState,
        full_input_ids: torch.Tensor,
        full_attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if full_input_ids.ndim != 2 or full_input_ids.shape[0] != 1:
            raise CachedSessionInvariantError("full Stage-B transcript must have shape [1, sequence_length]")
        normalized_ids = full_input_ids.to(device=state.full_stage_a_input_ids.device, dtype=torch.long)
        stage_a_length = int(state.full_stage_a_input_ids.shape[1])
        if normalized_ids.shape[1] <= stage_a_length:
            raise CachedSessionInvariantError(
                "Stage-B transcript must append at least one token after Stage A"
            )
        if not torch.equal(normalized_ids[:, :stage_a_length], state.full_stage_a_input_ids):
            raise CachedSessionInvariantError(
                "Stage-B transcript does not preserve the exact Stage-A token prefix; decode-to-reencode drift is forbidden"
            )
        if token_ids_sha256(normalized_ids[:, :stage_a_length]) != state.stage_a_token_sha256:
            raise CachedSessionInvariantError("Stage-A transcript hash changed before Stage B")

        if full_attention_mask is None:
            normalized_mask = state.full_stage_a_attention_mask.new_ones(normalized_ids.shape)
        else:
            normalized_mask = full_attention_mask.to(
                device=state.full_stage_a_attention_mask.device,
                dtype=state.full_stage_a_attention_mask.dtype,
            )
        if normalized_mask.shape != normalized_ids.shape or not bool(torch.all(normalized_mask == 1)):
            raise CachedSessionInvariantError(
                "batch-one Stage-B transcript must use an all-one full-length mask"
            )
        if not torch.equal(
            normalized_mask[:, :stage_a_length],
            state.full_stage_a_attention_mask,
        ):
            raise CachedSessionInvariantError("Stage-B attention mask changed over the Stage-A prefix")
        return normalized_ids, normalized_mask

    def _forward_event(
        self,
        *,
        phase: StageBForwardPhase,
        local_step: int,
        schedule: CumulativeStepSchedule,
        cache_length_before: int,
        cache_position: torch.Tensor,
    ) -> StageBForwardEvent:
        return StageBForwardEvent(
            phase=phase,
            stage_b_local_step=int(local_step),
            cumulative_generated_step=schedule.cumulative_step(GenerationStage.STAGE_B, int(local_step)),
            cache_length_before=int(cache_length_before),
            cache_positions=tuple(int(value) for value in cache_position.detach().cpu().tolist()),
        )

    def _decode_from_prefill(
        self,
        *,
        outputs: Any,
        full_input_ids: torch.Tensor,
        full_attention_mask: torch.Tensor,
        max_new_tokens: int,
        schedule: CumulativeStepSchedule,
        trace: list[StageBForwardEvent],
        observer: Callable[[StageBForwardEvent], None] | None,
        forced_prefix_token_ids: Sequence[int] | None = None,
        kv_swap: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Any, int, bool | None]:
        logits, cache = _require_model_output(outputs)
        kv_swap_applied: bool | None = None if kv_swap is None else False
        if kv_swap is not None and not 1 <= int(kv_swap["step"]) < int(max_new_tokens):
            raise CachedSessionInvariantError("kv swap step must be within [1, max_new_tokens)")
        first_token_logits = logits[:, -1, :].detach().to(device="cpu", dtype=torch.float32)
        selection_logits = self._stage_b_logits_processors(
            full_input_ids,
            logits[:, -1, :].clone(),
        )
        next_token = torch.argmax(selection_logits, dim=-1)
        selection_argmax_id = int(next_token.item())
        forced = (
            [int(token) for token in forced_prefix_token_ids] if forced_prefix_token_ids is not None else []
        )
        terminal_ids = set(self.generation_policy.terminal_token_ids)
        if forced and (len(forced) >= int(max_new_tokens) or any(token in terminal_ids for token in forced)):
            raise CachedSessionInvariantError("forced prefix must be terminal-free and leave one free output")
        if forced:
            next_token = next_token.new_tensor([forced[0]])
        generated = [int(next_token.item())]
        running_attention_mask = full_attention_mask

        for local_step in range(1, int(max_new_tokens)):
            if generated[-1] in terminal_ids:
                break
            if kv_swap is not None and local_step == int(kv_swap["step"]):
                # After ``step`` outputs were produced with the original image, the forward that predicts
                # output step+1 (and every later one) attends to the donor image's key/value states.
                _apply_kv_swap(cache, kv_swap)
                kv_swap_applied = True
            cache_length_before = _cache_seq_length(cache)
            cache_position = torch.tensor(
                [cache_length_before],
                dtype=torch.long,
                device=next_token.device,
            )
            event = self._forward_event(
                phase=StageBForwardPhase.ASSISTANT_DECODE,
                local_step=local_step,
                schedule=schedule,
                cache_length_before=cache_length_before,
                cache_position=cache_position,
            )
            trace.append(event)
            if observer is not None:
                observer(event)
            running_attention_mask = torch.cat(
                [running_attention_mask, running_attention_mask.new_ones((1, 1))],
                dim=1,
            )
            outputs = self.model(
                input_ids=next_token[:, None],
                attention_mask=running_attention_mask,
                past_key_values=cache,
                cache_position=cache_position,
                pixel_values=None,
                image_grid_thw=None,
                use_cache=True,
                return_dict=True,
            )
            logits, cache = _require_model_output(outputs)
            if _cache_seq_length(cache) != cache_length_before + 1:
                raise CachedSessionInvariantError(
                    "assistant decode cache length did not advance by exactly one"
                )
            generated_prefix = torch.tensor(
                generated,
                dtype=torch.long,
                device=full_input_ids.device,
            ).view(1, -1)
            selection_input_ids = torch.cat([full_input_ids, generated_prefix], dim=1)
            selection_logits = self._stage_b_logits_processors(
                selection_input_ids,
                logits[:, -1, :].clone(),
            )
            next_token = torch.argmax(selection_logits, dim=-1)
            if local_step < len(forced):
                next_token = next_token.new_tensor([forced[local_step]])
            generated.append(int(next_token.item()))

        generated_ids = torch.tensor(generated, dtype=torch.long).view(1, -1)
        return first_token_logits, generated_ids, cache, selection_argmax_id, kv_swap_applied

    @torch.inference_mode()
    def continue_cached(
        self,
        state: StageACacheState,
        *,
        full_stage_b_input_ids: torch.Tensor,
        max_new_tokens: int,
        full_stage_b_attention_mask: torch.Tensor | None = None,
        forward_observer: Callable[[StageBForwardEvent], None] | None = None,
        forced_prefix_token_ids: Sequence[int] | None = None,
        kv_swap: Mapping[str, Any] | None = None,
    ) -> StageBContinuationResult:
        """Append Stage B to the actual Stage-A cache without image re-encoding."""
        if state.consumed:
            raise CachedSessionInvariantError(
                "Stage-A DynamicCache is single-use and has already been consumed"
            )
        if int(max_new_tokens) < 1:
            raise CachedSessionInvariantError("Stage B max_new_tokens must be positive")
        full_ids, full_mask = self._validate_stage_b_transcript(
            state,
            full_stage_b_input_ids,
            full_stage_b_attention_mask,
        )
        if _cache_seq_length(state.past_key_values) != state.cache_seq_length:
            raise CachedSessionInvariantError("Stage-A cache was mutated before cached continuation")
        if (
            state.next_cache_position.shape != (1,)
            or int(state.next_cache_position.item()) != state.cache_seq_length
        ):
            raise CachedSessionInvariantError(
                "saved Stage-A cache_position does not match the observed cache length"
            )

        delta_ids = full_ids[:, state.cache_seq_length :]
        cache_position = torch.arange(
            int(state.next_cache_position.item()),
            int(full_ids.shape[1]),
            dtype=torch.long,
            device=full_ids.device,
        )
        if not torch.equal(delta_ids[:, :1], state.uncached_tail_input_ids):
            raise CachedSessionInvariantError(
                "cached Stage-B append does not begin with the saved final Stage-A token"
            )
        schedule = CumulativeStepSchedule(
            stage_a_generated_tokens=state.stage_a_generated_tokens,
            stage_b_max_new_tokens=int(max_new_tokens),
        )
        first_event = self._forward_event(
            phase=StageBForwardPhase.CACHED_QUERY_APPEND,
            local_step=0,
            schedule=schedule,
            cache_length_before=state.cache_seq_length,
            cache_position=cache_position,
        )
        trace = [first_event]

        # The cache mutates as soon as the following forward starts.  Mark it
        # consumed before calling observers or the model so exceptions cannot
        # accidentally make a partially advanced cache look reusable.
        state.consumed = True
        with (
            self._exclusive(),
            _count_vision_forwards(self.model) as vision_count,
            _isolated_rope_deltas(
                self.model,
                state.rope_deltas,
            ) as rope_snapshot,
        ):
            if forward_observer is not None:
                forward_observer(first_event)
            outputs = self.model(
                input_ids=delta_ids,
                attention_mask=full_mask,
                past_key_values=state.past_key_values,
                cache_position=cache_position,
                pixel_values=None,
                image_grid_thw=None,
                use_cache=True,
                return_dict=True,
            )
            _logits, advanced_cache = _require_model_output(outputs)
            if _cache_seq_length(advanced_cache) != int(full_ids.shape[1]):
                raise CachedSessionInvariantError(
                    "cached query append did not fill the exact Stage-B transcript prefix"
                )
            first_logits, generated_ids, final_cache, selection_argmax_id, kv_swap_applied = (
                self._decode_from_prefill(
                    outputs=outputs,
                    full_input_ids=full_ids,
                    full_attention_mask=full_mask,
                    max_new_tokens=int(max_new_tokens),
                    schedule=schedule,
                    trace=trace,
                    observer=forward_observer,
                    forced_prefix_token_ids=forced_prefix_token_ids,
                    kv_swap=kv_swap,
                )
            )
            rope_deltas = rope_snapshot()

        if vision_count() != 0:
            raise CachedSessionInvariantError(
                f"cached Stage B must not call the vision encoder; observed {vision_count()} calls"
            )
        final_cache_length = _cache_seq_length(final_cache)
        expected_final_cache_length = int(full_ids.shape[1]) + int(generated_ids.shape[1]) - 1
        if final_cache_length != expected_final_cache_length:
            raise CachedSessionInvariantError(
                f"cached Stage-B cache tail changed unexpectedly: expected {expected_final_cache_length}, observed {final_cache_length}"
            )
        generated_text = self.tokenizer.decode(generated_ids[0].tolist(), skip_special_tokens=True)
        return StageBContinuationResult(
            mode="delayed_cache",
            transcript_sha256=token_ids_sha256(full_ids),
            first_token_logits=first_logits,
            generated_token_ids=generated_ids,
            uncached_tail_input_ids=generated_ids[:, -1:].detach().clone(),
            generated_text=str(generated_text),
            first_greedy_token_id=int(generated_ids[0, 0].item()),
            prefill_cache_positions=tuple(int(value) for value in cache_position.detach().cpu().tolist()),
            final_cache_seq_length=final_cache_length,
            vision_encoder_calls=vision_count(),
            rope_deltas=rope_deltas,
            terminal_token_ids=self.generation_policy.terminal_token_ids,
            repetition_penalty=self.generation_policy.repetition_penalty,
            step_trace=tuple(trace),
            past_key_values=final_cache,
            first_token_selection_argmax_id=selection_argmax_id,
            kv_swap_applied=kv_swap_applied,
        )


def compare_no_mask_parity(
    cached: StageBContinuationResult,
    fresh: StageBContinuationResult,
    *,
    atol: float,
    rtol: float,
) -> NoMaskParityReport:
    """Build a report while still rejecting structurally incomparable paths."""
    if float(atol) < 0.0 or float(rtol) < 0.0:
        raise CachedSessionInvariantError("parity tolerances must be non-negative")
    if cached.transcript_sha256 != fresh.transcript_sha256:
        raise CachedSessionInvariantError("cached and fresh controls used different transcript token hashes")
    if cached.terminal_token_ids != fresh.terminal_token_ids:
        raise CachedSessionInvariantError("cached and fresh controls used different terminal-token policies")
    if cached.repetition_penalty != fresh.repetition_penalty:
        raise CachedSessionInvariantError("cached and fresh controls used different repetition penalties")
    if cached.first_token_logits.shape != fresh.first_token_logits.shape:
        raise CachedSessionInvariantError("cached and fresh first-token logit shapes differ")
    if not bool(torch.isfinite(cached.first_token_logits).all()) or not bool(
        torch.isfinite(fresh.first_token_logits).all()
    ):
        raise CachedSessionInvariantError("non-finite first-token logits cannot pass parity")

    difference = (cached.first_token_logits - fresh.first_token_logits).abs()
    denominator = fresh.first_token_logits.abs().clamp_min(torch.finfo(torch.float32).tiny)
    max_abs = float(difference.max().item()) if difference.numel() else 0.0
    max_relative = float((difference / denominator).max().item()) if difference.numel() else 0.0
    logits_close = bool(
        torch.allclose(
            cached.first_token_logits,
            fresh.first_token_logits,
            atol=float(atol),
            rtol=float(rtol),
        )
    )
    first_equal = cached.first_greedy_token_id == fresh.first_greedy_token_id
    sequence_equal = torch.equal(cached.generated_token_ids, fresh.generated_token_ids)
    rope_deltas_equal = torch.equal(cached.rope_deltas, fresh.rope_deltas)
    return NoMaskParityReport(
        atol=float(atol),
        rtol=float(rtol),
        max_abs_logit_difference=max_abs,
        max_relative_logit_difference=max_relative,
        first_token_logits_close=logits_close,
        first_greedy_token_equal=first_equal,
        full_greedy_sequence_equal=sequence_equal,
        rope_deltas_equal=rope_deltas_equal,
        cached_vision_encoder_calls=cached.vision_encoder_calls,
        fresh_vision_encoder_calls=fresh.vision_encoder_calls,
    )


def assert_no_mask_parity(
    cached: StageBContinuationResult,
    fresh: StageBContinuationResult,
    *,
    atol: float,
    rtol: float,
) -> NoMaskParityReport:
    """Fail closed on logit, greedy, transcript, rope, or vision mismatch."""
    report = compare_no_mask_parity(cached, fresh, atol=atol, rtol=rtol)
    if not report.passed:
        raise CachedSessionInvariantError(
            "cached-vs-fresh no-mask parity failed: "
            f"logits_close={report.first_token_logits_close}, "
            f"first_greedy_equal={report.first_greedy_token_equal}, "
            f"full_greedy_equal={report.full_greedy_sequence_equal}, "
            f"rope_deltas_equal={report.rope_deltas_equal}, "
            f"max_abs={report.max_abs_logit_difference}, "
            f"cached_vision_calls={report.cached_vision_encoder_calls}, "
            f"fresh_vision_calls={report.fresh_vision_encoder_calls}"
        )
    return report
