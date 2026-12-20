"""Gold prefill."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import torch

from vlm_image_dependence.generation.cached_session import (
    CachedSessionInvariantError,
    QwenCachedConversationSession,
    StageACacheState,
    _cache_seq_length,
    _count_vision_forwards,
    _isolated_rope_deltas,
    image_token_mask,
    token_ids_sha256,
)
from vlm_image_dependence.interventions.image_positions import (
    find_vision_token_positions,
)


class GoldTurnPrefillSession(QwenCachedConversationSession):
    """Cached session whose Stage A is a teacher-forced Turn 1, not a generation."""

    @torch.inference_mode()
    def generate_turn1_reply(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        max_new_tokens: int,
    ) -> dict[str, Any]:
        """Greedy-generate the model's own Turn-1 reply, for use as the teacher-forced reply.

        The auxiliary model-generated Turn 1 still has to branch Full and Block
        from one Turn-1 state, so the reply is generated once and then handed to
        :meth:`prefill_gold_stage_a` in every access condition.  The generated
        tokens are returned as ids and are never decoded and re-tokenized.

        Decoding replays the session's frozen policy (repetition penalty and
        terminal ids), which is the policy Stage B uses.  No attention
        intervention may be installed while this runs; the caller owns that.
        The terminal token is not part of ``reply_token_ids``: the caller closes
        the turn with its own boundary, exactly as for the gold reply.
        """
        required = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
        missing = sorted(required.difference(batch))
        unexpected = sorted(set(batch).difference(required))
        if missing or unexpected:
            raise CachedSessionInvariantError(
                f"Stage-A batch fields differ from the image-only contract: missing={missing}, extra={unexpected}"
            )
        if int(max_new_tokens) < 1:
            raise CachedSessionInvariantError("max_new_tokens must be positive")
        prompt_ids = batch["input_ids"]
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
            raise CachedSessionInvariantError("Stage-A input_ids must have shape [1, prompt_length]")

        generation_kwargs: dict[str, Any] = {
            "input_ids": prompt_ids,
            "attention_mask": batch["attention_mask"],
            "pixel_values": batch["pixel_values"],
            "image_grid_thw": batch["image_grid_thw"],
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "repetition_penalty": self.generation_policy.repetition_penalty,
            "use_cache": True,
            "return_dict_in_generate": True,
            "return_legacy_cache": False,
        }
        if self.generation_policy.terminal_token_ids:
            generation_kwargs["eos_token_id"] = list(self.generation_policy.terminal_token_ids)
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if isinstance(pad_token_id, int):
            generation_kwargs["pad_token_id"] = int(pad_token_id)

        with (
            self._exclusive(),
            _count_vision_forwards(self.model) as vision_count,
            _isolated_rope_deltas(self.model, None),
        ):
            outputs = self.model.generate(**generation_kwargs)

        if vision_count() != 1:
            raise CachedSessionInvariantError(
                f"Turn-1 generation must encode the image exactly once; observed {vision_count()}"
            )
        sequences = getattr(outputs, "sequences", None)
        if not isinstance(sequences, torch.Tensor) or sequences.ndim != 2 or sequences.shape[0] != 1:
            raise CachedSessionInvariantError("generate must return batch-one sequences")
        prompt_length = int(prompt_ids.shape[1])
        if sequences.shape[1] < prompt_length or not torch.equal(sequences[:, :prompt_length], prompt_ids):
            raise CachedSessionInvariantError(
                "generated sequence does not preserve the exact Turn-1 prompt prefix"
            )

        generated = [int(value) for value in sequences[0, prompt_length:].tolist()]
        terminal = set(self.generation_policy.terminal_token_ids)
        stop = next((index for index, token in enumerate(generated) if token in terminal), None)
        reply = generated if stop is None else generated[:stop]
        return {
            "generated_token_ids": generated,
            "reply_token_ids": reply,
            "new_tokens": len(generated),
            "terminal_token_id": (None if stop is None else generated[stop]),
            # Stopped for lack of budget rather than by closing the turn.
            "cap_hit": bool(stop is None and len(generated) >= int(max_new_tokens)),
            "vision_encoder_calls": vision_count(),
        }

    @torch.inference_mode()
    def prefill_gold_stage_a(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        gold_reply_input_ids: torch.Tensor,
        templated_prompt: str | None = None,
    ) -> StageACacheState:
        """Build a Stage-A cache over ``[question prompt || gold reply]``.

        ``batch`` is the image-bearing prompt through the assistant generation
        header; ``gold_reply_input_ids`` is the complete assistant reply
        including its turn-end boundary.  Nothing is sampled: the returned cache
        covers every token but the last, which is returned as the uncached tail.
        """
        required = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
        missing = sorted(required.difference(batch))
        unexpected = sorted(set(batch).difference(required))
        if missing or unexpected:
            raise CachedSessionInvariantError(
                f"Stage-A batch fields differ from the image-only contract: missing={missing}, extra={unexpected}"
            )

        prompt_ids = batch["input_ids"]
        prompt_mask = batch["attention_mask"]
        pixel_values = batch["pixel_values"]
        image_grid_thw = batch["image_grid_thw"]
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
            raise CachedSessionInvariantError("Stage-A input_ids must have shape [1, prompt_length]")
        if prompt_mask.shape != prompt_ids.shape or not bool(torch.all(prompt_mask == 1)):
            raise CachedSessionInvariantError(
                "batch-one Stage A must be unpadded with an all-one attention mask"
            )
        if (
            gold_reply_input_ids.ndim != 2
            or gold_reply_input_ids.shape[0] != 1
            or gold_reply_input_ids.shape[1] < 1
        ):
            raise CachedSessionInvariantError("gold_reply_input_ids must have shape [1, positive_length]")

        gold_ids = gold_reply_input_ids.to(device=prompt_ids.device, dtype=torch.long)
        full_ids = torch.cat([prompt_ids, gold_ids], dim=1)
        # The cache must cover everything except the final token, which
        # ``continue_cached`` re-processes together with the Stage-B suffix.
        cache_prompt_ids = full_ids[:, :-1]
        cache_prompt_mask = prompt_mask.new_ones(cache_prompt_ids.shape)

        generation_kwargs: dict[str, Any] = {
            "input_ids": cache_prompt_ids,
            "attention_mask": cache_prompt_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "min_new_tokens": 1,
            "max_new_tokens": 1,
            "do_sample": False,
            "repetition_penalty": self.generation_policy.repetition_penalty,
            "use_cache": True,
            "return_dict_in_generate": True,
            "return_legacy_cache": False,
        }
        if self.generation_policy.terminal_token_ids:
            generation_kwargs["eos_token_id"] = list(self.generation_policy.terminal_token_ids)
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if isinstance(pad_token_id, int):
            generation_kwargs["pad_token_id"] = int(pad_token_id)

        with (
            self._exclusive(),
            _count_vision_forwards(self.model) as vision_count,
            _isolated_rope_deltas(self.model, None) as rope_snapshot,
        ):
            outputs = self.model.generate(**generation_kwargs)
            rope_deltas = rope_snapshot()

        if vision_count() != 1:
            raise CachedSessionInvariantError(
                f"Stage A must encode the image exactly once; observed {vision_count()} vision forwards"
            )

        sequences = getattr(outputs, "sequences", None)
        cache = getattr(outputs, "past_key_values", None)
        if not isinstance(sequences, torch.Tensor) or sequences.ndim != 2 or sequences.shape[0] != 1:
            raise CachedSessionInvariantError("generate must return batch-one sequences")
        prefix_length = int(cache_prompt_ids.shape[1])
        if sequences.shape[1] != prefix_length + 1 or not torch.equal(
            sequences[:, :prefix_length], cache_prompt_ids
        ):
            raise CachedSessionInvariantError(
                "generate did not preserve the exact teacher-forced Stage-A prefix"
            )

        cache_length = _cache_seq_length(cache)
        if cache_length != prefix_length:
            raise CachedSessionInvariantError(
                "Transformers cache-tail invariant changed: "
                f"expected a prefill cache of length {prefix_length}, observed {cache_length}. "
                "Do not continue until this version-specific path is re-audited."
            )

        # Everything downstream must see the *gold* transcript, never the token
        # ``generate`` happened to produce.  That token was never cached.
        uncached_tail = full_ids[:, cache_length:]
        if uncached_tail.shape != (1, 1):
            raise CachedSessionInvariantError("the gold Stage-A tail must be exactly one token")

        if getattr(self.model, "image_context_token_id", None) is None:
            vision_mask, _ = find_vision_token_positions(prompt_ids, self.tokenizer)
        else:
            vision_mask = image_token_mask(self.model, self.tokenizer, prompt_ids)
        image_key_indices = tuple(int(value) for value in torch.where(vision_mask[0])[0].tolist())
        if not image_key_indices:
            raise CachedSessionInvariantError("Stage-A prompt contains no detectable image tokens")
        if max(image_key_indices) >= cache_length:
            raise CachedSessionInvariantError(
                "not all absolute image-key positions are present in the saved cache"
            )

        full_attention_mask = prompt_mask.new_ones(full_ids.shape)
        template_payload = templated_prompt if templated_prompt is not None else token_ids_sha256(prompt_ids)
        template_sha256 = hashlib.sha256(template_payload.encode("utf-8")).hexdigest()

        return StageACacheState(
            past_key_values=cache,
            cache_seq_length=cache_length,
            next_cache_position=torch.tensor([cache_length], dtype=torch.long, device=sequences.device),
            prompt_input_ids=prompt_ids.detach().clone(),
            prompt_attention_mask=prompt_mask.detach().clone(),
            # The teacher-forced assistant tokens stand in for "what Stage A
            # contributed after the prompt".  ``stage_a_generated_tokens`` feeds
            # the phase schedule, so it must count the gold reply, not 128.
            generated_token_ids=gold_ids.detach().clone(),
            full_stage_a_input_ids=full_ids.detach().clone(),
            full_stage_a_attention_mask=full_attention_mask.detach().clone(),
            uncached_tail_input_ids=uncached_tail.detach().clone(),
            last_generated_token_id=int(full_ids[0, -1].item()),
            rope_deltas=rope_deltas,
            image_key_indices=image_key_indices,
            pixel_values=pixel_values.detach().clone(),
            image_grid_thw=image_grid_thw.detach().clone(),
            stage_a_template_sha256=template_sha256,
            stage_a_token_sha256=token_ids_sha256(full_ids),
            vision_encoder_calls=vision_count(),
        )
