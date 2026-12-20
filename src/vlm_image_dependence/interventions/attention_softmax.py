"""Attention softmax."""

from __future__ import annotations

import math
import types
from typing import Any

import torch
from torch import nn

SOFTMAX_WORKSPACE_BYTES = 64 * 1024 * 1024

SOFTMAX_THRESHOLD_BYTES = 512 * 1024 * 1024


def attention_softmax(
    scores: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    workspace_bytes: int = SOFTMAX_WORKSPACE_BYTES,
    threshold_bytes: int = SOFTMAX_THRESHOLD_BYTES,
) -> torch.Tensor:
    """Apply native FP32 softmax to complete key rows, then cast each row."""
    if scores.numel() * 4 <= threshold_bytes:
        return nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(output_dtype)
    if scores.requires_grad or not scores.is_contiguous():
        raise ValueError("Bounded attention softmax requires contiguous inference scores")
    if scores.ndim < 2 or workspace_bytes < 4 * scores.shape[-1]:
        raise ValueError("Softmax workspace must fit at least one complete key row")
    row_size = scores.shape[-1]
    rows_per_chunk = max(1, workspace_bytes // (4 * row_size))
    flat = scores.view(-1, row_size)
    result = torch.empty_like(scores, dtype=output_dtype)
    target = result.view(-1, row_size)
    for start in range(0, len(flat), rows_per_chunk):
        stop = min(start + rows_per_chunk, len(flat))
        target[start:stop].copy_(
            nn.functional.softmax(flat[start:stop], dim=-1, dtype=torch.float32).to(output_dtype)
        )
    return result


def prefill_attention_softmax(scores: torch.Tensor, *, output_dtype: torch.dtype) -> torch.Tensor:
    """Bound only the square initial prefill; keep cached append/decode native.

    Rectangular CUDA softmax rows can select a different kernel when grouped.
    Stage B uses the original native schedule, matching the intervention hooks.
    """
    if scores.shape[-2] != scores.shape[-1]:
        return nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(output_dtype)
    return attention_softmax(scores, output_dtype=output_dtype)


def _qwen_vl_forward(
    self: Any,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: Any = None,
    past_key_value: Any = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Any = None,
    position_embeddings: Any = None,
) -> Any:
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        apply_multimodal_rotary_pos_emb,
        repeat_kv,
    )

    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_multimodal_rotary_pos_emb(
        query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
    )

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    # repeat k/v heads if n_kv_heads < n_heads
    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)

    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

    if attention_mask is not None:  # no matter the length, we just slice it
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    # Fix precision issues in Qwen2-VL float16 inference
    # Replace inf values with zeros in attention weights to prevent NaN propagation
    if query_states.dtype == torch.float16:
        attn_weights = torch.where(torch.isinf(attn_weights), torch.zeros_like(attn_weights), attn_weights)

    # upcast attention to fp32
    attn_weights = prefill_attention_softmax(attn_weights, output_dtype=query_states.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
    attn_output = torch.matmul(attn_weights, value_states)

    if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, -1)

    attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights, past_key_value


def _qwen_text_eager(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> Any:
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
    attn_weights = prefill_attention_softmax(attn_weights, output_dtype=query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()
    return attn_output, attn_weights


def enable_bounded_attention_softmax(model: Any) -> dict[str, Any]:
    """Install a model-local eager path; never alter Transformers globals."""
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLAttention

    is_vl = model.config.model_type == "qwen2_5_vl"
    layers = model.model.language_model.layers if is_vl else model.model.layers
    expected_type = Qwen2_5_VLAttention if is_vl else Qwen2Attention
    for layer in layers:
        attention = layer.self_attn
        if (
            type(attention) is not expected_type
            or attention.training
            or attention.config._attn_implementation != "eager"
        ):
            raise ValueError("Bounded softmax requires native eager Qwen attention in eval mode")
        if hasattr(attention, "_attention_before_bounded_softmax"):
            raise ValueError("Bounded softmax already installed")
    if is_vl:
        replacement = _qwen_vl_forward
    else:
        native = Qwen2Attention.forward
        namespace = {**native.__globals__, "eager_attention_forward": _qwen_text_eager}
        replacement = types.FunctionType(
            native.__code__, namespace, native.__name__, native.__defaults__, native.__closure__
        )
        replacement.__kwdefaults__ = native.__kwdefaults__
    for layer in layers:
        attention = layer.self_attn
        attention._attention_before_bounded_softmax = attention.forward
        attention.forward = types.MethodType(replacement, attention)
    return {
        "attention_softmax_workspace_bytes": SOFTMAX_WORKSPACE_BYTES,
        "attention_softmax_threshold_bytes": SOFTMAX_THRESHOLD_BYTES,
        "attention_softmax_scope": "native_eager_square_prefill_complete_key_rows",
        "attention_matrix_products": "native_full_shape",
    }
