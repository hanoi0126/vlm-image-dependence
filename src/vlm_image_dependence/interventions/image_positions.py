"""Image positions."""

from __future__ import annotations

import torch
from transformers import PreTrainedTokenizer


def find_vision_token_positions(
    input_ids: torch.Tensor,
    tokenizer: PreTrainedTokenizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Detect vision token positions in input_ids.

    For Qwen2.5-VL:
    - Vision tokens are between <|vision_start|> and <|vision_end|>
    - Or image_pad token (151655) is used as vision token

    Args:
        input_ids: (batch_size, seq_len) input token IDs
        tokenizer: Tokenizer instance

    Returns:
        vision_mask: (batch_size, seq_len) boolean mask (True = vision token)
        text_mask: (batch_size, seq_len) boolean mask (True = text token)
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    vision_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    image_pad_id = 151655  # Qwen2.5-VL image_pad token ID

    vision_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)

    for b in range(batch_size):
        ids = input_ids[b].tolist()

        in_vision = False
        for i, token_id in enumerate(ids):
            if token_id == vision_start_id:
                in_vision = True
                continue
            if token_id == vision_end_id:
                in_vision = False
                continue
            if in_vision:
                vision_mask[b, i] = True

        # Fallback: mark image_pad tokens
        if not vision_mask[b].any():
            for i, token_id in enumerate(ids):
                if token_id == image_pad_id:
                    vision_mask[b, i] = True

    text_mask = ~vision_mask
    return vision_mask, text_mask
