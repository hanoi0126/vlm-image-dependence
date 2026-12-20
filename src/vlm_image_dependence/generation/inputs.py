"""Inputs."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from vlm_image_dependence.interventions.attention_knockout import (
    ASSISTANT_HEADER_TEXT,
    split_turn2_prefill_rows,
)


def split_single_turn_prefix(
    batch: dict[str, Any], vision_end_id: int, newline_id: int
) -> tuple[dict[str, Any], Any, Any]:
    ids = batch["input_ids"]
    endings = (ids[0] == vision_end_id).nonzero(as_tuple=True)[0]
    if len(endings) != 1:
        raise ValueError("Single-turn protocol requires exactly one image")
    stop = int(endings[0]) + 1
    if int(ids[0, stop]) != newline_id:
        raise ValueError("Image prefix must end with a separate newline before information/question")
    prefix = dict(batch)
    prefix["input_ids"] = ids[:, :stop]
    prefix["attention_mask"] = batch["attention_mask"][:, :stop]
    return prefix, ids[:, stop : stop + 1], ids[:, stop + 1 :]


def _single_inputs(
    loaded: Any,
    image: Image.Image,
    item: dict[str, Any],
    question: str,
    information: str,
    assistant_prefix: str = "",
) -> tuple[Any, str, Any, Any, int]:
    text = "\n" + ((str(item[information]) + "\n\n") if information != "none" else "") + question
    messages = [
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}
    ]
    templated = (
        loaded.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        + assistant_prefix
    )
    batch = loaded.processor(text=[templated], images=[image], return_tensors="pt", padding=False)
    device = next(loaded.model.parameters()).device
    batch = {
        k: v.to(device)
        for k, v in batch.items()
        if k in {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
    }
    tokenizer = loaded.processor.tokenizer
    newline_ids = tokenizer("\n", add_special_tokens=False)["input_ids"]
    if len(newline_ids) != 1:
        raise ValueError("Expected one newline token")
    prefix, tail, suffix = split_single_turn_prefix(
        batch, tokenizer.convert_tokens_to_ids("<|vision_end|>"), newline_ids[0]
    )
    header = tokenizer(
        ASSISTANT_HEADER_TEXT + assistant_prefix, add_special_tokens=False, return_tensors="pt"
    )["input_ids"].to(device)
    header_rows = split_turn2_prefill_rows(suffix, assistant_header_input_ids=header)
    if not torch.equal(torch.cat([prefix["input_ids"], tail, suffix], dim=1), batch["input_ids"]):
        raise ValueError("Split single-turn input changed the native transcript")
    # The shared prefill routine accepts exact tokens; its 'gold reply' here is
    # just the image/question separator, not a fabricated assistant turn.
    return prefix, templated, tail, suffix, header_rows


def _internvl_inputs(
    loaded: Any,
    image: Image.Image,
    item: dict[str, Any],
    question: str,
    information: str,
    assistant_prefix: str,
) -> tuple[Any, str, Any, Any, int]:
    processor = loaded.processor
    tokenizer = processor.tokenizer
    pixels = processor.pixels(image)
    tiles = int(pixels.shape[0])

    def ids(text: str) -> torch.Tensor:
        return tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(pixels.device)

    if item.get("turn_structure") == "single":
        text = (str(item[information]) + "\n\n" if information != "none" else "") + question
        templated = processor.render(
            [("user", "<image>\n" + text), ("assistant", None)],
            tile_count=tiles,
            assistant_prefix=assistant_prefix,
        )
        batch = processor.batch(templated, pixels)
        newline = ids("\n")
        if newline.shape[1] != 1:
            raise ValueError("InternVL ChatML image boundary requires one newline token")
        prefix, tail, suffix = split_single_turn_prefix(
            batch, tokenizer.convert_tokens_to_ids("</img>"), int(newline[0, 0])
        )
        header_rows = split_turn2_prefill_rows(
            suffix, assistant_header_input_ids=ids(ASSISTANT_HEADER_TEXT + assistant_prefix)
        )
        if not torch.equal(torch.cat([prefix["input_ids"], tail, suffix], dim=1), batch["input_ids"]):
            raise ValueError("InternVL single-turn split changed the native transcript")
        return prefix, templated, tail, suffix, header_rows
    first_question = first_turn_question(item, information)
    reply = item.get("turn1_answer", "Ready.")
    user_text = "<image>\n" + first_question
    templated = processor.render([("user", user_text), ("assistant", None)], tile_count=tiles)
    batch = processor.batch(templated, pixels)
    reply_ids = ids(reply + "<|im_end|>\n")
    suffix = ids(f"<|im_start|>user\n{question}<|im_end|>\n{ASSISTANT_HEADER_TEXT}{assistant_prefix}")
    header_rows = split_turn2_prefill_rows(
        suffix, assistant_header_input_ids=ids(ASSISTANT_HEADER_TEXT + assistant_prefix)
    )
    whole = processor.render(
        [("user", user_text), ("assistant", reply), ("user", question), ("assistant", None)],
        tile_count=tiles,
        assistant_prefix=assistant_prefix,
    )
    if not torch.equal(
        torch.cat([batch["input_ids"], reply_ids, suffix], dim=1), processor.batch(whole, pixels)["input_ids"]
    ):
        raise ValueError("InternVL cached transcript differs from its native conversation template")
    return batch, templated, reply_ids, suffix, header_rows


def first_turn_question(item: dict[str, Any], information: str) -> str:
    """Both archived backends appended the description to the first question."""
    question = item.get("turn1_question", "Keep this image available for my next question. Reply only Ready.")
    if information == "none":
        return question
    return question + "\n\nAdditional information:\n" + str(item[information])


def _inputs(
    loaded: Any,
    image: Image.Image,
    item: dict[str, Any],
    question: str,
    information: str,
    assistant_prefix: str = "",
) -> tuple[Any, str, Any, Any, int]:
    if loaded.provenance.get("model_family") == "internvl3":
        return _internvl_inputs(loaded, image, item, question, information, assistant_prefix)
    if item.get("turn_structure") == "single":
        return _single_inputs(loaded, image, item, question, information, assistant_prefix)
    first_question = first_turn_question(item, information)
    reply = item.get("turn1_answer", "Ready.")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": first_question}],
        }
    ]
    templated = loaded.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = loaded.processor(text=[templated], images=[image], return_tensors="pt", padding=False)
    device = next(loaded.model.parameters()).device
    batch = {
        k: v.to(device)
        for k, v in batch.items()
        if k in {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
    }
    tokenizer = loaded.processor.tokenizer

    def ids(text: str) -> torch.Tensor:
        return tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)

    reply_ids = ids(reply + "<|im_end|>\n")
    prefix_text = f"<|im_start|>user\n{question}<|im_end|>\n{ASSISTANT_HEADER_TEXT}{assistant_prefix}"
    prefix_ids = ids(prefix_text)
    header_rows = split_turn2_prefill_rows(
        prefix_ids, assistant_header_input_ids=ids(ASSISTANT_HEADER_TEXT + assistant_prefix)
    )
    # Compare against the tokenizer applied to the complete chat template.
    whole = messages + [{"role": "assistant", "content": reply}, {"role": "user", "content": question}]
    whole_template = (
        loaded.processor.apply_chat_template(whole, tokenize=False, add_generation_prompt=True)
        + assistant_prefix
    )
    whole_batch = loaded.processor(text=[whole_template], images=[image], return_tensors="pt", padding=False)
    if not torch.equal(
        torch.cat([batch["input_ids"], reply_ids, prefix_ids], dim=1).cpu(), whole_batch["input_ids"]
    ):
        raise ValueError("Cached transcript differs from the native chat template")
    return batch, templated, reply_ids, prefix_ids, header_rows


def intervention_edges(cell: dict[str, Any]) -> dict[str, int]:
    phases = cell["attention_audit"]["phases"]
    prefill = phases["cached_query_append"]
    transition = cell["turn2_transition"]
    header_start = transition["full_transcript_length"] - transition["assistant_header_row_count"]
    header_edges = 0
    for layer in prefill.get("per_layer", {"all": prefill}).values():
        positions = (layer if "selected_query_absolute_rows" in layer else prefill)[
            "selected_query_absolute_rows"
        ]
        per_row = layer["selected_edge_count"] // len(positions) if positions else 0
        if per_row * len(positions) != layer["selected_edge_count"]:
            raise ValueError("Unequal selected prefill edge counts within one layer")
        header_edges += sum(pos >= header_start for pos in positions) * per_row
    return {
        "question_selected_edges": prefill["selected_edge_count"] - header_edges,
        "header_selected_edges": header_edges,
        "decode_selected_edges": phases["assistant_decode"]["selected_edge_count"],
        "generation_selected_edges": phases["assistant_decode"]["selected_edge_count"] + header_edges,
    }
