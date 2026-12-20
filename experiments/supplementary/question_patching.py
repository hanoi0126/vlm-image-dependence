"""Question-state interventions (Fig. C.9a) with the Qwen2.5-VL cache API."""

import argparse
import hashlib
import json
from copy import deepcopy
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image

from vlm_image_dependence.datasets.manifests import input_name
from vlm_image_dependence.models.registry import MODELS

MODEL_ID = MODELS["32b"].model_id
REVISION = MODELS["32b"].revision


def verified_image(root, item):
    """Decode the exact bytes checked against the input manifest."""
    payload = (root / item["image_path"]).read_bytes()
    if item.get("image_sha256") != hashlib.sha256(payload).hexdigest():
        raise ValueError(f"Missing or mismatched image hash for {item['item_id']}")
    with Image.open(BytesIO(payload)) as img:
        return img.convert("RGB")


def attention_mask(start, length, image_positions, block, dtype):
    """Causal additive bias for a text block appended to a cached history."""
    if (
        length <= 0
        or image_positions.numel() == 0
        or image_positions.min() < 0
        or image_positions.max() >= start
    ):
        raise ValueError("Image tokens must precede the text block")
    positions = torch.arange(start + length, device=image_positions.device)
    keep = positions[None, :] <= positions[start:, None]
    if block:
        keep[:, image_positions] = False
    m = torch.zeros_like(keep, dtype=dtype)
    return m.masked_fill_(~keep, torch.finfo(dtype).min)[None, None]


def copy_positions(destination, source, start, end, layers):
    """Copy a half-open span in a private recipient cache, leaving the donor intact."""
    if not 0 <= start < end <= min(destination.get_seq_length(), source.get_seq_length()):
        raise ValueError("Invalid patch range")
    for layer in layers:
        for bank in ("key_cache", "value_cache"):
            dst = getattr(destination, bank)[layer][:, :, start:end, :]
            src = getattr(source, bank)[layer][:, :, start:end, :]
            if src.shape != dst.shape:
                raise ValueError(f"Cache shapes differ in layer {layer}")
            dst.copy_(src)


def patch_trials(history, question, filler, cue, step):
    """Yield (recipient, condition, logits) with no image access after the question.

    step(cache, token_ids, blocked) returns the updated cache and next-token logits.
    The history is the common first turn, encoded with full image access.
    """
    if not question or len(filler) != len(question):
        raise ValueError("Question and filler lengths must match and be positive")
    left = history.get_seq_length()
    right = left + len(question)
    layer_count = len(history.key_cache)
    half = layer_count // 2
    caches = {}
    for blocked in (False, True):
        cache, _ = step(deepcopy(history), question, blocked)
        caches[blocked], _ = step(cache, filler, True)
    patches = {
        "self": range(layer_count),
        "question_all": range(layer_count),
        "question_first_half": range(half),
        "question_last_half": range(half, layer_count),
    }
    for blocked, recipient in caches.items():
        arm = "blocked" if blocked else "allowed"
        donor = caches[not blocked]
        _, logits = step(deepcopy(recipient), cue, True)
        yield arm, "unpatched", logits
        for name, layers in patches.items():
            work = deepcopy(recipient)
            work.crop(right)
            copy_positions(work, recipient if name == "self" else donor, left, right, layers)
            # Regenerate the entire filler from the patched question.
            work, _ = step(work, filler, True)
            _, patched = step(work, cue, True)
            if name == "self" and not torch.equal(logits, patched):
                raise RuntimeError("Self-patching changed the logits")
            yield arm, name, patched
        work = deepcopy(recipient)
        copy_positions(work, donor, right, right + len(filler), range(layer_count))
        _, control = step(work, cue, True)
        yield arm, "control_suffix", control


def evaluate(item, image, model, processor):
    def ids(s):
        return processor.tokenizer.encode(s, add_special_tokens=False)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": item["turn1_question"]},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": item["turn1_answer"]}],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    seq = inputs.input_ids[0]
    suffix = ids("<|im_end|>\n")
    if seq[-len(suffix) :].tolist() != suffix:
        raise ValueError("Unexpected assistant turn ending")
    vision = (seq == model.config.image_token_id).nonzero().flatten()
    initial = model(**inputs, use_cache=True)
    history, delta = initial.past_key_values, int(initial.rope_deltas.item())
    del initial

    def step(cache, tokens, blocked):
        start = cache.get_seq_length()
        pos = torch.arange(start, start + len(tokens), device=model.device)
        output = model(
            input_ids=torch.tensor([tokens], device=model.device),
            position_ids=(pos + delta)[None, None, :].expand(3, 1, -1),
            cache_position=pos,
            past_key_values=cache,
            attention_mask=attention_mask(start, len(tokens), vision, blocked, model.dtype),
            use_cache=True,
        )
        return output.past_key_values, output.logits[0, -1].float()

    question = ids("<|im_start|>user\n" + item["question"])
    filler = ids(" I will consider the information already available before giving the final response." * 5)[
        : len(question)
    ]
    cue = ids("<|im_end|>\n<|im_start|>assistant\nThe answer is")
    digits = [ids(str(i)) for i in range(7)]
    if not all(len(t) == 1 for t in digits):
        raise ValueError("Each digit must map to one token")
    for arm, condition, scores in patch_trials(history, question, filler, cue, step):
        logits = scores[[t[0] for t in digits]].tolist()
        yield dict(
            item=item["item_id"],
            arm=arm,
            condition=condition,
            target=str(item["answer"]),
            logits=dict(zip("0123456", logits, strict=False)),
            pred=str(max(range(7), key=logits.__getitem__)),
        )


@torch.inference_mode()
def main():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.output.exists() or (args.limit is not None and args.limit < 1):
        p.error("Choose a new output path and a positive limit")
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines() if s.strip()]
    if input_name(rows) != "replay":
        p.error("Use the complete replay manifest for the question-state experiment")
    items = rows[: args.limit]
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, max_pixels=1280 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": args.device},
    ).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for item in items:
            with verified_image(args.manifest.parent, item) as image:
                trials = list(evaluate(item, image, model, proc))
            for trial in trials:
                trial.update(image_sha256=item["image_sha256"], revision=REVISION, planned_images=len(items))
                out.write(json.dumps(trial) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
