"""Qwen3-VL text attention, including matched SDPA baselines and staged image-KV swaps."""

import copy
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from importlib import import_module

import torch
from PIL import Image

from vlm_image_dependence.datasets import prompts as protocol

MODEL = "Qwen/Qwen3-VL-32B-Instruct"
REVISION = "0cfaf48183f594c314753d30a4c4974bc75f3ccb"


@dataclass(frozen=True)
class Layout:
    """Absolute input positions for one multimodal transcript."""

    qstart: int
    header: int
    prompt: int
    vfirst: int
    vlast: int
    mode: str = "cot"
    assistant_prefix: str = ""

    @property
    def visual_tokens(self) -> int:
        return self.vlast - self.vfirst + 1


KVCache = dict[int, tuple[torch.Tensor, torch.Tensor]]


@dataclass
class AttentionState:
    """Data exchanged by a decoder pre-hook and its attention function."""

    layout: Layout
    cell: dict
    donor: KVCache | None = None
    swap_step: int | None = None
    capture: bool = False
    pos: torch.Tensor | None = None
    masked_layers: set[int] = field(default_factory=set)
    swapped: set[int] = field(default_factory=set)
    captured: KVCache = field(default_factory=dict)


def blocked_rows(pos, layer, cell, qstart, header, prompt, depth=64):
    """Question, header and decode boundaries are absolute, zero based."""
    groups = cell.get("row_group_layer_starts")
    if groups is not None:
        masks = {
            "question": (pos >= qstart) & (pos < header),
            "header": (pos >= header) & (pos < prompt),
            "decode": pos >= prompt,
        }
        out = torch.zeros_like(pos, dtype=torch.bool)
        for name, start in groups.items():
            if start is not None and layer >= start:
                out |= masks[name]
        return out
    out = (
        (pos >= qstart) & (pos < header)
        if cell.get("block_question_image_access", False)
        else torch.zeros_like(pos, dtype=torch.bool)
    )
    start = cell.get("blocked_layer_start", depth)
    if layer >= start:
        out |= pos >= header
    tau = cell.get("answer_image_access_cutoff", "full")
    if tau not in ("full", None):
        out |= pos >= (header if tau == 0 else prompt + tau - 1)
    return out


class Engine:
    """One image at a time on the sole visible CUDA device.

    Use the interventions() context around a set of calls. Registration is
    scoped to the language layers of this instance. Vision keeps stock SDPA.
    """

    def __init__(self):
        from transformers import AutoProcessor

        try:
            qwen3 = import_module("transformers.models.qwen3_vl.modeling_qwen3_vl")
        except ModuleNotFoundError as exc:
            raise ImportError("See docs/supplementary.md#qwen3-vl for Qwen3 setup") from exc

        if torch.cuda.device_count() != 1:
            raise RuntimeError("Select a single device with CUDA_VISIBLE_DEVICES")
        self.proc = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        self.model = qwen3.Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL,
            revision=REVISION,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda:0"},
            local_files_only=True,
        ).eval()
        self.layers = self.model.model.language_model.layers
        if len(self.layers) != 64:
            raise ValueError("The paper settings assume 64 decoder layers")
        self.state: AttentionState | None = None
        self.attention_ids = {id(layer.self_attn) for layer in self.layers}

    @contextmanager
    def interventions(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        key = f"image_dependence_{id(self)}"
        if key in ALL_ATTENTION_FUNCTIONS:
            raise RuntimeError("Adapter is already active")
        with ExitStack() as context:
            context.enter_context(torch.no_grad())
            context.callback(
                torch.use_deterministic_algorithms,
                torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
            )
            torch.use_deterministic_algorithms(True)
            self.original_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
            # Avoid replacing SDPA globally. Give only this model's language
            # attention modules a temporary implementation in the local registry.
            ALL_ATTENTION_FUNCTIONS[key] = self.attention
            context.callback(ALL_ATTENTION_FUNCTIONS.__delitem__, key)
            for layer in self.layers:
                module = layer.self_attn
                context.callback(setattr, module, "config", module.config)
                module.config = copy.copy(module.config)
                module.config._attn_implementation = key
                handle = module.register_forward_pre_hook(self.hook, with_kwargs=True)
                context.callback(handle.remove)
            self.active = True
            context.callback(setattr, self, "active", False)
            context.callback(setattr, self, "state", None)
            yield self

    def build(self, item, mode="cot", info="none", budget=1280, image_path=None):
        self.proc.image_processor.size["longest_edge"] = budget * 32**2
        with Image.open(image_path or item["image_path"]) as source:
            image = source.convert("RGB")
        question = protocol.question_text(item, mode)
        prefix = protocol.assistant_prefix(mode)

        def user(text):
            return {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": text}],
            }

        if item.get("turn_structure") == "single":
            text = "\n" + (str(item[info]) + "\n\n" if info != "none" else "") + question
            msgs = [user(text)]
        else:
            first = item.get(
                "turn1_question",
                "Keep this image available for my next question. Reply only Ready.",
            )
            if info != "none":
                first += "\n\nAdditional information:\n" + str(item[info])
            msgs = [
                user(first),
                {"role": "assistant", "content": item.get("turn1_answer", "Ready.")},
                {"role": "user", "content": question},
            ]
        raw = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
        x = self.proc(text=[raw], images=[image], return_tensors="pt").to("cuda")
        tok = self.proc.tokenizer
        ids = x.input_ids[0].tolist()
        starts = [i for i, t in enumerate(ids) if t == tok.convert_tokens_to_ids("<|im_start|>")]
        v = (x.input_ids[0] == self.model.config.image_token_id).nonzero().flatten()
        if not len(v) or int(v[-1]) - int(v[0]) + 1 != len(v):
            raise ValueError("Expected one contiguous sequence of image tokens")
        if item.get("turn_structure") == "single":
            end = ids.index(tok.convert_tokens_to_ids("<|vision_end|>"))
            newline = tok("\n", add_special_tokens=False)["input_ids"]
            if len(newline) != 1 or ids[end + 1] != newline[0]:
                raise ValueError("Unexpected token boundary after the image")
            qstart = end + 2
        else:
            qstart = starts[-2]
        self.layout = Layout(
            prompt=len(ids),
            header=starts[-1],
            qstart=qstart,
            vfirst=int(v[0]),
            vlast=int(v[-1]),
            mode=mode,
            assistant_prefix=prefix,
        )
        return x

    def hook(self, mod, args, kw):
        s = self.state
        if s is None:
            raise RuntimeError("No active generation")
        p = kw["cache_position"]
        layer = mod.layer_idx
        # Cache layouts are captured for the backend's exact per-query swap.
        s.pos = p
        previous = kw.get("attention_mask")
        k = int(p[-1]) + 1
        rows = blocked_rows(p, layer, s.cell, s.layout.qstart, s.layout.header, s.layout.prompt)
        cols = torch.arange(k, device=p.device)
        blocked = rows[:, None] & ((cols >= s.layout.vfirst) & (cols <= s.layout.vlast))[None, :]
        if previous is None:
            updated = ((cols[None, :] <= p[:, None]) & ~blocked)[None, None]
        elif previous.dtype == torch.bool:
            updated = previous & ~blocked[None, None]
        else:
            updated = previous.masked_fill(blocked[None, None], torch.finfo(previous.dtype).min)
        kw["attention_mask"] = updated
        if bool(rows.any()):
            s.masked_layers.add(layer)
        return args, kw

    def attention(self, mod, q, k, v, attention_mask=None, **kwargs):
        mask = attention_mask
        if id(mod) not in self.attention_ids:
            return self.original_sdpa(mod, q, k, v, mask, **kwargs)
        s = self.state
        if s is None:
            raise RuntimeError("No active generation")
        layer = mod.layer_idx
        lo, hi = s.layout.vfirst, s.layout.vlast + 1
        if s.capture:
            s.captured[layer] = (
                k[:, :, lo:hi].detach().cpu().clone(),
                v[:, :, lo:hi].detach().cpu().clone(),
            )
        donor = s.donor
        if donor is None or layer in s.swapped:
            return self.original_sdpa(mod, q, k, v, mask, **kwargs)
        if s.pos is None or s.swap_step is None:
            raise RuntimeError("Cannot swap without a cache position and swap step")
        threshold = s.layout.header if s.swap_step == 0 else s.layout.prompt + s.swap_step - 1
        selected = s.pos >= threshold
        if not bool(selected.any()):
            return self.original_sdpa(mod, q, k, v, mask, **kwargs)
        dk, dv = donor[layer]
        if dk.shape != k[:, :, lo:hi].shape or dv.shape != v[:, :, lo:hi].shape:
            raise ValueError("Incompatible donor KV shape")
        # A prefill may contain both pre-intervention and post-intervention queries.
        # Preserve the former outputs; replace cache image positions for future decode.
        original = None
        if not bool(selected.all()):
            original = self.original_sdpa(mod, q, k, v, mask, **kwargs)[0]
        k[:, :, lo:hi] = dk.to(k.device)
        v[:, :, lo:hi] = dv.to(v.device)
        changed, weights = self.original_sdpa(mod, q, k, v, mask, **kwargs)
        s.swapped.add(layer)
        if original is not None:
            changed = torch.where(selected[None, :, None, None], changed, original)
        return changed, weights

    def generate(self, x, cell, prefix=(), limit=512, donor=None, swap_step=None, capture=False):
        if not getattr(self, "active", False):
            raise RuntimeError("Use with engine.interventions() before generating")
        if donor is not None and (swap_step is None or swap_step < 0):
            raise ValueError("Donor attention requires a nonnegative swap step")
        if len(prefix) > limit:
            raise ValueError("Prefix exceeds the generation budget")
        self.state = AttentionState(self.layout, cell, donor=donor, swap_step=swap_step, capture=capture)
        processors = []
        if len(prefix):

            def force(ids, scores):
                t = ids.shape[1] - self.layout.prompt
                if t < len(prefix):
                    scores = torch.full_like(scores, float("-inf"))
                    scores[:, prefix[t]] = 0
                return scores

            processors.append(force)
        out = self.model.generate(
            **x,
            do_sample=False,
            max_new_tokens=limit,
            use_cache=True,
            logits_processor=processors,
        )[0, x.input_ids.shape[1] :].tolist()
        if out[: len(prefix)] != list(prefix):
            raise RuntimeError("Generated tokens do not match the forced prefix")
        if self.state is None:
            raise RuntimeError("Missing attention audit")
        audit = {
            "masked_layers": sorted(self.state.masked_layers),
            "swapped_layers": sorted(self.state.swapped),
            "visual_tokens": self.layout.visual_tokens,
        }
        if donor is not None and len(self.state.swapped) != 64:
            raise RuntimeError("Swap did not reach all 64 language layers")
        return out, audit

    def record(self, item, x, cell, prefix=(), donor=None, swap_step=None):
        limit = 512 if cell["decode_mode"] == "cot" else 24
        ids, audit = self.generate(x, cell, prefix, limit, donor, swap_step)
        text = self.proc.tokenizer.decode(ids, skip_special_tokens=True)
        eos = self.model.generation_config.eos_token_id
        terminal_ids = (eos,) if isinstance(eos, int) else eos or ()
        return {
            **cell,
            "deterministic_algorithms": True,
            "model_id": MODEL,
            "image_sha256": item["image_sha256"],
            "generated_token_ids": ids,
            "generated_text": text,
            "cap_hit": len(ids) >= limit and ids[-1] not in terminal_ids,
            "max_new_tokens": limit,
            **protocol.score_continuation(text, item, cell["decode_mode"]),
            **audit,
        }

    def donor_cache(self, item, cell, budget, path):
        x = self.build(item, cell["decode_mode"], cell.get("information", "none"), budget, path)
        self.generate(x, {}, limit=1, capture=True)
        if self.state is None:
            raise RuntimeError("Missing donor forward state")
        captured = self.state.captured
        if len(captured) != 64:
            raise RuntimeError("Could not capture all 64 donor layers")
        return captured, copy.copy(self.layout), x.input_ids[0].tolist()
