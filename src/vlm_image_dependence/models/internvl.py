"""Internvl."""

from __future__ import annotations

import hashlib
import importlib
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import nn

from vlm_image_dependence.models.loading import (
    LoadedModel,
    describe_device,
    require_pci_bus_ordering,
)
from vlm_image_dependence.models.registry import Checkpoint
from vlm_image_dependence.models.tiling import _load_image_as_tensor


class InternVLCachedModel(nn.Module):
    """Expose the native embedding/LM forwards to the shared cached session."""

    rotary_position_scheme = "text_1d"

    def __init__(self, native: Any, *, image_token_id: int, eos_token_id: int) -> None:
        super().__init__()
        self.native = native
        self.image_context_token_id = image_token_id
        self.generation_config = deepcopy(native.language_model.generation_config)
        self.generation_config.eos_token_id = eos_token_id
        self.generation_config.do_sample = False
        self.generation_config.pad_token_id = eos_token_id
        self.native.img_context_token_id = image_token_id
        self.eval()

    @property
    def language_model(self) -> Any:
        return self.native.language_model

    @property
    def visual(self) -> nn.Module:
        return self.native.vision_model

    def image_embeddings(self, input_ids: torch.Tensor, pixel_values: torch.Tensor) -> torch.Tensor:
        embeddings = self.language_model.get_input_embeddings()(input_ids)
        features = self.native.extract_feature(pixel_values)
        selected = input_ids == self.image_context_token_id
        if int(selected.sum()) != features.shape[0] * features.shape[1]:
            raise ValueError("InternVL image-token count does not match encoded features")
        embeddings = embeddings.clone()
        embeddings[selected] = features.reshape(-1, features.shape[-1]).to(embeddings.device)
        return embeddings

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if image_grid_thw is not None and image_grid_thw.numel():
            raise ValueError("InternVL does not consume Qwen multimodal position grids")
        if pixel_values is None:
            return self.language_model(input_ids=input_ids, **kwargs)
        return self.language_model(inputs_embeds=self.image_embeddings(input_ids, pixel_values), **kwargs)

    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if image_grid_thw is not None and image_grid_thw.numel():
            raise ValueError("InternVL does not consume Qwen multimodal position grids")
        embeddings = None if pixel_values is None else self.image_embeddings(input_ids, pixel_values)
        return self.language_model.generate(
            input_ids=input_ids, inputs_embeds=embeddings, generation_config=self.generation_config, **kwargs
        )


class InternVLProcessor:
    """Use the checkpoint's native conversation template and tile preprocessing."""

    def __init__(self, native: Any, tokenizer: Any, *, max_visual_tokens: int) -> None:
        self.native = native
        self.tokenizer = tokenizer
        self.max_visual_tokens = int(max_visual_tokens)
        self.tokens_per_tile = int(native.num_image_token)
        self.tile_budget = self.max_visual_tokens // self.tokens_per_tile
        if self.tile_budget < 1:
            raise ValueError("Visual token budget cannot hold one native InternVL tile")
        # Native preprocessing adds a thumbnail when it makes multiple tiles.
        self.max_tiles = 1 if self.tile_budget == 1 else self.tile_budget - 1
        remote = importlib.import_module(native.__class__.__module__)
        self.get_template = remote.get_conv_template

    def render(
        self, turns: list[tuple[str, str | None]], *, tile_count: int, assistant_prefix: str = ""
    ) -> str:
        conversation = self.get_template(self.native.template)
        conversation.system_message = self.native.system_message
        if (
            conversation.roles != ("<|im_start|>user\n", "<|im_start|>assistant\n")
            or conversation.sep != "<|im_end|>\n"
        ):
            raise ValueError("The pinned cached adapter requires the checkpoint's audited ChatML template")
        for role, text in turns:
            conversation.append_message(conversation.roles[0 if role == "user" else 1], text)
        text = conversation.get_prompt() + assistant_prefix
        if text.count("<image>") != 1:
            raise ValueError("The cached image-access protocol requires exactly one image")
        image = "<img>" + "<IMG_CONTEXT>" * (tile_count * self.tokens_per_tile) + "</img>"
        return text.replace("<image>", image, 1)

    def pixels(self, image: Image.Image) -> torch.Tensor:
        pixels = _load_image_as_tensor(
            image, input_size=int(self.native.config.force_image_size or 448), max_num=self.max_tiles
        )
        if pixels.shape[0] * self.tokens_per_tile > self.max_visual_tokens:
            raise ValueError("Native InternVL tiles exceed the fixed visual-token budget")
        return pixels.to(
            device=next(self.native.parameters()).device, dtype=next(self.native.parameters()).dtype
        )

    def batch(self, text: str, pixels: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=True)
        return {
            "input_ids": encoded["input_ids"].to(pixels.device),
            "attention_mask": encoded["attention_mask"].to(pixels.device),
            "pixel_values": pixels,
            "image_grid_thw": torch.empty((0, 3), device=pixels.device, dtype=torch.long),
        }


def load_internvl_cached(checkpoint: Checkpoint, *, dtype: str, max_visual_tokens: int) -> LoadedModel:
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    require_pci_bus_ordering()
    if checkpoint.family != "internvl3" or dtype != "bfloat16":
        raise ValueError("Cached InternVL sweeps require a registered checkpoint in bfloat16")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("This InternVL adapter requires exactly one visible CUDA device")
    model_id, revision = checkpoint.model_id, checkpoint.revision
    snapshot = Path(snapshot_download(model_id, revision=revision, local_files_only=True))
    native = AutoModel.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=False,
        device_map={"": 0},
    ).eval()
    if native.config._commit_hash != revision or native.language_model.config.model_type != "qwen2":
        raise ValueError("Checkpoint revision or language-model family differs from the audited adapter")
    if (
        native.language_model.config._attn_implementation != "eager"
        or native.language_model.config.use_sliding_window
    ):
        raise ValueError("Cached InternVL requires native eager, full-context language-model attention")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, local_files_only=True, trust_remote_code=True, use_fast=False
    )
    processor = InternVLProcessor(native, tokenizer, max_visual_tokens=max_visual_tokens)
    conv = processor.get_template(native.template)
    eos = tokenizer.convert_tokens_to_ids(conv.sep.strip())
    image_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
    if not isinstance(eos, int) or not isinstance(image_id, int) or image_id == tokenizer.unk_token_id:
        raise ValueError("Checkpoint tokenizer does not identify image and turn-end tokens")
    wrapper = InternVLCachedModel(native, image_token_id=image_id, eos_token_id=eos)
    remote_file = importlib.import_module(native.__class__.__module__).__file__
    if remote_file is None:
        raise ValueError("The loaded InternVL implementation has no source file to record")
    remote_source = Path(remote_file).parent
    provenance = {
        "model_id": model_id,
        "model_revision": revision,
        "local_snapshot": str(snapshot),
        "local_only": True,
        "dtype": "torch.bfloat16",
        "attn_implementation": "eager",
        "batch_size": 1,
        "num_layers": len(native.language_model.model.layers),
        "model_family": "internvl3",
        "device": describe_device(0),
        "position_encoding": "text_1d; multimodal rope_deltas and image_grid_thw are empty/not applicable",
        "native_template": native.template,
        "loaded_remote_code_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in remote_source.glob("*.py")
        },
        "tokens_per_tile": processor.tokens_per_tile,
        "max_tiles_excluding_thumbnail": processor.max_tiles,
        "max_visual_tokens": max_visual_tokens,
        "metadata_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in snapshot.iterdir()
            if p.suffix in (".json", ".py") and "safetensors" not in p.name
        },
    }
    from vlm_image_dependence.interventions.attention_softmax import (
        enable_bounded_attention_softmax,
    )

    provenance.update(enable_bounded_attention_softmax(native.language_model))
    return LoadedModel(model=wrapper, processor=processor, provenance=provenance)
