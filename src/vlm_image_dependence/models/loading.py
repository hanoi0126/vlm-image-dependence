"""Loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from vlm_image_dependence.models.registry import Checkpoint
from vlm_image_dependence.utils.hashing import sha256_bytes


@dataclass
class LoadedModel:
    model: Any
    processor: Any
    provenance: dict[str, Any]


def require_pci_bus_ordering() -> None:
    """Keep physical device selection consistent with PCI ordering."""
    order = os.environ.get("CUDA_DEVICE_ORDER")
    if order != "PCI_BUS_ID":
        raise RuntimeError(
            "set CUDA_DEVICE_ORDER=PCI_BUS_ID before selecting a GPU; "
            f"got {order!r}, under which CUDA_VISIBLE_DEVICES is not a physical index"
        )


def describe_device(device_index: int) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device_index)
    return {
        "name": torch.cuda.get_device_name(device_index),
        "pci_bus_id": getattr(properties, "pci_bus_id", None),
        "uuid": str(getattr(properties, "uuid", "")) or None,
        "total_memory_gib": round(properties.total_memory / 2**30, 2),
        "capability": f"{properties.major}.{properties.minor}",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
    }


def load_qwen(checkpoint: Checkpoint) -> LoadedModel:
    """Load the pinned eager-attention model on the first visible GPU."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
    )

    require_pci_bus_ordering()
    model_id, revision = checkpoint.model_id, checkpoint.revision
    snapshot = Path(snapshot_download(repo_id=model_id, revision=revision, local_files_only=True)).resolve()

    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, use_fast=False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        device_map={"": 0},
    ).eval()

    provenance = {
        "model_id": model_id,
        "model_revision": revision or snapshot.name,
        "dtype": str(torch.bfloat16),
        "attn_implementation": "eager",
        "num_layers": int(model.config.text_config.num_hidden_layers),
        "device": describe_device(0),
        "metadata_sha256": {
            name: sha256_bytes((snapshot / name).read_bytes())
            for name in (
                "config.json",
                "generation_config.json",
                "preprocessor_config.json",
                "tokenizer_config.json",
            )
            if (snapshot / name).exists()
        },
    }
    from vlm_image_dependence.interventions.attention_softmax import enable_bounded_attention_softmax

    provenance.update(enable_bounded_attention_softmax(model))
    return LoadedModel(model=model, processor=processor, provenance=provenance)
