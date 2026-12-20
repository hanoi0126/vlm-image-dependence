"""Checkpoints for the main runner. This module has no inference dependencies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Checkpoint:
    model_id: str
    revision: str
    depth: int
    family: str = "qwen2_5_vl"


MODELS = {
    "32b": Checkpoint("Qwen/Qwen2.5-VL-32B-Instruct", "7cfb30d71a1f4f49a57592323337a4a4727301da", 64),
    "7b": Checkpoint("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5", 28),
    "3b": Checkpoint("Qwen/Qwen2.5-VL-3B-Instruct", "66285546d2b821cf421d4f5eb2576359d3770cd3", 36),
    "internvl3-14b": Checkpoint(
        "OpenGVLab/InternVL3-14B-Instruct", "6ffe6f06d88b6e7e3bd6eccdf73028fae7855d38", 48, "internvl3"
    ),
}
