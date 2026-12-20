"""Types shared by the experiment planners and the generation runner."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from vlm_image_dependence.interventions.policies import AttentionKnockout, ImageKVSwap

# Analysis can request the labels of input-independent comparisons without an image.
PlanItem = dict[str, Any] | None


@dataclass(frozen=True)
class Batch:
    """One group of matched intervention policies for a single example."""

    name: str
    policies: tuple[AttentionKnockout | ImageKVSwap, ...]
    mode: str = "cot"
    information: str = "none"
    history: str | None = None
    sources: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    prefix: tuple[int, ...] = ()
    run_individually: bool = False
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Study:
    """A batch planner and the names of the input sets it accepts."""

    batches: Callable[[PlanItem, int], Iterator[Batch]]
    inputs: tuple[str, ...]
