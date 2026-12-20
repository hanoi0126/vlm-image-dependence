"""Study conditions. Token indices count outputs, excluding the assistant header."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AttentionKnockout:
    """Block all question-to-image edges if question_access is False.

    None preserves answer access, 0 blocks from the assistant header, k>0
    preserves the first k generated tokens. A layer suffix is additive.
    """

    question_access: bool = True
    answer_cutoff: int | None = None
    layer_start: int | None = None
    row_group: str | None = None

    def __post_init__(self):
        if not isinstance(self.question_access, bool):
            raise TypeError("question_access must be a boolean")
        for value in (self.answer_cutoff, self.layer_start):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("cutoff and layer must be non-negative integers")
        if self.row_group is not None:
            if self.row_group not in {"question", "header", "decode"} or self.layer_start is None:
                raise ValueError("row_group requires a layer and question, header or decode")
            if self.answer_cutoff is not None or not self.question_access:
                raise ValueError("Row-only measurements cannot be combined with other masks")

    def measurement(self, depth, item_id, source=None):
        if self.layer_start is not None and self.layer_start >= depth:
            raise ValueError(f"Layer start must be below {depth}; use None for full access")
        d = {
            "item_id": item_id,
            "item_index": 0,
            "block_question_image_access": not self.question_access,
            "blocked_layer_start": self.layer_start,
            "answer_image_access_cutoff": self.answer_cutoff,
        }
        if self.row_group:
            d["row_group_layer_starts"] = {
                g: self.layer_start if g == self.row_group else None for g in ("question", "header", "decode")
            }
        if source is not None:
            d["forced_prefix_source"] = source
        return d


@dataclass(frozen=True)
class ImageKVSwap:
    """Replace only the image columns of the recipient cache after a fixed prefix."""

    donor: Path
    step: int

    def __post_init__(self):
        if type(self.step) is not int or self.step < 1:
            raise ValueError("A swap requires at least one output token before intervention")
