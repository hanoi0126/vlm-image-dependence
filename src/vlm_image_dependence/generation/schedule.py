"""Schedule."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

MIN_STAGE_A_TOKENS = 128


class ProtocolViolationError(ValueError):
    """Raised when a delayed-demand protocol invariant is violated."""


class GenerationStage(str, Enum):
    """Generated-token stages in the two-turn protocol."""

    STAGE_A = "stage_a"
    STAGE_B = "stage_b"


@dataclass(frozen=True)
class CumulativeStepSchedule:
    """Zero-based generated-token schedule spanning Stage A and Stage B.

    Prompt/query tokens never increment this counter.  With ``A`` Stage-A
    tokens, Stage A occupies cumulative steps ``0..A-1`` and the first Stage-B
    prediction is step ``A``.  A Stage-B-relative suffix starting at local step
    ``s`` therefore maps to global cutoff ``A+s``.
    """

    stage_a_generated_tokens: int
    stage_b_max_new_tokens: int

    def __post_init__(self) -> None:
        if self.stage_a_generated_tokens < 1:
            raise ProtocolViolationError("stage_a_generated_tokens must be positive")
        if self.stage_b_max_new_tokens < 1:
            raise ProtocolViolationError("stage_b_max_new_tokens must be positive")

    @property
    def stage_b_start_step(self) -> int:
        """Return the global step of Stage B's first generated prediction."""
        return self.stage_a_generated_tokens

    def cumulative_step(self, stage: GenerationStage | str, local_step: int) -> int:
        """Map a zero-based within-stage generated step to a global step."""
        try:
            normalized_stage = GenerationStage(stage)
        except ValueError as error:
            raise ProtocolViolationError(f"unsupported generation stage: {stage!r}") from error
        if int(local_step) < 0:
            raise ProtocolViolationError("local_step must be non-negative")
        if normalized_stage is GenerationStage.STAGE_A:
            if int(local_step) >= self.stage_a_generated_tokens:
                raise ProtocolViolationError("Stage-A local_step exceeds the frozen token budget")
            return int(local_step)
        if int(local_step) >= self.stage_b_max_new_tokens:
            raise ProtocolViolationError("Stage-B local_step exceeds max_new_tokens")
        return self.stage_b_start_step + int(local_step)

    def stage_b_suffix_cutoff(self, stage_b_local_start: int) -> int:
        """Translate a Stage-B-local suffix start to the global token cutoff."""
        if not 0 <= int(stage_b_local_start) <= self.stage_b_max_new_tokens:
            raise ProtocolViolationError("Stage-B suffix start must be in [0, stage_b_max_new_tokens]")
        return self.stage_b_start_step + int(stage_b_local_start)

    def gate_blocks(
        self,
        *,
        stage: GenerationStage | str,
        local_step: int,
        layer_index: int,
        token_cutoff: int,
        layer_cutoff: int,
    ) -> bool:
        """Return the VAB OR-gate decision for one generated prediction."""
        if int(layer_index) < 0 or int(token_cutoff) < 0 or int(layer_cutoff) < 0:
            raise ProtocolViolationError("layer indices and cutoffs must be non-negative")
        global_step = self.cumulative_step(stage, local_step)
        return global_step >= int(token_cutoff) or int(layer_index) >= int(layer_cutoff)

    def stage_b_tracker_seed(self) -> dict[str, int | bool]:
        """Specify the tracker state required before a cached Stage-B append.

        This is a specification object, not a hook mutation.  A dedicated
        cache-preserving runner must prove that its tracker reaches this state.
        """
        return {
            "prefill_seen": True,
            "cur_t": self.stage_b_start_step - 1,
            "next_t": self.stage_b_start_step,
        }

    def stage_b_first_prediction_tracker_state(self) -> dict[str, int | bool]:
        """Specify state while the appended query predicts Stage-B token zero.

        A dedicated tracker must perform this transition on the Stage-B query
        append.  The current single-turn tracker does not implement it.
        """
        return {
            "prefill_seen": True,
            "cur_t": self.stage_b_start_step,
            "next_t": self.stage_b_start_step + 1,
        }
