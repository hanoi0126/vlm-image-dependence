"""Question-time image access (Figure 5 and Table 1)."""

from collections.abc import Iterator
from itertools import product

from vlm_image_dependence.generation.studies import Batch, PlanItem, Study
from vlm_image_dependence.interventions.policies import AttentionKnockout as KO

HISTORY_CUTS = (None, 0, 8, 16, 24, 32, 64)


def plan_replay(item: PlanItem, depth: int) -> Iterator[Batch]:
    """Verify both prefix sources before assigning them to the two replay batches."""
    if item is None:
        raise ValueError("Replay requires an item with frozen prefixes")
    for src in ("question_allowed", "question_blocked"):
        tokens = item["prefixes"][src]
        if len(tokens) != 64 or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("Expected 64 integer output tokens per source")
    a, b = "question_allowed", "question_blocked"
    for sources in ((a, a, b, b), (b, b, a, a)):
        yield Batch("replay", (KO(), KO(True, 64), KO(False), KO(False, 64)), sources=sources)


def plan_history(item: PlanItem, depth: int) -> Iterator[Batch]:
    for history, access in product(("label", "shape", "attr"), (True, False)):
        if item is not None and not item["histories"][history].get("turn1_answer"):
            raise ValueError("Missing history")
        cuts = HISTORY_CUTS
        yield Batch(
            f"{history}_{'allowed' if access else 'blocked'}",
            tuple(KO(access, k) for k in cuts),
            history=history,
            labels=tuple("full" if t is None else f"T{t}" for t in cuts),
        )


STUDIES = {
    "replay": Study(plan_replay, ("replay",)),
    "history": Study(plan_history, ("replay",)),
}
