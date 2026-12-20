"""Description comparisons (Figure 4)."""

from collections.abc import Iterator

from vlm_image_dependence.generation.studies import Batch, PlanItem, Study
from vlm_image_dependence.interventions.policies import AttentionKnockout as KO

DESCRIPTIONS = ("none", "accurate_description", "partial_description", "unrelated_description")
DESCRIPTION_CUTS = (None, 0, 1, 32, 64, 128)


def plan_descriptions(item: PlanItem, depth: int) -> Iterator[Batch]:
    allowed = item is None or not item["dataset"].startswith("gqa")
    for info in DESCRIPTIONS:
        if item is not None and info != "none" and not item.get(info):
            raise ValueError(f"Missing {info} in {item['item_id']}")
        cuts = DESCRIPTION_CUTS
        yield Batch(
            info,
            tuple(KO(allowed, k) for k in cuts),
            information=info,
            labels=tuple("full" if t is None else f"T{t}" for t in cuts),
        )


STUDIES = {
    "descriptions": Study(plan_descriptions, ("single", "followup", "gqa")),
}
