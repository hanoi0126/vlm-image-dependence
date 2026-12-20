"""Stage knockout and image KV swaps (Figure 6)."""

from collections.abc import Iterator
from pathlib import Path

from vlm_image_dependence.generation.studies import Batch, PlanItem, Study
from vlm_image_dependence.interventions.policies import AttentionKnockout as KO
from vlm_image_dependence.interventions.policies import ImageKVSwap

STAGES = ("before", "after")
SWAP_ARMS = ("none", "self", "target_a", "target_b", "irrelevant")


def plan_stages(item: PlanItem, depth: int) -> Iterator[Batch]:
    if item is None:
        raise ValueError("Stage knockout requires per-image cutoffs")
    before, after = (item["stages"][k] for k in STAGES)
    if before is not None and after is not None:
        yield Batch("stages", (KO(), KO(True, before), KO(True, after)), labels=("full", *STAGES))


def plan_swap(item: PlanItem, depth: int) -> Iterator[Batch]:
    if item is None:
        raise ValueError("Swap requires per-image prefixes and donors")
    if item["before_category"] != "none" or set(item.get("stage_prefixes", {})) != set(STAGES):
        return
    for stage in STAGES:
        prefix = tuple(item["stage_prefixes"][stage])
        if len(prefix) != item["stages"][stage]:
            raise ValueError("Inconsistent swap cutoffs")
        for label in SWAP_ARMS:
            donor = item if label in ("none", "self") else item["donors"][label]
            policy = KO() if label == "none" else ImageKVSwap(Path(donor["image_path"]), len(prefix))
            yield Batch(
                "swap_" + stage,
                (policy,),
                labels=(label,),
                prefix=prefix,
                run_individually=True,
                metadata={"donor_answer": str(donor["answer"])},
            )


STUDIES = {
    "stages": Study(plan_stages, ("replay",)),
    "swap": Study(plan_swap, ("replay",)),
}
