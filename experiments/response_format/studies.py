"""Response format and layer sweeps (Figure 3 and Figure C.1)."""

from collections.abc import Iterator
from itertools import product

from vlm_image_dependence.generation.studies import Batch, PlanItem, Study
from vlm_image_dependence.interventions.policies import AttentionKnockout as KO

FORMAT_MODES = ("direct", "cot", "cot_prompt_direct_answer")


def plan_format(item: PlanItem, depth: int) -> Iterator[Batch]:
    for mode in FORMAT_MODES:
        yield Batch(mode, (KO(), KO(answer_cutoff=0)), mode, labels=("full", "T0"))


def plan_direct(item: PlanItem, depth: int) -> Iterator[Batch]:
    yield Batch("direct", (KO(),), "direct", labels=("full",), run_individually=True)
    for group, layer in product(("question", "header", "decode"), range(0, depth, 4)):
        yield Batch(
            "direct",
            (KO(layer_start=layer, row_group=group),),
            "direct",
            labels=(f"{group}_L{layer}",),
            run_individually=True,
        )


def plan_cot(item: PlanItem, depth: int) -> Iterator[Batch]:
    policies = [KO()] + [
        KO(True, k, None if layer == depth else layer)
        for layer in range(4, depth + 1, 4)
        for k in (1, 32, 64, 128)
    ]
    labels = ["full"] + [f"L{p.layer_start or depth}_T{p.answer_cutoff}" for p in policies[1:]]
    yield Batch("cot", tuple(policies), labels=tuple(labels))


STUDIES = {
    "format": Study(plan_format, ("fresh", "tallyqa")),
    "direct": Study(plan_direct, ("direct", "tallyqa")),
    "cot": Study(plan_cot, ("single", "tallyqa")),
}
