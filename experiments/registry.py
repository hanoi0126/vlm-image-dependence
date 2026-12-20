"""Collect the four study groups for input validation, execution and analysis."""

from collections.abc import Iterator

from experiments.attribute_expression import studies as attribute_expression
from experiments.description_type import studies as description_type
from experiments.question_access import studies as question_access
from experiments.response_format import studies as response_format
from vlm_image_dependence.datasets.manifests import input_name
from vlm_image_dependence.generation.studies import Batch, PlanItem, Study

STUDIES: dict[str, Study] = {
    **response_format.STUDIES,
    **description_type.STUDIES,
    **question_access.STUDIES,
    **attribute_expression.STUDIES,
}


def validate_manifest(study: str, rows: list[dict], *, allow_custom: bool = False) -> str:
    name = input_name(rows)
    allowed = STUDIES[study].inputs
    if name in allowed:
        return name
    if allow_custom:
        return "custom"
    raise ValueError(
        f"{study} expects one of {', '.join(allowed)}. Got {name}. "
        "Use the complete, ordered manifest from the preparation scripts."
    )


def plan(study: str, item: PlanItem, depth: int) -> Iterator[Batch]:
    if study not in STUDIES:
        raise ValueError(f"Unknown study: {study}")
    yield from STUDIES[study].batches(item, depth)


def conditions(study: str, depth: int) -> dict[str, tuple[str, ...]]:
    """Analysis labels in generation order, with matched baselines first."""
    if study == "replay":
        raise ValueError("Use analysis/tables/table_1.py for replay.")
    # These two studies need per-image cutoffs to materialize their policies.
    if study == "stages":
        return {"stages": ("full", *attribute_expression.STAGES)}
    if study == "swap":
        return {f"swap_{stage}": attribute_expression.SWAP_ARMS for stage in attribute_expression.STAGES}
    groups: dict[str, tuple[str, ...]] = {}
    for batch in plan(study, None, depth):
        groups[batch.name] = groups.get(batch.name, ()) + batch.labels
    return groups
