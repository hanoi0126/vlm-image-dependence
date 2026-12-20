"""Report paired changes for one completed study. Write the CSV to standard output."""

import argparse
import csv
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

from experiments.registry import conditions
from vlm_image_dependence.evaluation.paired import paired_bootstrap
from vlm_image_dependence.evaluation.runs import read_run


class Outcome(NamedTuple):
    correct: bool
    answer: str | None
    donor: str | None


class Contrast(NamedTuple):
    comparison: str
    arm: str
    images: int
    metric: str
    baseline_pct: float
    intervention_pct: float
    estimate_pp: float
    low95_pp: float
    high95_pp: float


def compare(directory: Path) -> Iterator[Contrast]:
    settings, rows = read_run(directory)
    study = settings["study"]
    groups = conditions(study, settings["depth"])
    cells: dict[tuple[str, str], dict[str, Outcome]] = {
        (name, arm): {} for name, arms in groups.items() for arm in arms
    }
    images: dict[str, str] = {}
    for row in rows:
        item, image = row["item_id"], row["image_sha256"]
        key = (row["comparison"], row["arm"])
        if key not in cells:
            raise ValueError("Mismatched comparison or arm")
        if not item or not image or images.setdefault(item, image) != image:
            raise ValueError(f"Inconsistent image identity for {item!r}")
        if item in cells[key]:
            raise ValueError(f"Duplicate item {item!r} in {key}")
        if type(row["strict_correct"]) is not bool:
            raise ValueError("Expected boolean strict_correct")
        if study == "swap" and ("parsed_answer" not in row or row.get("donor_answer") is None):
            raise ValueError("Missing swap answer")
        cells[key][item] = Outcome(row["strict_correct"], row.get("parsed_answer"), row.get("donor_answer"))

    if not images or len(set(images.values())) != len(images):
        raise ValueError("Expected unique image hashes")
    if any(set(cell) != images.keys() for cell in cells.values()):
        raise ValueError("Incomplete pairs across study conditions")
    n = len(images)
    if n != settings["images"] or n * len(cells) != settings["measurements"]:
        raise ValueError("Row or image count differs from the completed study")

    # The synthetic CoT panel was resampled in manifest order. Other
    # main sweeps sorted the item IDs before drawing bootstrap samples.
    synthetic_cot = study == "cot" and settings.get("datasets") == ["color_count"]
    ids = list(images) if synthetic_cot else sorted(images)
    seed = 20260915 if synthetic_cot or study == "stages" else 20260923
    for name, (baseline, *arms) in groups.items():
        ref = cells[name, baseline]
        for arm in arms:
            alt = cells[name, arm]
            yield contrast(
                name,
                arm,
                "accuracy_loss_pp",
                [ref[i].correct for i in ids],
                [alt[i].correct for i in ids],
                seed=seed,
            )
            if study == "swap" and arm in ("target_a", "target_b"):
                # Count donor matches in both arms against the same counterfactual count.
                yield contrast(
                    name,
                    arm,
                    "donor_shift_pp",
                    [ref[i].answer == alt[i].donor for i in ids],
                    [alt[i].answer == alt[i].donor for i in ids],
                    seed=seed,
                )


def contrast(name: str, arm: str, metric: str, ref: list[bool], alt: list[bool], *, seed: int) -> Contrast:
    sign = 1 if metric == "accuracy_loss_pp" else -1
    effects = [sign * (b - a) for b, a in zip(ref, alt, strict=True)]
    mean, low, high = paired_bootstrap(effects, seed=seed)
    n = len(ref)
    return Contrast(
        name,
        arm,
        n,
        metric,
        100 * sum(ref) / n,
        100 * sum(alt) / n,
        round(100 * mean, 10),
        round(100 * low, 2),
        round(100 * high, 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="One run containing settings.json, results.jsonl and complete.json"
    )
    args = parser.parse_args()
    rows = list(compare(args.directory))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(Contrast._fields)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
