"""Recompute supplementary results using only the supplied image-level outcomes."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from vlm_image_dependence.models.registry import MODELS

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "results/appendix/outcomes.json"


def observations(outcome):
    """Produce one statistic per image, preserving pairs and question clusters."""
    ref, test = outcome["reference"], outcome["intervention"]
    if not ref or len(ref) != len(test) or set(ref + test) - {"0", "1"}:
        raise ValueError("Expected two equally long, nonempty binary strings")
    x, y = (np.array(list(bits), dtype=float) for bits in (ref, test))
    metric = outcome["metric"]
    if metric == "loss":
        return x - y
    if metric in ("accuracy", "donor-rate", "prefix-share"):
        return y
    if metric == "donor-shift":
        return y - x
    if metric == "edited-shift":
        # Two queries per image. Bootstrap the average within each image.
        return (y - x).reshape(-1, 2).mean(axis=1)
    raise ValueError(f"Unrecognized metric: {metric}")


def estimate(values, draws=20_000, seed=20260915):
    """Point estimate and two-sided percentile interval in percentage units."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or draws <= 0:
        raise ValueError("Need a nonempty, finite vector and positive bootstrap count")
    rng = np.random.default_rng(seed)
    sampling = np.empty(draws)
    for start in range(0, draws, 1000):
        chunk = sampling[start : start + 1000]
        idx = rng.integers(len(a), size=(len(chunk), len(a)))
        chunk[:] = a[idx].mean(axis=1)
    lower, upper = np.percentile(sampling, [2.5, 97.5])
    return tuple(round(float(v * 100), 4) for v in (a.mean(), lower, upper))


def contrasts(fig):
    """Contrasts within a figure use the same images in the same order."""
    if fig in {"B.3", "B.6"}:
        for t in [0, 8, 16, 24, 32, 64]:
            yield (
                f"label/blocked-allowed/t{t}",
                f"label/blocked/t{t}",
                f"label/allowed/t{t}",
            )
    elif fig == "C.7":
        for task in ("material", "same_color"):
            for arm in ("allowed", "blocked"):
                prefix = f"{task}/{arm}/"
                yield (
                    prefix + "partial-complete",
                    prefix + "partial_description",
                    prefix + "accurate_description",
                )
    elif fig == "C.8":
        for length in ("15", "46"):
            yield length + "/withheld-stated", length + "/withheld", length + "/stated"
    elif fig == "C.9":
        yield "donor/target-outside", "donor/target", "donor/outside"


def rows(fig, cells, draws=20_000):
    effects = {name: observations(c) for name, c in cells.items()}
    seed = 20260923 if fig in {"B.1", "B.2", "B.3", "C.2", "C.4", "C.6"} else 20260915
    for name, values in effects.items():
        cell = cells[name]
        m = cell["metric"]
        unit = "%" if m in {"accuracy", "donor-rate", "prefix-share"} else "pp"
        rates = [round(100 * cell[k].count("1") / len(cell[k]), 4) for k in ("reference", "intervention")]
        yield [fig, name, m, len(values), *rates, *estimate(values, draws, seed), unit]
    for name, a, b in contrasts(fig):
        if fig == "C.9" and not any(k.startswith("donor/") for k in cells):
            continue
        if effects[a].shape != effects[b].shape:
            raise ValueError(f"Image count mismatch for {name}")
        diff = effects[a] - effects[b]
        yield [
            fig,
            name,
            "difference",
            len(diff),
            "",
            "",
            *estimate(diff, draws, seed),
            "pp",
        ]


def replay_cells(path):
    """Use the Table 1 input directly to keep Fig. C.3 in sync."""
    with path.open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    if len(records) != 100 or len({r["sample"] for r in records}) != 100:
        raise ValueError("Expected 100 distinct replay samples")
    result = {}
    for source in ("allowed", "blocked"):
        for access in ("allowed", "blocked"):
            key = f"source_{source}__replay_{access}__"
            result[f"source_{source}/replay_{access}"] = {
                "metric": "loss",
                "reference": "".join(r[key + "full"] for r in records),
                "intervention": "".join(r[key + "t64"] for r in records),
            }
    return result


def patch_cells(records):
    """Validate C.9a output before pairing the same images across interventions."""
    scores = {}
    targets = {}
    image_hashes = {}
    counts = set()
    arms = ["allowed", "blocked"]
    names = [
        "unpatched",
        "self",
        "question_all",
        "question_first_half",
        "question_last_half",
        "control_suffix",
    ]
    for rec in records:
        item, arm, condition = rec["item"], rec["arm"], rec["condition"]
        key = (item, arm, condition)
        if key in scores or arm not in arms or condition not in names:
            raise ValueError(f"Duplicate or unknown intervention: {key}")
        if rec.get("revision") != MODELS["32b"].revision:
            raise ValueError(f"Missing or unexpected model revision: {key}")
        planned = rec.get("planned_images")
        if "planned_images" in rec and (type(planned) is not int or not 1 <= planned <= 100):
            raise ValueError("Invalid planned image count")
        counts.add(planned)
        digest = rec.get("image_sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid image SHA-256: {key}")
        if image_hashes.setdefault(item, digest) != digest:
            raise ValueError(f"Different images for {item}")
        if targets.setdefault(item, rec["target"]) != rec["target"]:
            raise ValueError(f"Different targets for {item}")
        logits = rec["logits"]
        if set(logits) != set("0123456") or rec["pred"] != max(logits, key=logits.get):
            raise ValueError(f"Invalid digit scores: {key}")
        scores[key] = logits
    if not targets or len(scores) != len(arms) * len(names) * len(targets):
        raise ValueError("Expected two access conditions and six interventions per image")
    # Legacy files omit the planned count. Never pool them with new output.
    if counts != {None} and counts != {len(targets)}:
        raise ValueError("Image count differs from the planned question-state experiment")
    if len(set(image_hashes.values())) != len(image_hashes):
        raise ValueError("One image appears under multiple item IDs")
    out = {}
    for arm in arms:

        def correct(condition, access=arm):
            logits = [scores[i, access, condition] for i in sorted(targets)]
            return "".join(
                str(int(max(s, key=s.get) == targets[i]))
                for s, i in zip(logits, sorted(targets), strict=True)
            )

        if any(scores[i, arm, "unpatched"] != scores[i, arm, "self"] for i in targets):
            raise ValueError("Self-patch logits changed")
        for name in names:
            out[f"{arm}/{name}"] = dict(
                metric="accuracy",
                reference=correct("unpatched"),
                intervention=correct(name),
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, default=DEFAULT_DATA)
    group.add_argument("--patch-results", type=Path, help="Read question_patching.py JSONL (Fig. C.9a)")
    parser.add_argument("--figure", help="Select a single figure, e.g. C.9")
    args = parser.parse_args()
    if args.patch_results:
        with args.patch_results.open(encoding="utf-8") as f:
            source = {"C.9": patch_cells(json.loads(line) for line in f if line.strip())}
    else:
        source = json.loads(args.input.read_text(encoding="utf-8"))
        if args.input == DEFAULT_DATA and args.figure in (None, "C.3"):
            source["C.3"] = replay_cells(DEFAULT_DATA.parents[1] / "table_1/correctness.csv")
    if args.figure is not None and args.figure not in source:
        parser.error("Available figures: " + ", ".join(source))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "figure",
            "condition",
            "metric",
            "images",
            "reference_pct",
            "intervention_pct",
            "estimate",
            "lower95",
            "upper95",
            "unit",
        ]
    )
    for fig in sorted(source, key=lambda key: (key[0], int(key[2:]))):
        if args.figure is None or fig == args.figure:
            writer.writerows(rows(fig, source[fig]))


if __name__ == "__main__":
    main()
