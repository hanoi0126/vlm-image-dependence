"""Export the plotted estimates from the study's frozen analysis inputs.

The public CSV files already contain these estimates. This converter documents
the selection and recomputation for anyone working from the source records.
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def unique(rows, *columns):
    index = {}
    for row in rows:
        key = tuple(row[k] for k in columns)
        if key in index:
            raise ValueError(f"Duplicate observation for {columns}: {key}")
        index[key] = row
    return index


def paired_loss(reference, treatment, ids):
    """Recompute missing intervals, preserving the archived image order."""
    delta = np.array([reference[i] - treatment[i] for i in ids], dtype=float)
    indices = np.random.default_rng(20260915).integers(0, len(ids), (20_000, len(ids)))
    lo, hi = np.percentile(delta[indices].mean(axis=1) * 100, [2.5, 97.5])
    return tuple(round(float(x), 6) for x in (delta.mean() * 100, lo, hi))


def loss(row, n):
    if int(row["n"]) != n:
        raise ValueError(f"Expected a {n}-image comparison")
    return tuple(float(row[k]) for k in ("loss_pp", "loss_ci_low", "loss_ci_high"))


def format_sweep(files):
    cells = defaultdict(dict)
    for row in read_rows(files["sample_metrics"]):
        if (row["group"], row["decode_mode"], row["question_image_access"]) != (
            "qwen32b_single_none",
            "cot",
            "allowed",
        ):
            continue
        cell = cells[int(row["answer_layer_cutoff"]), row["answer_token_cutoff"]]
        if row["item_id"] in cell:
            raise ValueError("Duplicate image in synthetic CoT group")
        cell[row["item_id"]] = row
    full = {i: int(r["correct"]) for i, r in cells[64, ""].items()}

    for task in ("synthetic", "tallyqa"):
        direct = unique(read_rows(files[f"{task}_direct"]), "arm", "L")
        for arm, name, active in (
            ("q", "question", "question_edges_items"),
            ("h", "header", "header_edges_items"),
            ("dec", "decode", "decode_edges_items"),
        ):
            for layer in range(0, 64, 4):
                r = direct[arm, str(layer)]
                yield task, "direct", name, layer, "", 100, int(r[active]), *loss(r, 100)

    grid = unique(read_rows(files["tallyqa_grid"]), "axis", "value")
    axis = unique(read_rows(files["tallyqa_axis"]), "axis", "value")
    for tau in ("1", "32", "64", "128"):
        for layer in range(4, 65, 4):
            cut = cells[layer, tau]
            if len(full) != 50 or full.keys() != cut.keys():
                raise ValueError("Synthetic CoT requires the same 50 images in each cell")
            flags = sum(int(r["answer_knockout_activated"]) for r in cut.values())
            correct = {i: int(r["correct"]) for i, r in cut.items()}
            yield "synthetic", "cot", "answer", layer, tau, 50, flags, *paired_loss(full, correct, full)
            # At layer 64 only the token criterion can activate.
            r = grid["grid", f"L{layer}_tau{tau}"] if layer < 64 else axis["token", tau]
            yield "tallyqa", "cot", "answer", layer, tau, 100, int(r["applied"]), *loss(r, 100)


def descriptions(files):
    labels = {
        "none": "none",
        "accurate_description": "complete",
        "partial_description": "partial",
        "unrelated_description": "unrelated",
    }
    for task, access in (("single_turn", "allowed"), ("follow_up", "allowed"), ("gqa", "blocked")):
        selected = (r for r in read_rows(files[task]) if r["question_access"] == access)
        rows = unique(selected, "information", "tau")
        for key, label in labels.items():
            for tau in (0, 1, 32, 64, 128):
                r = rows[key, str(tau)]
                yield task, access, label, tau, 50, int(r["applied"]), *loss(r, 50)


def histories(files):
    rows = unique(read_rows(files["histories"]), "history", "question_access", "tau")
    for key, label in (
        ("b100_label", "label_only"),
        ("b100_attr", "attribute_stating"),
        ("b100_shape", "shape_only"),
    ):
        for access in ("allowed", "blocked"):
            for tau in (0, 8, 16, 24, 32, 64):
                r = rows[key, access, str(tau)]
                yield label, access, tau, 100, int(r["applied"]), *loss(r, 100)


def expression(files):
    cuts = unique(
        (r for r in json.loads(files["cutoffs"].read_text())["rows"] if not r["question_blocked"]), "item_id"
    )
    scores = {"full": {}, "before": {}, "after": {}}
    with files["outcomes"].open() as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            item = r["item_id"]
            if r["block_question_image_access"]:
                raise ValueError("Figure 6 requires question-time access")
            stage = "full"
            if r["block_answer_image_access"]:
                matches = [
                    s for s in ("before", "after") if cuts[item,][s] == r["answer_image_access_cutoff"]
                ]
                (stage,) = matches
            if item in scores[stage]:
                raise ValueError(f"Duplicate image at stage {stage}")
            scores[stage][item] = int(r["strict_correct"])

    paired = sorted(scores["before"].keys() & scores["after"].keys())
    if (len(scores["full"]), len(scores["before"]), len(scores["after"]), len(paired)) != (100, 96, 85, 85):
        raise ValueError("Unexpected knockout stage coverage")
    swap = json.loads(files["swaps"].read_text())["E1_common_set_allowed"]
    for stage in ("before", "after"):
        yield "knockout", stage, 85, *paired_loss(scores["full"], scores[stage], paired)
        for donor, name in (("a", "lower_count"), ("b", "higher_count")):
            row = swap[f"{stage}|common:paired_change_{donor}"]
            if row["n"] != 79 or swap["n_common"] != 79:
                raise ValueError("Unexpected swap common set")
            yield name, stage, 79, row["pp"], *row["ci95"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("format-dir", "sweeps-dir", "sample-metrics", "cutoffs", "outcomes", "swaps", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    files = {
        "synthetic_direct": args.format_dir / "direct_cells.csv",
        "sample_metrics": args.sample_metrics,
        "tallyqa_direct": args.format_dir / "tallyqa_direct/direct_cells.csv",
        "tallyqa_grid": args.format_dir / "tallyqa_grid/tallyqa_cells.csv",
        "tallyqa_axis": args.format_dir / "tallyqa_cells.csv",
        "single_turn": args.sweeps_dir / "fig5a_cells.csv",
        "follow_up": args.sweeps_dir / "fig5b_cells.csv",
        "gqa": args.sweeps_dir / "fig6_cells.csv",
        "histories": args.sweeps_dir / "fig7_cells.csv",
        "cutoffs": args.cutoffs,
        "outcomes": args.outcomes,
        "swaps": args.swaps,
    }
    specs = {
        3: ("task,format,row_group,layer,tau,n,applied", format_sweep),
        4: ("task,access,description,tau,n,applied", descriptions),
        5: ("history,access,tau,n,applied", histories),
        6: ("intervention,stage,n", expression),
    }
    tables = {k: list(fn(files)) for k, (_, fn) in specs.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for number, rows in tables.items():
        path = args.output / f"figure_{number}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(specs[number][0].split(",") + ["estimate_pp", "low95_pp", "high95_pp"])
            writer.writerows(rows)
        outputs[path.name] = digest(path)
    provenance = {
        "model": "Qwen2.5-VL-32B-Instruct",
        "input_sha256": {name: digest(path) for name, path in files.items()},
        "output_sha256": outputs,
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
