"""Render the fixed-prefix replay table from public outcomes or fresh JSONL."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from vlm_image_dependence.evaluation.replay import (
    ACCESS,
    read_correctness,
    read_replay,
    read_replay_run,
    summarize,
    write_correctness,
)

DATA = Path(__file__).resolve().parents[2] / "results" / "table_1"


def read_reference() -> np.ndarray:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    path = DATA / "correctness.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("Bundled CSV does not match the recorded SHA-256 digest")
    outcomes = read_correctness(path)
    if len(outcomes) != manifest["images"]:
        raise ValueError("Unexpected sample count for the bundled results")
    return outcomes


def render(outcomes: np.ndarray) -> str:
    estimates = summarize(outcomes)
    lines = [
        f"Fixed-prefix replay (n = {len(outcomes)} images, paired 95% bootstrap intervals)",
        "",
        "| Prefix source | Replay access | Accuracy (%) full → T64 | Loss (pp) |",
        "|---|---|---:|---:|",
    ]
    accuracy = 100 * outcomes.mean(axis=0)
    for i, source in enumerate(ACCESS):
        for j, replay in enumerate((*ACCESS, "difference")):
            value, low, high = estimates[source, replay]
            if replay == "difference":
                label, scores = "Blocked − Allowed", "—"
            else:
                full, cut = accuracy[i, j]
                label, scores = replay.title(), f"{full:.4g} → {cut:.4g}"
            lines.append(f"| {source.title()} | {label} | {scores} | {value:.4g} [{low:.4g}, {high:.4g}] |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", type=Path, help="One completed replay output directory")
    source.add_argument("--raw", type=Path, nargs="+", help="Disjoint legacy JSONL shards")
    parser.add_argument("--write-csv", type=Path, help="Save validated raw outcomes as a new CSV")
    parser.add_argument("--output", type=Path, help="Save the Markdown table to a new file")
    args = parser.parse_args()
    if args.run:
        outcomes = read_replay_run(args.run)
    elif args.raw:
        outcomes = read_replay(args.raw)
    else:
        if args.write_csv:
            parser.error("--write-csv requires --run or --raw")
        outcomes = read_reference()
    if args.write_csv:
        write_correctness(args.write_csv, outcomes)
    table = render(outcomes)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(table)
    print(table, end="")


if __name__ == "__main__":
    main()
