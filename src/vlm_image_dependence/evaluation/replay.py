"""Validate fixed-prefix replay and aggregate its eight paired outcomes."""

import csv
import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from vlm_image_dependence.models.registry import MODELS

from .paired import Estimate, paired_bootstrap
from .runs import read_run

# Axis order after image: source of the 64 tokens, access during question
# processing in the replay, then answer access (full or cut at token 65).
ACCESS = ("allowed", "blocked")
COLUMNS = [
    f"source_{source}__replay_{replay}__{answer}"
    for source in ACCESS
    for replay in ACCESS
    for answer in ("full", "t64")
]


def _cell(row: dict) -> tuple[int, int, int]:
    for key in (
        "block_question_image_access",
        "block_answer_image_access",
        "strict_correct",
    ):
        if type(row[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    source = ("question_allowed", "question_blocked").index(row["forced_prefix_source"])
    question = row["block_question_image_access"]
    answer = row["block_answer_image_access"]
    if row.get("answer_image_access_cutoff") != (64 if answer else None):
        raise ValueError("Expected a 64-token cutoff only in the answer-blocked condition")
    for key, active in (
        ("question_selected_edges", question),
        ("generation_selected_edges", answer),
    ):
        if key in row and (row[key] > 0) != active:
            raise ValueError(f"{key} contradicts the requested intervention")
    return source, int(question), int(answer)


def _prefix(row: dict) -> tuple[int, ...]:
    tokens = row["generated_token_ids"]
    if not isinstance(tokens, list) or len(tokens) < 64 or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("Expected at least 64 nonnegative token IDs")
    prefix = tokens[:64]
    if "forced_generated_prefix" in row:
        meta = row["forced_generated_prefix"]
        if meta["length"] != 64 or meta["output_starts_with_prefix"] is not True:
            raise ValueError("Failed to force 64 tokens")
        if "token_ids_sha256" in meta:
            digest = hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
            if meta["token_ids_sha256"] != digest:
                raise ValueError("Forced prefix digest mismatch")
    return tuple(prefix)


def read_replay_run(directory: Path) -> np.ndarray:
    """Analyze one complete run, including explicitly limited smoke tests."""
    settings, rows = read_run(directory)
    model = MODELS["32b"]
    if (
        settings["study"] != "replay"
        or settings.get("input_set", "replay") not in ("replay", "custom")
        or settings["model_id"] != model.model_id
        or settings["revision"] != model.revision
        or settings["depth"] != model.depth
        or settings["max_visual_tokens"] <= 0
    ):
        raise ValueError("Expected a replay run with the registered 32B checkpoint")
    limit = settings["limit"]
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Invalid image limit")
    n = settings["images"]
    if settings.get("input_set", "replay") == "replay" and n != min(100, limit or 100):
        raise ValueError("Expected all 100 replay images or the explicitly requested limit")
    if settings["measurements"] != 8 * n:
        raise ValueError("Expected eight measurements per image")

    def replay_rows():
        for row in rows:
            if row.get("comparison") != "replay" or row.get("arm") != "replay":
                raise ValueError("Expected only replay conditions")
            yield row

    outcomes = _aggregate([(directory.name, replay_rows())])
    if len(outcomes) != n:
        raise ValueError("Image count does not match settings.json")
    return outcomes


def read_replay(paths: Iterable[Path]) -> np.ndarray:
    """Legacy JSONL shards have no run-level completion metadata."""

    def legacy(path):
        if any((path.parent / f).exists() for f in ("settings.json", "complete.json")):
            raise ValueError("Use --run DIRECTORY for a CLI run")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "comparison" in row or "arm" in row:
                    raise ValueError("Use --run DIRECTORY for a CLI run")
                yield row

    return _aggregate((path.name, legacy(path)) for path in paths)


def _aggregate(shards: Iterable[tuple[str, Iterable[dict]]]) -> np.ndarray:
    """Require complete eight-cell groups within each shard, ordered by item ID."""
    images = {}
    prefixes = {}
    outcomes = {}
    settings = set()
    for name, rows in shards:
        items = set()
        for number, row in enumerate(rows, 1):
            try:
                source, question, answer = _cell(row)
                item, image = row["item_id"], row["image_sha256"]
                if not isinstance(item, str) or not item or not re.fullmatch("[a-f0-9]{64}", image):
                    raise ValueError("Expected a nonempty item ID and SHA-256 image hash")
                if images.setdefault(item, image) != image:
                    raise ValueError(f"Image changed for {item}")
                prefix = _prefix(row)
                if prefixes.setdefault((item, source), prefix) != prefix:
                    raise ValueError(f"Non-identical prefix for {item} at fixed source")
                key = (item, source, question, answer)
                if key in outcomes:
                    raise ValueError(f"Duplicate cell for {item}")
                outcomes[key] = int(row["strict_correct"])
                items.add(item)
                settings.add(
                    tuple(
                        row.get(k)
                        for k in (
                            "model_id",
                            "dataset",
                            "decode_mode",
                            "mask_scope",
                        )
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{name}:{number}: {exc}") from exc
        if not items:
            raise ValueError(f"Empty shard: {name}")
        for item in items:
            if any((item, *indices) not in outcomes for indices in np.ndindex(2, 2, 2)):
                raise ValueError(f"Incomplete eight-cell group for {item} in {name}")
    if len(settings) != 1:
        raise ValueError("Expected one model, dataset, decoding mode and mask scope")
    if len(set(images.values())) != len(images):
        raise ValueError("One image hash appears under multiple item IDs")
    return np.array(
        [[outcomes[(item, *indices)] for indices in np.ndindex(2, 2, 2)] for item in sorted(images)],
        dtype=np.int8,
    ).reshape(-1, 2, 2, 2)


def read_correctness(path: Path) -> np.ndarray:
    """Read the compact public data. Validate both order and the binary outcomes."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["sample", *COLUMNS]:
            raise ValueError("Invalid replay CSV header")
        values = []
        for i, row in enumerate(rows, 1):
            if len(row) != 9 or row[0] != str(i) or not set(row[1:]) <= {"0", "1"}:
                raise ValueError(f"Invalid replay CSV sample {i}")
            values.append(row[1:])
    if not values:
        raise ValueError("No samples")
    return np.asarray(values, dtype=np.int8).reshape(-1, 2, 2, 2)


def write_correctness(path: Path, outcomes: np.ndarray) -> None:
    """Export only anonymized binary outcomes, preserving the bootstrap order."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample", *COLUMNS])
        for i, values in enumerate(outcomes.reshape(-1, 8), 1):
            writer.writerow([i, *values])


def summarize(outcomes: np.ndarray) -> dict[tuple[str, str], Estimate]:
    """Return loss in percentage points and its blocked-minus-allowed contrast."""
    if outcomes.shape[1:] != (2, 2, 2) or not len(outcomes) or not np.isin(outcomes, (0, 1)).all():
        raise ValueError("Expected binary outcomes with shape (images, 2, 2, 2)")
    full, t64 = outcomes.astype(float).transpose(3, 1, 2, 0)
    results = {}
    for source, name in enumerate(ACCESS):
        allowed, blocked = full[source] - t64[source]
        for condition, values in zip((*ACCESS, "difference"), (allowed, blocked, blocked - allowed)):
            interval = paired_bootstrap(values)
            results[name, condition] = Estimate(*(round(100 * v, 10) for v in interval))
    return results
