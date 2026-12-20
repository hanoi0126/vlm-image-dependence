"""Integrity checks shared by analysis of completed inference runs."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path


def hash_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_run(directory: Path) -> tuple[dict, Iterator[dict]]:
    """Read settings and verify the full results stream before reporting estimates."""
    try:
        complete = json.loads((directory / "complete.json").read_bytes())
        data = (directory / "settings.json").read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"Incomplete run in {directory}. Missing {Path(exc.filename).name}") from exc
    settings = json.loads(data)
    # Runs predating the input registry only recorded the result digest.
    if "input_set" in settings or "settings_sha256" in complete:
        if hashlib.sha256(data).hexdigest() != complete.get("settings_sha256"):
            raise ValueError("Settings digest does not match complete.json")
    if complete["rows"] != settings["measurements"] or not settings["images"]:
        raise ValueError("Run counts do not match the planned study")

    def rows() -> Iterator[dict]:
        digest = hashlib.sha256()
        count = 0
        with (directory / "results.jsonl").open("rb") as stream:
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                if (
                    row.get("model_id") != settings["model_id"]
                    or row.get("study", settings["study"]) != settings["study"]
                    or row.get("model_revision", settings.get("revision")) != settings.get("revision")
                ):
                    raise ValueError("Mismatched model, revision or study")
                count += 1
                yield row
        if digest.hexdigest() != complete["sha256"] or count != complete["rows"]:
            raise ValueError("Results digest or row count does not match complete.json")

    return settings, rows()
