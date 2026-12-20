"""Shared command line for validated manifests and append-free per-image measurements."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from experiments.registry import plan, validate_manifest
from vlm_image_dependence.evaluation.runs import hash_file
from vlm_image_dependence.generation.studies import Study
from vlm_image_dependence.interventions.policies import AttentionKnockout as KO
from vlm_image_dependence.models.registry import MODELS


def items(rows, root: Path, study: str, *, depth: int, limit: int | None = None):
    seen = set()
    images = set()
    count = 0
    for row in rows:
        if row["item_id"] in seen or row["image_sha256"] in images:
            raise ValueError("Expected unique item IDs and image hashes")
        seen.add(row["item_id"])
        images.add(row["image_sha256"])
        if row["answer"] not in row["choices"]:
            raise ValueError("Answer outside vocabulary")
        if study in {"stages", "swap", "replay"} and not row.get("stages"):
            raise ValueError("Use the replay split for fixed prefixes and expression stages")
        for record in [row, *list(row.get("donors", {}).values() if study == "swap" else [])]:
            path = root / record["image_path"]
            if hash_file(path) != record.get("image_sha256", record.get("sha256")):
                raise ValueError(f"Image checksum mismatch: {path.name}")
            record["image_path"] = str(path)
        if list(plan(study, row, depth)):
            yield row
            count += 1
            if limit and count >= limit:
                break
    if count == 0:
        raise ValueError("No eligible examples")


def run_batch(model, row, batch, parity):
    sample = row if not batch.history else {**row, **row["histories"][batch.history]}
    run_individually = batch.run_individually or model.loaded.provenance.get("model_family") == "internvl3"
    if run_individually and batch.sources:
        raise ValueError("Fixed-prefix study requires matched Qwen2.5-VL batches")
    params = {"information": batch.information, "mode": batch.mode}
    for offset in range(0, len(batch.policies), 1 if run_individually else 4):
        if run_individually:
            policy = batch.policies[offset]
            cells = [
                model.generate(
                    sample,
                    policy,
                    **params,
                    prefix=batch.prefix or None,
                    check_parity=parity and policy == KO() and not batch.prefix,
                )
            ]
        else:
            cells = model.group(
                sample,
                batch.policies[offset : offset + 4],
                **params,
                sources=batch.sources[offset : offset + 4] or None,
                check_parity=parity,
            )
        for i, cell in enumerate(cells, offset):
            yield {
                **cell,
                **batch.metadata,
                "comparison": batch.name,
                "arm": batch.labels[i] if batch.labels else "replay",
            }


def execute(model, row, study, parity):
    digests = {}
    results = []
    for batch in plan(study, row, model.depth):
        for cell in run_batch(model, row, batch, parity):
            digest = cell["stage_a"]["cache_digest"]["sha256"]
            key = (batch.history, batch.information, batch.mode)
            if digests.setdefault(key, digest) != digest:
                raise RuntimeError("The recipient cache changed across matched measurements")
            results.append(cell)
    if study == "stages":
        ref = results[0]["generated_token_ids"]
        for r in results[1:]:
            k = r["answer_image_access_cutoff"]
            if len(ref) <= k or r["generated_token_ids"][:k] != ref[:k]:
                raise RuntimeError("The free-decoding prefix was not preserved")
            if r["arm"] in row.get("stage_prefixes", {}) and ref[:k] != row["stage_prefixes"][r["arm"]]:
                raise RuntimeError("Free decoding differs from the frozen expression trajectory")
    if study == "swap":
        for name in ("swap_before", "swap_after"):
            group = {r["arm"]: r for r in results if r["comparison"] == name}
            if group["self"]["generated_token_ids"] != group["none"]["generated_token_ids"]:
                raise RuntimeError("Self-swap changed the output")
    return results


def main(studies: dict[str, Study]) -> None:
    p = argparse.ArgumentParser(description="Validate a paper manifest or run inference in a new directory.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--study", choices=studies, default=next(iter(studies)))
    p.add_argument("--limit", type=int, help="Run only the first N eligible examples")
    p.add_argument("--check-only", action="store_true", help="Check inputs/conditions on CPU without weights")
    p.add_argument("--allow-custom", action="store_true", help="Allow inputs outside the paper design")
    p.add_argument("--model", choices=MODELS, default="32b")
    p.add_argument("--output", type=Path, help="A new output directory")
    p.add_argument("--visual-tokens", type=int)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if args.model != "32b" and args.study in ("replay", "stages", "swap"):
        p.error("Frozen prefixes and expression stages are specific to Qwen2.5-VL-32B")
    if not args.check_only and args.output is None:
        p.error("Pass --output NEW_DIRECTORY or --check-only")
    manifest = args.manifest.read_bytes()
    rows = [json.loads(line) for line in manifest.splitlines() if line.strip()]
    try:
        name = validate_manifest(args.study, rows, allow_custom=args.allow_custom)
    except ValueError as exc:
        p.error(f"{exc} For other inputs, pass --allow-custom.")
    depth = MODELS[args.model].depth
    examples = list(items(rows, args.manifest.parent, args.study, depth=depth, limit=args.limit))
    if len({row.get("turn_structure") == "single" for row in examples}) != 1:
        p.error("Use separate manifests for single-turn and multi-turn tasks")
    if args.visual_tokens is not None and args.visual_tokens < 1:
        p.error("--visual-tokens must be positive")
    budget = args.visual_tokens or (256 if examples[0].get("turn_structure") == "single" else 1280)
    expected = sum(len(batch.policies) for item in examples for batch in plan(args.study, item, depth))
    print(
        f"{args.study} ({name}): {len(examples)} images, {expected} measurements, {budget} visual tokens",
        flush=True,
    )
    if args.check_only:
        return
    from vlm_image_dependence.generation.runner import Runner

    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    model = Runner.load(args.model, budget)
    settings = {
        "study": args.study,
        "input_set": name,
        "datasets": sorted({r["dataset"] for r in examples}),
        "model_id": model.loaded.provenance["model_id"],
        "revision": model.loaded.provenance.get("model_revision"),
        "depth": model.depth,
        "max_visual_tokens": budget,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "images": len(examples),
        "measurements": expected,
        "limit": args.limit,
        "packages": {name: version(name) for name in ("numpy", "torch", "transformers", "pillow")},
    }
    if model.depth != depth:
        raise ValueError(f"Unexpected checkpoint depth {model.depth}")
    (dest / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    n = 0
    with (dest / "results.jsonl").open("x") as out:
        for idx, item in enumerate(examples):
            cells = execute(model, item, args.study, parity=(idx == 0))
            for r in cells:
                out.write(json.dumps(r, allow_nan=False) + "\n")
                n += 1
            out.flush()
            print(f"{idx + 1}/{len(examples)} images", flush=True)
    if n != expected:
        raise RuntimeError("Incomplete study")
    (dest / "complete.json").write_text(
        json.dumps(
            {
                "rows": n,
                "sha256": hash_file(dest / "results.jsonl"),
                "settings_sha256": hash_file(dest / "settings.json"),
            }
        )
        + "\n"
    )
