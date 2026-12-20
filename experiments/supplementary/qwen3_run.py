"""Qwen3-VL comparisons on one GPU. See docs/supplementary.md#qwen3-vl."""

import argparse
import hashlib
import json
import os
from itertools import product
from pathlib import Path

from experiments.description_type.studies import DESCRIPTION_CUTS, DESCRIPTIONS
from experiments.question_access.studies import HISTORY_CUTS
from experiments.registry import validate_manifest
from experiments.response_format.studies import FORMAT_MODES
from vlm_image_dependence.datasets import prompts
from vlm_image_dependence.evaluation.stages import classify


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_image(root, name, checksum):
    require(not Path(name).is_absolute(), "Use an image path relative to the manifest")
    path = root / name
    require(digest(path) == checksum, f"Image hash mismatch for {name}")
    return str(path)


def make_cells(item, study):
    if study == "custom":
        candidates = item["cells"]
    else:
        modes = ("cot",)
        descriptions = ("none",)
        questions = (False,)
        cutoffs = (None, 0)
        if study == "format":
            modes = FORMAT_MODES
        elif study == "descriptions":
            descriptions = DESCRIPTIONS
            questions = (item["dataset"].startswith("gqa"),)
            cutoffs = DESCRIPTION_CUTS
        elif study == "history":
            questions = (False, True)
            cutoffs = HISTORY_CUTS
        else:
            raise ValueError(f"Unknown study: {study}")
        candidates = [
            dict(
                decode_mode=mode,
                information=info,
                block_question_image_access=qb,
                answer_image_access_cutoff="full" if tau is None else tau,
            )
            for mode, info, qb, tau in product(modes, descriptions, questions, cutoffs)
        ]

    # Ensure each condition has a matched baseline for this exact question and mode.
    unique = {}
    for options in candidates:
        cell = {**base(item), **options}
        require(
            not set(cell).difference(base(item), {"row_group_layer_starts"}),
            "Unknown cell key",
        )
        require(
            cell["item_id"] == item["item_id"] and cell["image_condition"] == "native",
            "Invalid item or image condition",
        )
        require(
            isinstance(cell["block_question_image_access"], bool),
            "Invalid question mask",
        )
        require(
            cell["information"] == "none" or cell["information"] in item,
            "Missing description",
        )
        mode = cell["decode_mode"]
        if not isinstance(mode, str) or mode not in prompts.INSTRUCTIONS:
            raise ValueError("Invalid decoding mode")
        prompts.question_text(item, mode)
        groups = cell.get("row_group_layer_starts") or {}
        if not isinstance(groups, dict):
            raise ValueError("Expected a mapping of row groups to layer starts")
        require(set(groups) <= {"question", "header", "decode"}, "Unknown row group")
        tau = cell["answer_image_access_cutoff"]
        require(tau == "full" or (type(tau) is int and tau >= 0), "Invalid cutoff")
        require(groups or "row_group_layer_starts" not in cell, "Empty row groups")
        if groups:
            require(
                tau == "full"
                and cell["blocked_layer_start"] == 64
                and not cell["block_question_image_access"],
                "Conflicting row masks",
            )
            starts = [start for start in groups.values() if start is not None]
            require(
                starts and all(type(start) is int and 0 <= start < 64 for start in starts),
                "Row groups require at least one active layer and starts in 0..63",
            )
        # Only the global setting uses 64 as a sentinel for full access.
        layer = cell["blocked_layer_start"]
        require(type(layer) is int and 0 <= layer <= 64, "Invalid decoder layer")
        ref = {**cell, "blocked_layer_start": 64, "answer_image_access_cutoff": "full"}
        ref.pop("row_group_layer_starts", None)
        for condition in (ref, cell):
            unique[json.dumps(condition, sort_keys=True)] = condition
    require(unique, "No measurements requested")
    return list(unique.values())


def load_jobs(manifest, study, history=None):
    require(study == "history" or history is None, "Only --study history accepts --history")
    jobs = []
    seen = set()
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if study != "custom":
        validate_manifest(study, rows)
    for item in rows:
        name = item["item_id"]
        require(name and name not in seen, "Use unique item IDs within each manifest")
        seen.add(name)
        require(item["answer"] in item["choices"], "Answer outside choices")
        require(
            item.get("turn_structure", "multi") in ("multi", "single"),
            "Unknown turn structure",
        )
        item["image_path"] = verified_image(manifest.parent, item["image_path"], item["image_sha256"])
        budget = item.get("max_visual_tokens", 256 if item.get("turn_structure") == "single" else 1280)
        require(type(budget) is int and budget > 0, "Invalid image budget")
        job = dict(item=item, id=f"{len(jobs):04d}", budget=budget)
        if study == "history":
            turns = item["histories"][history or "label"]
            item.update(turn1_question=turns["turn1_question"], turn1_answer=turns["turn1_answer"])
        if study == "stages":
            scene = item["scene"]
            require(
                scene["scene_id"] == item["scene_id"] and str(scene["turn2_answer"]) == item["answer"],
                "Scene identity mismatch",
            )
            require(item.get("turn_structure") != "single", "Stages require a follow-up task")
            prompts.question_text(item, "cot")
            classify("", scene)
            donor = {
                "self": dict(
                    image_path=item["image_path"], sha256=item["image_sha256"], answer=scene["turn2_answer"]
                )
            }
            for kind in ("target_a", "target_b", "irrelevant"):
                spec = item["donors"][kind]
                path = verified_image(manifest.parent, spec["image_path"], spec["sha256"])
                donor[kind] = dict(image_path=path, sha256=spec["sha256"], answer=spec["answer"])
            targets = [donor[k]["answer"] for k in ("target_a", "target_b")]
            require(targets == sorted({0, 1, 2} - {scene["turn2_answer"]}), "Incorrect target counts")
            require(
                donor["irrelevant"]["answer"] == scene["turn2_answer"], "Irrelevant donor changes the answer"
            )
            job.update(
                kind="replay_stage_swap",
                donors=donor,
                scene=scene,
                cutoffs=[16, 64],
                exploratory_cutoffs=[16],
            )
        else:
            job.update(kind="standard", cells=make_cells(item, study))
        jobs.append(job)
    require(jobs, "Empty manifest")
    return jobs


def base(item, qb=False):
    return dict(
        item_id=item["item_id"],
        decode_mode="cot",
        information="none",
        image_condition="native",
        block_question_image_access=qb,
        blocked_layer_start=64,
        answer_image_access_cutoff="full",
    )


def run_job(engine, job, path):
    item = job["item"]
    budget = job["budget"]
    require(digest(item["image_path"]) == item["image_sha256"], "Image digest mismatch")
    count = 0
    with path.open("x", encoding="utf-8") as f:

        def emit(row):
            nonlocal count
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            count += 1

        if job["kind"] == "standard":
            cells = job["cells"]
            groups = {}
            for c in cells:
                groups.setdefault(
                    (
                        c["decode_mode"],
                        c["information"],
                        c["block_question_image_access"],
                    ),
                    [],
                ).append(c)
            for (mode, info, qb), cs in groups.items():
                x = engine.build(item, mode, info, budget)
                refcell = {
                    **cs[0],
                    "blocked_layer_start": 64,
                    "answer_image_access_cutoff": "full",
                }
                refcell.pop("row_group_layer_starts", None)
                reference = engine.record(item, x, refcell)
                emit(reference)
                for c in cs:
                    if c == refcell:
                        continue
                    row = engine.record(item, x, c)
                    tau = c["answer_image_access_cutoff"]
                    layer = c["blocked_layer_start"]
                    if (
                        not c.get("row_group_layer_starts")
                        and layer == 64
                        and isinstance(tau, int)
                        and tau > 0
                    ):
                        k = min(tau, len(reference["generated_token_ids"]))
                        require(
                            row["generated_token_ids"][:k] == reference["generated_token_ids"][:k],
                            "pre-KO prefix mismatch",
                        )
                    emit(row)
        else:
            free = {}
            # Recompute model states independently under each replay condition.
            for qb in (False, True):
                c = base(item, qb)
                x = engine.build(item, budget=budget)
                free[qb] = engine.record(item, x, c)
                emit({**free[qb], "comparison": "free"})
            for origin in (False, True):
                seq = free[origin]["generated_token_ids"]
                for tau in job["cutoffs"]:
                    if len(seq) <= tau:
                        emit(
                            dict(
                                item_id=item["item_id"],
                                comparison="replay",
                                origin_blocked=origin,
                                tau=tau,
                                excluded="early_eos",
                            )
                        )
                        continue
                    prefix = seq[:tau]
                    for qb in (False, True):
                        x = engine.build(item, budget=budget)
                        for cut in ("full", tau):
                            row = engine.record(
                                item,
                                x,
                                {**base(item, qb), "answer_image_access_cutoff": cut},
                                prefix,
                            )
                            if qb == origin and cut == "full":
                                require(
                                    row["generated_token_ids"] == seq,
                                    "on-policy forced replay mismatch",
                                )
                            emit(
                                {
                                    **row,
                                    "comparison": "replay",
                                    "origin_blocked": origin,
                                    "tau": tau,
                                    "exploratory": tau in job["exploratory_cutoffs"],
                                }
                            )
                before = after = None
                for k in range(1, len(seq) + 1):
                    ann = classify(engine.proc.tokenizer.decode(seq[:k]), job["scene"])
                    if before is None and ann["others_cov"] >= 1:
                        before = k - 1
                    if after is None and ann["cat"] == "complete" and ann["others_cov"] >= 1:
                        after = k
                    if before is not None and after is not None:
                        break
                emit(
                    dict(
                        item_id=item["item_id"],
                        comparison="stage_positions",
                        question_blocked=origin,
                        before=before,
                        after=after,
                        free_length=len(seq),
                        prefix64_class=classify(engine.proc.tokenizer.decode(seq[:64]), job["scene"]),
                    )
                )
                for stage, tau in [("before", before), ("after", after)]:
                    if tau is None or tau >= len(seq):
                        emit(
                            dict(
                                item_id=item["item_id"],
                                comparison="stage",
                                stage=stage,
                                question_blocked=origin,
                                excluded="stage_not_reached",
                            )
                        )
                        continue
                    prefix = seq[:tau]
                    c = base(item, origin)
                    x = engine.build(item, budget=budget)
                    cont = engine.record(item, x, c, prefix)
                    require(
                        cont["generated_token_ids"] == seq,
                        "stage on-policy replay mismatch",
                    )
                    emit(
                        {
                            **cont,
                            "comparison": "stage",
                            "stage": stage,
                            "swap": "none",
                            "tau": tau,
                        }
                    )
                    row = engine.record(item, x, {**c, "answer_image_access_cutoff": tau}, prefix)
                    emit(
                        {
                            **row,
                            "comparison": "stage",
                            "stage": stage,
                            "swap": "knockout",
                            "tau": tau,
                        }
                    )
                    for kind in ["self", "target_a", "target_b", "irrelevant"]:
                        donor = job["donors"][kind]
                        p = donor["image_path"]
                        require(
                            digest(p) == donor["sha256"],
                            "Donor digest mismatch",
                        )
                        cache, layout, donor_ids = engine.donor_cache(item, c, budget, p)
                        x = engine.build(item, budget=budget)
                        require(
                            x.input_ids[0].tolist() == donor_ids,
                            "donor transcript/image-token grid mismatch",
                        )
                        require(layout == engine.layout, "Donor layout mismatch")
                        row = engine.record(item, x, c, prefix, cache, tau)
                        if kind == "self":
                            require(
                                row["generated_token_ids"] == cont["generated_token_ids"],
                                "self-swap mismatch",
                            )
                        emit(
                            {
                                **row,
                                "comparison": "stage",
                                "stage": stage,
                                "swap": kind,
                                "tau": tau,
                                "donor_answer": str(donor["answer"]),
                            }
                        )
                        del cache
        if job["kind"] == "standard":
            require(count == len(job["cells"]), "Incomplete measurements")
        emit({"completed": True, "job_id": job["id"], "result_rows": count})
    return count


def gpu_gate(engine, representatives, out):
    """Check no-op, replay, masking, and image-KV self-swap before scored jobs."""
    report = []
    for job in representatives:
        it = job["item"]
        budget = job["budget"]
        x = engine.build(it, budget=budget)
        c = base(it)
        seq, _ = engine.generate(x, c, limit=80)
        require(len(seq) >= 1, "Empty baseline")
        noop, _ = engine.generate(x, {**c, "answer_image_access_cutoff": 9999}, limit=80)
        require(seq == noop, "no-op mismatch")
        forced, _ = engine.generate(x, c, prefix=seq[: min(16, len(seq) - 1)], limit=80)
        require(seq == forced, "forced prefix mismatch")
        _, audit = engine.generate(x, {**c, "answer_image_access_cutoff": 0}, limit=16)
        require(len(audit["masked_layers"]) == 64, "Missing mask for a layer")
        if len(seq) > 16:
            early, _ = engine.generate(x, {**c, "answer_image_access_cutoff": 16}, limit=80)
            require(early[:16] == seq[:16], "pre-KO generation mismatch")
        # Verify the layer suffix independently from the token mask.
        _, audit = engine.generate(x, {**c, "blocked_layer_start": 60}, limit=4)
        require(audit["masked_layers"] == [60, 61, 62, 63], "Wrong masked layers")
        cache, layout, ids = engine.donor_cache(it, c, budget, it["image_path"])
        x = engine.build(it, budget=budget)
        require(layout == engine.layout and ids == x.input_ids[0].tolist(), "Self donor layout changed")
        for tau in (0, min(16, len(seq) - 1)):
            swapped, audit = engine.generate(x, c, prefix=seq[:tau], limit=80, donor=cache, swap_step=tau)
            require(swapped == seq, "GPU self-swap mismatch")
            require(len(audit["swapped_layers"]) == 64, "Missing swap for a layer")
        report.append(
            {
                "item": it["item_id"],
                "no_op": True,
                "forced_replay": True,
                "all_layer_mask": True,
                "layer_suffix_mask": True,
                "self_swap_steps": [0, min(16, len(seq) - 1)],
            }
        )
        del cache
    out.write_text(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--study",
        choices=["format", "descriptions", "history", "stages", "custom"],
        required=True,
    )
    parser.add_argument(
        "--history",
        choices=["attr", "label", "shape"],
        help="Turn-one history in the history study (default: label)",
    )
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path, help="New directory for results")
    operation.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs without loading model weights",
    )
    args = parser.parse_args()

    try:
        jobs = load_jobs(args.manifest, args.study, args.history)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Validated {len(jobs)} images for {args.study}")
    if args.check_only:
        return
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import importlib.metadata

    from vlm_image_dependence.models.qwen3 import MODEL, REVISION, Engine

    engine = Engine()
    args.out.mkdir(parents=True, exist_ok=False)
    run = dict(
        model=MODEL,
        versions={
            k: importlib.metadata.version(k) for k in ("torch", "transformers", "pillow", "accelerate")
        },
        revision=REVISION,
        study=args.study,
        history=(args.history or "label") if args.study == "history" else None,
        manifest_sha256=digest(args.manifest),
        images=len(jobs),
    )
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    with engine.interventions():
        gpu_gate(engine, jobs[:1], args.out / "checks.json")
        for job in jobs:
            run_job(engine, job, args.out / (job["id"] + ".jsonl"))


if __name__ == "__main__":
    main()
