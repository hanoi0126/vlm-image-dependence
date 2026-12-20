"""Render the paper's synthetic scenes and validate every input against its original SHA-256."""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from vlm_image_dependence.datasets.donors import make_irrelevant_donor, make_target_donor
from vlm_image_dependence.datasets.manifests import input_name
from vlm_image_dependence.datasets.synthetic_counting import build_scenes, render_scene

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "inputs"
REVISION = "2a34ff28e2d815fafafc98e6faffbd13392cd7c0"


def save_checked(output, relative, image, digest, **save_options):
    buf = io.BytesIO()
    image.save(buf, format="PNG", **save_options)
    data = buf.getvalue()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(
            f"{relative}: PNG differs from paper input. Check source and Pillow / zlib versions."
        )
    path = output / relative
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflicting file: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return relative


def render(output, name, rows):
    # Layout assignment depends on the full original bundle, even for a subset.
    count, seed = (108, 20260918) if name == "replay" else (264, 20260827)
    scenes = {
        s.scene_id: s for s in build_scenes(n_scenes=count, dataset_seed=seed, layout="v2-nested-blocks")
    }

    def store(scene, suffix, digest):
        return save_checked(
            output,
            f"{name}/{scene.scene_id}{suffix}.png",
            render_scene(scene, boundary_guides=True),
            digest,
            compress_level=9,
        )

    for row in rows:
        scene = scenes[row["scene_id"]]
        row["image_path"] = store(scene, "", row["image_sha256"])
        row["scene"] = scene.to_row()
        for kind, spec in row.get("donors", {}).items():
            donor, _ = (
                make_irrelevant_donor(scene)
                if kind == "irrelevant"
                else make_target_donor(scene, spec["answer"])
            )
            spec["image_path"] = store(donor, "_" + kind, spec["sha256"])


def single_turn(output, name, rows, readout):
    import pyarrow.parquet as pq

    split = "train" if name == "direct" else "val"
    if readout is None:
        from huggingface_hub import hf_hub_download

        file = hf_hub_download(
            "Hanoi0126/readout-diagnostics",
            f"data/{split}-00000-of-00001.parquet",
            revision=REVISION,
            repo_type="dataset",
        )
    else:
        file = readout / f"{split}-00000-of-00001.parquet"
    records = {r["id"]: r for r in pq.read_table(file).to_pylist() if r["task"] == "color_count"}
    for row in rows:
        item = records[row["item_id"]]
        with Image.open(io.BytesIO(item["image"]["bytes"])) as im:
            row["image_path"] = save_checked(
                output, f"{name}/{item['scene_key']}.png", im, row["image_sha256"]
            )


def prepare(output, name, readout=None):
    rows = [json.loads(line) for line in (ASSETS / f"{name}.jsonl").read_text().splitlines()]
    if name in {"replay", "followup"}:
        render(output, name, rows)
    else:
        single_turn(output, name, rows, readout)
    if input_name(rows) != name:
        raise ValueError(f"Prepared records differ from the paper inputs for {name}")
    file = output / f"{name}.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if file.exists() and file.read_text() != payload:
        raise FileExistsError(f"Existing manifest differs: {file}")
    if not file.exists():
        with file.open("x") as stream:
            stream.write(payload)
    print(f"{file}: {len(rows)} verified images")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data"))
    p.add_argument(
        "--sets",
        nargs="+",
        choices=["replay", "followup", "single", "direct"],
        default=["replay", "followup"],
    )
    p.add_argument(
        "--readout", type=Path, help="Directory containing the pinned readout-diagnostics parquet files"
    )
    args = p.parse_args()
    for dataset in args.sets:
        prepare(args.output, dataset, args.readout)
