"""Rebuild real-image inputs from user-supplied question, graph and image files."""

import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path

from vlm_image_dependence.datasets.manifests import input_name

INDEX_DIR = Path(__file__).resolve().parents[1] / "assets/real"
COLORS = "black white red green blue yellow brown gray orange pink purple silver gold tan beige".split()
WITHHELD = set(COLORS) | set(
    "grey dark light blond blonde cream maroon teal navy violet turquoise khaki ivory bronze copper "
    "magenta lavender olive peach rust colored coloured colorful colourful multicolored multi-colored "
    "multicolour two-tone checkered striped".split()
)
NEUTRAL = (
    "Unrelated facts about a different scene. Clouds form when moist air rises and cools. "
    "Rivers transport water towards larger bodies of water. "
)


def color_attribute(text):
    words = text.lower().replace("-", " ").split()
    return any(w in WITHHELD or "color" in w or "colour" in w for w in words)


def describe(graph, partial=False):
    qualifier = "object colors withheld; " if partial else ""
    facts = [f"Annotated scene facts ({qualifier}not a solved answer):"]
    for oid, obj in sorted(graph["objects"].items()):
        labels = [v for v in obj["attributes"] if not partial or not color_attribute(v)]
        attributes = ", ".join(labels) or "unspecified"
        facts.append(
            f"Object {oid}: name={obj['name']}; attributes={attributes}; "
            f"box=({obj['x']},{obj['y']},{obj['w']},{obj['h']})."
        )
        for rel in sorted(obj["relations"], key=lambda r: (r["name"], r["object"])):
            facts.append(f"Object {oid} -- {rel['name']} --> Object {rel['object']}.")
    return "\n".join(facts)


def gqa_choices(image_id, answer):
    # Reconstruct the original distractor order independently for each image.
    seed = hashlib.sha256(f"20260915:relation_color:{image_id}:choices".encode()).hexdigest()
    rng = random.Random(seed)
    others = [color for color in COLORS if color != answer]
    rng.shuffle(others)
    values = [answer, *others[:4]]
    rng.shuffle(values)
    return dict(zip("ABCDE", values))


def gqa_items(index, questions, graphs):
    import pyarrow.parquet as pq

    graphs = json.loads(graphs.read_text())
    wanted = {r["image_id"] for r in index}
    selected = {}
    for shard in sorted(questions.glob("val_balanced*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=128, columns=["image.path", "qa"]):
            for record in batch.to_pylist():
                key = Path(record["image"]["path"]).stem
                if key in wanted:
                    if key in selected:
                        raise ValueError(f"Duplicate GQA image {key}")
                    selected[key] = record["qa"]
    if selected.keys() != wanted:
        raise ValueError(f"Missing {len(wanted - selected.keys())} images in GQA question shards")
    for row in index:
        key, i = row["image_id"], int(row["question_index"])
        qa = selected[key][i]
        answer = qa["answer"].strip().lower()
        choices = gqa_choices(key, answer)
        size = int(row["neutral_chars"])
        yield {
            "item_id": f"gqa/{key}/{i}",
            "dataset": "gqa_relation_color",
            "split": "discovery",
            "question": qa["question"],
            "choices": choices,
            "answer": next(k for k, v in choices.items() if v == answer),
            "accurate_description": describe(graphs[key]),
            "partial_description": describe(graphs[key], partial=True),
            "unrelated_description": (NEUTRAL * (1 + size // len(NEUTRAL)))[:size],
        }


def tally_items(index, questions):
    wanted = {r["question_id"] for r in index}
    selected = {}
    for r in json.loads(questions.read_text()):
        qid = str(r["question_id"])
        if qid in wanted:
            if qid in selected:
                raise ValueError(f"Duplicate TallyQA question {qid}")
            selected[qid] = r
    for row in index:
        qid = row["question_id"]
        if qid not in selected:
            raise ValueError(f"Missing TallyQA question {qid}")
        qa = selected[qid]
        if not qa["issimple"] or Path(qa["image"]).stem != row["image_id"]:
            raise ValueError(f"Wrong TallyQA record for question {qid}")
        yield {
            "item_id": f"tallyqa/simple/{qid}",
            "dataset": "tallyqa_simple_count",
            "split": "evaluation",
            "question": qa["question"],
            "choices": {str(i): str(i) for i in range(10)},
            "answer": str(qa["answer"]),
            "answer_type": "integer",
        }


def build(dataset, images, questions, graphs, output):
    with (INDEX_DIR / f"{dataset}.csv").open(newline="") as stream:
        index = list(csv.DictReader(stream))
    source = gqa_items(index, questions, graphs) if dataset == "gqa" else tally_items(index, questions)
    records, paths = [], []
    for row, item in zip(index, source, strict=True):
        image = images / f"{row['image_id']}.jpg"
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest != row["image_sha256"]:
            raise ValueError(f"Unexpected image bytes for {image}")
        paths.append(os.path.relpath(image, output.parent))
        records.append(
            {
                **item,
                "image_sha256": digest,
                "turn_structure": "multi",
                "turn1_question": "Keep this image available for my next question. Reply only Ready.",
                "turn1_answer": "Ready.",
            }
        )
    if input_name(records) != dataset:
        raise ValueError("Inputs differ from the study. Check the question and graph versions.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for item, path in zip(records, paths):
            stream.write(json.dumps({**item, "image_path": path}, ensure_ascii=False) + "\n")
    print(f"Verified and wrote {len(records)} {dataset} items to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("gqa", "tallyqa"), required=True)
    parser.add_argument(
        "--images", type=Path, required=True, help="Directory containing the original GQA JPEGs"
    )
    parser.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="TallyQA test JSON or directory of GQA validation Parquet shards",
    )
    parser.add_argument("--graphs", type=Path, help="GQA val_sceneGraphs.json")
    parser.add_argument("--output", type=Path, required=True, help="New local JSONL file")
    args = parser.parse_args()
    if args.dataset == "gqa" and not args.graphs:
        parser.error("--graphs is required for GQA")
    build(**vars(args))


if __name__ == "__main__":
    main()
