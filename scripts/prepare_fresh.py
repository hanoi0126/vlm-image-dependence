"""Recreate the independent count-balanced single-turn scenes in Figures C.1 and B.4."""

import argparse
import hashlib
import io
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw

from vlm_image_dependence.datasets.manifests import input_name

SEED = 20260925
SIZE = 256
RADIUS = {"xs": 18, "s": 25, "l": 31, "xl": 37}
COLORS = {"blue": (80, 122, 204), "red": (220, 68, 55), "yellow": (235, 195, 52), "green": (88, 177, 75)}
BOUNDS = {"left": (44, 124), "right": (130, 210), "upper": (44, 124), "lower": (130, 210)}


def place_object(rng, color, prior):
    shape = rng.choice(("circle", "square", "triangle", "star"))
    radius = rng.choices(tuple(RADIUS.values()), weights=(0.41, 0.41, 0.14, 0.04))[0]
    angle = rng.choice((0, 45, 90, 135))
    vertical, horizontal = rng.choice(
        (("upper", "left"), ("upper", "right"), ("lower", "left"), ("lower", "right"))
    )
    extent = radius * math.sqrt(2) if shape == "square" else radius
    for _ in range(300):
        x = rng.randint(*BOUNDS[horizontal])
        y = rng.randint(*BOUNDS[vertical])
        # Fourteen pixels of margin plus three for bicubic resampling.
        if min(x, y, SIZE - 1 - x, SIZE - 1 - y) < extent + 17:
            continue
        # The study rounded only the previously placed extents.
        if all(math.hypot(x - o["x"], y - o["y"]) >= extent + o["extent"] + 8 for o in prior):
            return dict(
                color=color, shape=shape, radius=radius, angle=angle, x=x, y=y, extent=round(extent, 1)
            )
    return None


def make_scene(index):
    """Retry the entire scene if any object cannot be placed."""
    target = index % 5 + 1
    for attempt in range(1000):
        rng = random.Random(f"{SEED}:{index}:{attempt}")
        n = 7 if rng.random() < 0.17 else 6
        asked = rng.choice(tuple(COLORS))
        others = [c for c in COLORS if c != asked]
        colors = [asked] * target + [rng.choice(others) for _ in range(n - target)]
        rng.shuffle(colors)
        objects = []
        for color in colors:
            obj = place_object(rng, color, objects)
            if obj is None:
                break
            objects.append(obj)
        else:
            values = list("12345")
            rng.shuffle(values)
            choices = dict(zip("ABCDE", values))
            answer = next(k for k, v in choices.items() if v == str(target))
            return objects, asked, choices, answer
    raise RuntimeError(f"Could not place scene {index}")


def render(objects):
    canvas = Image.new("RGBA", (SIZE, SIZE), "white")
    for obj in objects:
        layer = Image.new("RGBA", canvas.size)
        draw = ImageDraw.Draw(layer)
        x, y, r = obj["x"], obj["y"], obj["radius"]
        color = COLORS[obj["color"]]
        box = (x - r, y - r, x + r, y + r)
        if obj["shape"] == "circle":
            draw.ellipse(box, fill=color)
        elif obj["shape"] == "square":
            draw.rectangle(box, fill=color)
        else:
            vertices = []
            step = 120 if obj["shape"] == "triangle" else 36
            for i, a in enumerate(range(0, 360, step)):
                length = round(0.45 * r) if step == 36 and i % 2 else r
                vertices.append(
                    (
                        round(x + length * math.cos(math.radians(a))),
                        round(y + length * math.sin(math.radians(a))),
                    )
                )
            draw.polygon(vertices, fill=color)
        if obj["angle"]:
            layer = layer.rotate(obj["angle"], resample=Image.Resampling.BICUBIC, center=(x, y))
        canvas.alpha_composite(layer)
    buffer = io.BytesIO()
    canvas.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def prepare(output):
    rows = []
    images = {}
    for index in range(100):
        objects, asked, choices, answer = make_scene(index)
        key = f"balanced_{index:08d}"
        png = render(objects)
        images[f"fresh/{key}.png"] = png
        rows.append(
            {
                "item_id": f"{key}_color_count",
                "image_sha256": hashlib.sha256(png).hexdigest(),
                "dataset": "color_count",
                "split": "evaluation",
                "turn_structure": "single",
                "question": f"How many {asked} objects are there in the image?",
                "choices": choices,
                "answer": answer,
            }
        )
    if input_name(rows) != "fresh":
        raise ValueError(
            "Generated inputs differ from the reference set. Check Python, Pillow and zlib versions."
        )
    manifest = "".join(
        json.dumps({**row, "image_path": path}) + "\n" for path, row in zip(images, rows, strict=True)
    )
    files = {**images, "fresh.jsonl": manifest.encode()}
    for name, data in files.items():
        path = output / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Conflicting file: {path}")
    (output / "fresh").mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = output / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
    return output / "fresh.jsonl"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"), help="Parent directory of fresh.jsonl")
    print(f"{prepare(parser.parse_args().output)}: 100 verified scenes")
