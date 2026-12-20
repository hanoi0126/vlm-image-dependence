"""Rendering."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image, ImageDraw

IMAGE_SIZE = 512

EDGE_MARGIN_PX = 12

PALETTE: dict[str, tuple[int, int, int]] = {
    "blue": (80, 122, 204),
    "red": (220, 68, 55),
    "yellow": (235, 195, 52),
    "green": (88, 177, 75),
}

SIZE_RADIUS_PX: dict[str, int] = {"xs": 14, "s": 20, "l": 26, "xl": 32}


class SourceGenerationError(ValueError):
    """Raised when a balanced local source cannot be generated safely."""


@dataclass(frozen=True)
class RenderedObject:
    """One object specification whose location is defined by its center."""

    center_xy: tuple[int, int]
    color: str
    shape: str
    size: str
    location: str
    angle: int


def _polygon_points(
    *,
    center_xy: tuple[int, int],
    radius: int,
    vertex_angles: Sequence[float],
) -> list[tuple[int, int]]:
    cx, cy = center_xy
    return [
        (
            round(cx + radius * math.cos(math.radians(angle))),
            round(cy + radius * math.sin(math.radians(angle))),
        )
        for angle in vertex_angles
    ]


def _draw_object_layer(obj: RenderedObject) -> Image.Image:
    layer = Image.new("RGBA", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = obj.center_xy
    radius = SIZE_RADIUS_PX[obj.size]
    fill = (*PALETTE[obj.color], 255)
    if obj.shape == "circle":
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=fill)
    elif obj.shape == "square":
        draw.rectangle((cx - radius, cy - radius, cx + radius, cy + radius), fill=fill)
    elif obj.shape == "triangle":
        draw.polygon(
            _polygon_points(
                center_xy=obj.center_xy,
                radius=radius,
                vertex_angles=(0.0, 120.0, 240.0),
            ),
            fill=fill,
        )
    elif obj.shape == "star":
        star_angles = tuple(index * 36.0 for index in range(10))
        points: list[tuple[int, int]] = []
        for point_index, angle in enumerate(star_angles):
            point_radius = radius if point_index % 2 == 0 else round(0.45 * radius)
            points.extend(
                _polygon_points(
                    center_xy=obj.center_xy,
                    radius=point_radius,
                    vertex_angles=(angle,),
                )
            )
        draw.polygon(points, fill=fill)
    else:
        raise SourceGenerationError(f"unsupported shape {obj.shape!r}")
    if obj.angle:
        layer = layer.rotate(
            obj.angle,
            resample=Image.Resampling.BICUBIC,
            center=obj.center_xy,
        )
    bbox = layer.getbbox()
    if bbox is None:
        raise SourceGenerationError("rendered object has no nontransparent pixels")
    left, upper, right_exclusive, lower_exclusive = bbox
    if (
        left < EDGE_MARGIN_PX
        or upper < EDGE_MARGIN_PX
        or right_exclusive - 1 > IMAGE_SIZE - 1 - EDGE_MARGIN_PX
        or lower_exclusive - 1 > IMAGE_SIZE - 1 - EDGE_MARGIN_PX
    ):
        raise SourceGenerationError(f"rendered object violates the edge margin: bbox={bbox}")
    return layer
