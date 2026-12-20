"""Synthetic counting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from PIL import Image, ImageDraw

from vlm_image_dependence.datasets.rendering import (
    IMAGE_SIZE,
    RenderedObject,
    _draw_object_layer,
)

COLORS: tuple[str, ...] = ("blue", "red", "yellow", "green")

SHAPES: tuple[str, ...] = ("star", "circle", "triangle", "square")

QUADRANTS: tuple[str, ...] = ("upper_left", "upper_right", "lower_left", "lower_right")

ANSWER_VALUES: tuple[int, ...] = (0, 1, 2)

FIXED_SIZE = "l"

FIXED_ANGLE = 0

QUADRANT_SLOTS: dict[str, tuple[tuple[int, int], ...]] = {
    "upper_left": ((76, 76), (180, 76), (76, 180), (180, 180)),
    "upper_right": ((332, 76), (436, 76), (332, 180), (436, 180)),
    "lower_left": ((76, 332), (180, 332), (76, 436), (180, 436)),
    "lower_right": ((332, 332), (436, 332), (332, 436), (436, 436)),
}

SLOTS_PER_QUADRANT = 4

GUIDE_COLOR = (168, 168, 168)

GUIDE_WIDTH = 3

DEFAULT_OBJECTS_PER_SCENE = 6

MIN_OBJECTS_PER_SCENE = 6

MAX_OBJECTS_PER_SCENE = 8

TOTAL_TARGETS_PER_SCENE = max(ANSWER_VALUES) + 1


class SceneGenerationError(ValueError):
    """Raised when a scene cannot be built while honouring every constraint."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _stable_rank(*parts: object) -> str:
    return _sha256_text("|".join(_canonical_json(part) for part in parts))


def _stable_choice(values: Sequence[Any], *parts: object) -> Any:
    if not values:
        raise SceneGenerationError("cannot choose from an empty sequence")
    ordered = sorted(values, key=lambda value: (_stable_rank(*parts, value), str(value)))
    return ordered[0]


def _stable_take(values: Sequence[Any], count: int, *parts: object) -> list[Any]:
    if not 0 <= int(count) <= len(values):
        raise SceneGenerationError(f"cannot take {int(count)} of {len(values)} values")
    ordered = sorted(values, key=lambda value: (_stable_rank(*parts, value), str(value)))
    return ordered[: int(count)]


def quadrant_for_center(center_xy: tuple[int, int]) -> str:
    """Return the quadrant label for a centre, matching the delayed-demand convention."""
    x, y = center_xy
    horizontal = "left" if x < IMAGE_SIZE // 2 else "right"
    vertical = "upper" if y < IMAGE_SIZE // 2 else "lower"
    return f"{vertical}_{horizontal}"


@dataclass(frozen=True)
class SceneObject:
    """One placed object.  ``size``/``angle`` are constant by design."""

    center_xy: tuple[int, int]
    color: str
    shape: str
    quadrant: str
    role: str  # anchor | target_in | target_out | filler_in | filler_out

    def to_rendered(self) -> RenderedObject:
        return RenderedObject(
            center_xy=self.center_xy,
            color=self.color,
            shape=self.shape,
            size=FIXED_SIZE,
            location=self.quadrant,
            angle=FIXED_ANGLE,
        )


@dataclass(frozen=True)
class Scene:
    """A frozen scene plus its two-turn answer key."""

    scene_id: str
    dataset_seed: int
    objects_per_scene: int
    anchor_color: str
    anchor_shape: str
    anchor_quadrant: str
    target_color: str
    turn2_answer: int
    target_total_in_image: int
    decoy_quadrant: str
    decoy_target_count: int
    objects: tuple[SceneObject, ...]

    def to_row(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "dataset_seed": self.dataset_seed,
            "objects_per_scene": self.objects_per_scene,
            "anchor_color": self.anchor_color,
            "anchor_shape": self.anchor_shape,
            "anchor_quadrant": self.anchor_quadrant,
            "target_color": self.target_color,
            "turn1_answer": self.anchor_quadrant,
            "turn2_answer": self.turn2_answer,
            "target_total_in_image": self.target_total_in_image,
            "decoy_quadrant": self.decoy_quadrant,
            "decoy_target_count": self.decoy_target_count,
            "objects": [asdict(obj) for obj in self.objects],
        }


def _cell_catalogue() -> list[tuple[str, int]]:
    return [(quadrant, answer) for quadrant in QUADRANTS for answer in ANSWER_VALUES]


def _assign_cells_v1(n_scenes: int, dataset_seed: int) -> list[tuple[str, int]]:
    """Original assignment: one global permutation of *all* scene indices.

    Kept only so the bundles frozen before 2026-08-29 stay byte-regenerable.
    It makes a scene's cell depend on how many scenes the bundle has, because
    an index's *position* in the sorted permutation shifts when other indices
    join it -- see ``_assign_cells_v2`` for why that is a defect.
    """
    cells = _cell_catalogue()
    if n_scenes % len(cells) != 0:
        raise SceneGenerationError(f"n_scenes must be a multiple of {len(cells)}; got {n_scenes}")
    catalogue = cells * (n_scenes // len(cells))
    order = sorted(
        range(n_scenes), key=lambda index: (_stable_rank("cell-order", dataset_seed, index), index)
    )
    assigned: list[tuple[str, int] | None] = [None] * n_scenes
    for position, index in enumerate(order):
        assigned[index] = catalogue[position]
    return [cell for cell in assigned if cell is not None]


def _assign_cells_v2(n_scenes: int, dataset_seed: int) -> list[tuple[str, int]]:
    """Nesting-stable assignment: a scene's cell never depends on ``n_scenes``.

    Scene ``arc-000i`` sits in block ``i // 12`` at position ``i % 12``, and the
    12 cells of a block are permuted using only ``(dataset_seed, block, cell)``.
    Two consequences the v1 scheme did not have:

      * bundles nest.  The n=24 and n=36 bundles at one seed share their first
        24 scenes byte for byte, so a scene id identifies a scene and a larger
        bundle *extends* the evidence from a smaller one instead of replacing
        it.  Under v1 the 2026-08-27 n=24 and n=36 bundles reused all 24 scene
        ids while agreeing on only 2 of the 24 scenes.
      * every prefix whose length is a multiple of 12 is itself exactly
        balanced, so a truncated smoke subset keeps the quadrant x answer
        balance rather than sampling it.

    Scene id order still does not leak the schedule: the permutation is keyed
    on the seed, and each scene is evaluated from its own image alone.
    """
    cells = _cell_catalogue()
    if n_scenes % len(cells) != 0:
        raise SceneGenerationError(f"n_scenes must be a multiple of {len(cells)}; got {n_scenes}")
    assigned: list[tuple[str, int]] = []
    for block in range(n_scenes // len(cells)):
        ordered = sorted(
            cells,
            key=lambda cell: (_stable_rank("cell-order-v2", dataset_seed, block, cell), str(cell)),
        )
        assigned.extend(ordered)
    return assigned


SCENE_LAYOUTS = {"v1-global-permutation": _assign_cells_v1, "v2-nested-blocks": _assign_cells_v2}

DEFAULT_SCENE_LAYOUT = "v2-nested-blocks"


def _balanced_cells(
    n_scenes: int, dataset_seed: int, layout: str = DEFAULT_SCENE_LAYOUT
) -> list[tuple[str, int]]:
    """Return one (anchor_quadrant, turn2_answer) cell per scene, exactly balanced."""
    try:
        assign = SCENE_LAYOUTS[layout]
    except KeyError:
        raise SceneGenerationError(
            f"unknown scene layout {layout!r}; expected one of {sorted(SCENE_LAYOUTS)}"
        ) from None
    return assign(n_scenes, dataset_seed)


def _outside_target_count(answer: int) -> int:
    """Targets placed in the decoy quadrant.

    Held at ``TOTAL_TARGETS_PER_SCENE - answer`` so the whole-image target count
    is the same for every answer (it cannot leak the answer), never equals the
    answer (counting the whole image always fails), and differs from the answer
    itself (counting the wrong quadrant always fails).
    """
    return TOTAL_TARGETS_PER_SCENE - int(answer)


def build_scene(
    scene_id: str,
    *,
    anchor_quadrant: str,
    turn2_answer: int,
    dataset_seed: int,
    objects_per_scene: int = DEFAULT_OBJECTS_PER_SCENE,
) -> Scene:
    """Build one scene deterministically from its identifier and assigned cell."""
    if anchor_quadrant not in QUADRANTS:
        raise SceneGenerationError(f"unknown quadrant {anchor_quadrant!r}")
    if int(turn2_answer) not in ANSWER_VALUES:
        raise SceneGenerationError(f"turn2_answer must be one of {ANSWER_VALUES}")
    n_objects = int(objects_per_scene)
    if not MIN_OBJECTS_PER_SCENE <= n_objects <= MAX_OBJECTS_PER_SCENE:
        raise SceneGenerationError(
            f"objects_per_scene must be in [{MIN_OBJECTS_PER_SCENE}, {MAX_OBJECTS_PER_SCENE}]"
        )

    if n_objects % 2 != 0:
        raise SceneGenerationError(f"objects_per_scene must be even; got {n_objects}")
    per_quadrant = n_objects // 2
    if per_quadrant < 1 + max(ANSWER_VALUES) or per_quadrant < TOTAL_TARGETS_PER_SCENE:
        raise SceneGenerationError(f"each populated quadrant needs at least {TOTAL_TARGETS_PER_SCENE} slots")
    if per_quadrant > SLOTS_PER_QUADRANT:
        raise SceneGenerationError(f"a quadrant has only {SLOTS_PER_QUADRANT} slots; needed {per_quadrant}")

    answer = int(turn2_answer)
    n_outside_target = _outside_target_count(answer)
    n_in_fillers = per_quadrant - 1 - answer
    n_out_fillers = per_quadrant - n_outside_target
    if n_in_fillers < 0 or n_out_fillers < 0:
        raise SceneGenerationError(f"cannot lay out answer={answer} with {per_quadrant} slots per quadrant")

    seed_parts = (dataset_seed, scene_id)
    anchor_color = _stable_choice(COLORS, "anchor-color", *seed_parts)
    anchor_shape = _stable_choice(SHAPES, "anchor-shape", *seed_parts)
    target_color = _stable_choice(
        [color for color in COLORS if color != anchor_color],
        "target-color",
        *seed_parts,
    )
    filler_colors = [color for color in COLORS if color != target_color]

    decoy_quadrant = _stable_choice(
        [quadrant for quadrant in QUADRANTS if quadrant != anchor_quadrant],
        "decoy-quadrant",
        *seed_parts,
    )

    chosen_in = _stable_take(QUADRANT_SLOTS[anchor_quadrant], per_quadrant, "in-slots", *seed_parts)
    anchor_center = chosen_in[0]
    target_in_centers = chosen_in[1 : 1 + answer]
    filler_in_centers = chosen_in[1 + answer :]

    chosen_out = _stable_take(QUADRANT_SLOTS[decoy_quadrant], per_quadrant, "out-slots", *seed_parts)
    target_out_centers = chosen_out[:n_outside_target]
    filler_out_centers = chosen_out[n_outside_target:]

    objects: list[SceneObject] = [
        SceneObject(
            center_xy=anchor_center,
            color=anchor_color,
            shape=anchor_shape,
            quadrant=quadrant_for_center(anchor_center),
            role="anchor",
        )
    ]

    def _target(center: tuple[int, int], role: str, index: int) -> SceneObject:
        return SceneObject(
            center_xy=center,
            color=target_color,
            shape=_stable_choice(SHAPES, "target-shape", role, index, *seed_parts),
            quadrant=quadrant_for_center(center),
            role=role,
        )

    def _filler(center: tuple[int, int], role: str, index: int) -> SceneObject:
        color = _stable_choice(filler_colors, "filler-color", role, index, *seed_parts)
        allowed_shapes = [shape for shape in SHAPES if not (color == anchor_color and shape == anchor_shape)]
        shape = _stable_choice(allowed_shapes, "filler-shape", role, index, *seed_parts)
        return SceneObject(
            center_xy=center,
            color=color,
            shape=shape,
            quadrant=quadrant_for_center(center),
            role=role,
        )

    objects.extend(_target(center, "target_in", index) for index, center in enumerate(target_in_centers))
    objects.extend(_target(center, "target_out", index) for index, center in enumerate(target_out_centers))
    objects.extend(_filler(center, "filler_in", index) for index, center in enumerate(filler_in_centers))
    objects.extend(_filler(center, "filler_out", index) for index, center in enumerate(filler_out_centers))

    ordered = tuple(sorted(objects, key=lambda obj: (obj.center_xy[1], obj.center_xy[0])))
    scene = Scene(
        scene_id=scene_id,
        dataset_seed=int(dataset_seed),
        objects_per_scene=n_objects,
        anchor_color=anchor_color,
        anchor_shape=anchor_shape,
        anchor_quadrant=anchor_quadrant,
        target_color=target_color,
        turn2_answer=answer,
        target_total_in_image=answer + n_outside_target,
        decoy_quadrant=decoy_quadrant,
        decoy_target_count=n_outside_target,
        objects=ordered,
    )
    validate_scene(scene)
    return scene


def validate_scene(scene: Scene) -> None:
    """Fail closed on every invariant the task design depends on."""
    objects = scene.objects
    if len(objects) != scene.objects_per_scene:
        raise SceneGenerationError(
            f"{scene.scene_id}: expected {scene.objects_per_scene} objects, got {len(objects)}"
        )

    centers = [obj.center_xy for obj in objects]
    if len(set(centers)) != len(centers):
        raise SceneGenerationError(f"{scene.scene_id}: overlapping object centres")

    anchor_matches = [
        obj for obj in objects if obj.color == scene.anchor_color and obj.shape == scene.anchor_shape
    ]
    if len(anchor_matches) != 1:
        raise SceneGenerationError(
            f"{scene.scene_id}: anchor ({scene.anchor_color} {scene.anchor_shape}) appears {len(anchor_matches)} times"
        )
    if anchor_matches[0].quadrant != scene.anchor_quadrant:
        raise SceneGenerationError(f"{scene.scene_id}: anchor is not in the recorded quadrant")
    if scene.anchor_color == scene.target_color:
        raise SceneGenerationError(f"{scene.scene_id}: anchor colour equals target colour")

    in_region = [obj for obj in objects if obj.quadrant == scene.anchor_quadrant]
    regional_targets = [obj for obj in in_region if obj.color == scene.target_color]
    if len(regional_targets) != scene.turn2_answer:
        raise SceneGenerationError(
            f"{scene.scene_id}: regional target count {len(regional_targets)} != answer {scene.turn2_answer}"
        )

    total_targets = [obj for obj in objects if obj.color == scene.target_color]
    if len(total_targets) != scene.target_total_in_image:
        raise SceneGenerationError(f"{scene.scene_id}: recorded whole-image target count is wrong")
    if len(total_targets) == scene.turn2_answer:
        raise SceneGenerationError(
            f"{scene.scene_id}: whole-image target count equals the regional answer; "
            "counting the whole image would be indistinguishable from the task"
        )
    if not any(obj.quadrant != scene.anchor_quadrant for obj in total_targets):
        raise SceneGenerationError(f"{scene.scene_id}: no target colour outside the anchor quadrant")

    non_targets_in_region = [obj for obj in in_region if obj.color != scene.target_color]
    if not non_targets_in_region:
        raise SceneGenerationError(f"{scene.scene_id}: anchor quadrant holds no non-target object")

    # --- shortcut closures -------------------------------------------------
    populated = Counter(obj.quadrant for obj in objects)
    if set(populated) != {scene.anchor_quadrant, scene.decoy_quadrant}:
        raise SceneGenerationError(f"{scene.scene_id}: objects leaked outside the anchor/decoy quadrants")
    if populated[scene.anchor_quadrant] != populated[scene.decoy_quadrant]:
        raise SceneGenerationError(
            f"{scene.scene_id}: the anchor quadrant is identifiable by object count "
            f"({dict(populated)}); 'pick the busiest quadrant' would solve Turn 1"
        )
    if len(total_targets) != TOTAL_TARGETS_PER_SCENE:
        raise SceneGenerationError(
            f"{scene.scene_id}: whole-image target count {len(total_targets)} "
            f"!= the constant {TOTAL_TARGETS_PER_SCENE}; it would leak the answer"
        )
    decoy_targets = [
        obj for obj in objects if obj.quadrant == scene.decoy_quadrant and obj.color == scene.target_color
    ]
    if len(decoy_targets) != scene.decoy_target_count:
        raise SceneGenerationError(f"{scene.scene_id}: recorded decoy target count is wrong")
    if len(decoy_targets) == scene.turn2_answer:
        raise SceneGenerationError(
            f"{scene.scene_id}: the decoy quadrant holds the same target count as the answer; "
            "counting the wrong quadrant would still be correct"
        )


def _draw_quadrant_guides(canvas: Image.Image) -> None:
    """Draw the quadrant boundaries as a light cross through the centre."""
    draw = ImageDraw.Draw(canvas)
    middle = IMAGE_SIZE // 2
    fill = (*GUIDE_COLOR, 255)
    draw.line([(middle, 0), (middle, IMAGE_SIZE)], fill=fill, width=GUIDE_WIDTH)
    draw.line([(0, middle), (IMAGE_SIZE, middle)], fill=fill, width=GUIDE_WIDTH)


def render_scene(scene: Scene, *, boundary_guides: bool = False) -> Image.Image:
    canvas = Image.new("RGBA", (IMAGE_SIZE, IMAGE_SIZE), (255, 255, 255, 255))
    if boundary_guides:
        _draw_quadrant_guides(canvas)
    for obj in scene.objects:
        canvas.alpha_composite(_draw_object_layer(obj.to_rendered()))
    return canvas.convert("RGB")


def build_scenes(
    *,
    n_scenes: int,
    dataset_seed: int,
    objects_per_scene: int = DEFAULT_OBJECTS_PER_SCENE,
    layout: str = DEFAULT_SCENE_LAYOUT,
) -> list[Scene]:
    cells = _balanced_cells(n_scenes, dataset_seed, layout)
    return [
        build_scene(
            f"arc-{index:04d}",
            anchor_quadrant=cells[index][0],
            turn2_answer=cells[index][1],
            dataset_seed=dataset_seed,
            objects_per_scene=objects_per_scene,
        )
        for index in range(n_scenes)
    ]
