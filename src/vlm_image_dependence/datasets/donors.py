"""Counterfactual recoloring in the recipient scene."""

from dataclasses import replace

from .synthetic_counting import COLORS, Scene, SceneObject


def recolor(scene: Scene, index: int, color: str) -> Scene:
    objs = list(scene.objects)
    o = objs[index]
    objs[index] = SceneObject(
        center_xy=o.center_xy, color=color, shape=o.shape, quadrant=o.quadrant, role=o.role
    )
    return replace(scene, objects=tuple(objs))


def count_in(scene: Scene, quadrant: str, color: str) -> int:
    return sum(1 for o in scene.objects if o.quadrant == quadrant and o.color == color and o.role != "anchor")


def make_target_donor(scene: Scene, new_answer: int) -> tuple[Scene, dict]:
    """Recolor non-anchor objects in the anchor quadrant so the correct count becomes ``new_answer``
    (fillers -> target color to raise it, targets -> another non-anchor color to lower it)."""
    answer = scene.turn2_answer
    order = sorted(
        range(len(scene.objects)),
        key=lambda i: (scene.objects[i].center_xy[1], scene.objects[i].center_xy[0]),
    )
    fillers = [
        i
        for i in order
        if scene.objects[i].quadrant == scene.anchor_quadrant and scene.objects[i].role == "filler_in"
    ]
    targets = [
        i
        for i in order
        if scene.objects[i].quadrant == scene.anchor_quadrant and scene.objects[i].role == "target_in"
    ]
    other_color = next(c for c in COLORS if c not in (scene.target_color, scene.anchor_color))
    changes, donor = [], scene
    if new_answer > answer:
        for i in fillers[: new_answer - answer]:
            changes.append({"object_index": i, "from": scene.objects[i].color, "to": scene.target_color})
            donor = recolor(donor, i, scene.target_color)
    else:
        for i in targets[: answer - new_answer]:
            changes.append({"object_index": i, "from": scene.objects[i].color, "to": other_color})
            donor = recolor(donor, i, other_color)
    if (
        len(changes) != abs(new_answer - answer)
        or count_in(donor, scene.anchor_quadrant, scene.target_color) != new_answer
        or count_in(scene, scene.anchor_quadrant, scene.target_color) != answer
    ):
        raise ValueError(f"target change did not produce the intended count in {scene.scene_id}")
    return donor, {"changes": changes, "direction": new_answer - answer}


def make_irrelevant_donor(scene: Scene) -> tuple[Scene, dict]:
    """Recolor one object in the decoy quadrant; the anchor quadrant, hence the answer, is unchanged."""
    order = sorted(
        range(len(scene.objects)),
        key=lambda i: (scene.objects[i].center_xy[1], scene.objects[i].center_xy[0]),
    )
    candidates = [i for i in order if scene.objects[i].quadrant == scene.decoy_quadrant]
    if not candidates:
        raise ValueError(f"no decoy object in {scene.scene_id}")
    i = candidates[0]
    current = scene.objects[i].color
    new_color = next(c for c in COLORS if c not in (current, scene.anchor_color, scene.target_color))
    donor = recolor(scene, i, new_color)
    if count_in(donor, scene.anchor_quadrant, scene.target_color) != scene.turn2_answer:
        raise ValueError("irrelevant change altered the answer")
    return donor, {"object_index": i, "from": current, "to": new_color}
