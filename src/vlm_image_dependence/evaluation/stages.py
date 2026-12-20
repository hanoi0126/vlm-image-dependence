"""Rule-based extraction of object mentions and count statements from Qwen CoT text.

Written against the 200 B100 prefixes with scene metadata only (outcomes hidden),
after having seen outcomes for arc-0000..0005 during initial exploration.
"""

import re
from typing import TypedDict

COLORS = [
    "blue",
    "red",
    "yellow",
    "green",
    "black",
    "white",
    "gray",
    "grey",
    "gold",
    "purple",
    "orange",
    "pink",
    "brown",
]
SHAPES = [
    "star",
    "circle",
    "triangle",
    "square",
    "rectangle",
    "diamond",
    "pentagon",
    "hexagon",
    "heart",
    "oval",
]
NUMW = {
    "a": 1,
    "an": 1,
    "one": 1,
    "single": 1,
    "another": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "no": 0,
    "zero": 0,
    "none": 0,
}
C = "(" + "|".join(COLORS) + ")"
S = "(" + "|".join(SHAPES) + ")"
DET = r"(a|an|one|single|another|two|three|four|1|2|3|4|the|this|that|these|those)"
MOD = r"(?:(?:only|other|single|small|distinct|visible|additional|second|third|large|solid)\s+)*"

# "<det>? <mod>* <color> <shape>s?"
MENTION = re.compile(r"\b(?:" + DET + r"\s+)?" + MOD + C + r"(?:\s*-?\s*colored)?\s+" + S + r"(s?)\b")
# "<color> (shape and shape)" -> re-references in summaries
PAREN = re.compile(r"\b" + C + r"\s*\(([^)]*)\)")
# dangling color at the very end of a truncated prefix: "there is a blue"
DANGLING = re.compile(r"\b(?:a|an|one)\s+" + C + r"\s*$")
# explicit count of objects of one color: "two blue objects", "no yellow objects", "only one blue object"
COLOR_COUNT = re.compile(
    r"\b(no|zero|one|two|three|four|1|2|3|4|a single|only one|exactly one|exactly two)\s+"
    + C
    + r"\s+(objects?|items?|shapes?)\b"
)
NO_COLOR = re.compile(
    r"\bthere (?:is|are) no\s+" + C + r"\b|\bnone of (?:them|these|the objects)\s+(?:is|are)\s+" + C + r"\b"
)
ONLY_ONE_IS = re.compile(r"\bonly (one|two)\s+(?:of them\s+|of these\s+)?(?:is|are)\s+" + C + r"\b")
# total count in the quadrant: "there are three objects", "there are two" (truncated)
TOTAL = re.compile(
    r"\b(?:there (?:is|are)|contains|we (?:can )?(?:see|observe))\s+(one|two|three|four|five|1|2|3|4|5)\b(?=\s*(?:distinct\s+|visible\s+)?(?:objects?|shapes?|items?)\b|\s*$|\s*:)"
)


def norm(text):
    t = text.lower().replace("**", "").replace("*", "").replace('"', " ").replace("`", "")
    t = t.replace("grey", "gray")
    return t


class Mention(TypedDict):
    color: str
    shape: str | None
    n: int
    definite: bool
    start: int
    kind: str


def mentions(text):
    """Return (ordered list of mention dicts, type multiset dict)."""
    t = norm(text)
    out: list[Mention] = []
    for m in MENTION.finditer(t):
        det, color, shape, plural = m.group(1), m.group(2), m.group(3), m.group(4)
        definite = det in ("the", "this", "that", "these", "those")
        n = NUMW.get(det, 1) if det and not definite else (2 if plural and definite else 1)
        out.append(
            Mention(
                color=color,
                shape=shape,
                n=n,
                definite=definite,
                start=m.start(),
                kind="mention",
            )
        )
    for m in PAREN.finditer(t):
        color = m.group(1)
        for shape in re.findall(S, m.group(2)):
            out.append(
                Mention(
                    color=color,
                    shape=shape,
                    n=1,
                    definite=True,
                    start=m.start(),
                    kind="paren",
                )
            )
    d = DANGLING.search(t)
    if d:
        out.append(
            Mention(
                color=d.group(1),
                shape=None,
                n=1,
                definite=False,
                start=d.start(),
                kind="dangling",
            )
        )
    out.sort(key=lambda x: x["start"])
    # A definite mention ("the only green circle", "the blue star") refers back; it never adds an object
    # beyond the indefinite ones. count = max(sum of indefinite n, max definite n).
    indef, defn = {}, {}
    for x in out:
        k = (x["color"], x["shape"])
        if x["definite"]:
            defn[k] = max(defn.get(k, 0), x["n"])
        else:
            indef[k] = indef.get(k, 0) + x["n"]
    counts = {k: max(indef.get(k, 0), defn.get(k, 0)) for k in set(indef) | set(defn)}
    return out, counts


def count_statements(text):
    t = norm(text)
    color_counts = []
    for m in COLOR_COUNT.finditer(t):
        w = m.group(1)
        v = {"a single": 1, "only one": 1, "exactly one": 1, "exactly two": 2}.get(w, NUMW.get(w))
        color_counts.append((m.group(2), v, m.start()))
    for m in NO_COLOR.finditer(t):
        color_counts.append((m.group(1) or m.group(2), 0, m.start()))
    for m in ONLY_ONE_IS.finditer(t):
        color_counts.append((m.group(2), NUMW[m.group(1)], m.start()))
    totals = [
        (
            NUMW[m.group(1)]
            if m.group(1) in NUMW
            else {"five": 5}.get(m.group(1), int(m.group(1)) if m.group(1).isdigit() else None),
            m.start(),
        )
        for m in TOTAL.finditer(t)
    ]
    return sorted(color_counts, key=lambda x: x[2]), totals


def match_scene(counts, qa_objects):
    """Match a type multiset to the anchor-quadrant objects.

    qa_objects: list of dicts with color, shape, role. Returns per-object coverage and unmatched mentions.
    Exact (color, shape) first, then color-only (shape wrong or unspecified).
    """
    remaining = {k: v for k, v in counts.items() if v > 0}
    cover = [None] * len(qa_objects)
    for i, o in enumerate(qa_objects):
        k = (o["color"], o["shape"])
        if remaining.get(k, 0) > 0:
            remaining[k] -= 1
            cover[i] = "exact"
    for i, o in enumerate(qa_objects):
        if cover[i]:
            continue
        for k in list(remaining):
            if remaining[k] > 0 and k[0] == o["color"]:
                remaining[k] -= 1
                cover[i] = "color_only"
                break
    unmatched = [(k, v) for k, v in remaining.items() if v > 0]
    return cover, unmatched


STEP = re.compile(r"\n\s*\d+\.\s")
CLOSE = re.compile(r"\bno other\b|\bcount the\b|\blook for\b")


def list_closed(text, ms):
    """True if a new numbered step (or a closure phrase) starts after the last object mention."""
    t = norm(text)
    obj = [m for m in ms if m["kind"] != "paren"]
    if not obj:
        return False
    last = max(m["start"] for m in obj)
    return bool(STEP.search(t, last) or CLOSE.search(t, last))


NO_OTHER_ALL = re.compile(r"\bno other (?:objects|shapes|items)\b|\bno additional (?:objects|shapes|items)\b")


def claims_no_other_objects(text):
    return bool(NO_OTHER_ALL.search(norm(text)))


def classify(prefix, s):
    qa = [o for o in s["objects"] if o["quadrant"] == s["anchor_quadrant"]]
    qa = sorted(qa, key=lambda o: o["role"] != "anchor")
    ms, counts = mentions(prefix)
    cover, unmatched = match_scene(counts, qa)
    others = [(o, c) for o, c in zip(qa, cover) if o["role"] != "anchor"]
    others_cov = sum((c is not None for o, c in others))
    tgt = s["target_color"]
    ans = s["turn2_answer"]
    cc, totals = count_statements(prefix)
    tgt_counts = [v for col, v, _ in cc if col == tgt]
    other_counts = [(col, v) for col, v, _ in cc if col != tgt]
    wrong_other_counts = [(col, v) for col, v in other_counts if v != sum((o["color"] == col for o in qa))]
    wrong_tgt = [v for v in tgt_counts if v != ans]
    total_wrong = [v for v, _ in totals if v != 3]
    wrong_mentions = [k for k, v in unmatched]
    closed = list_closed(prefix, ms)
    implied = sum((v for (col, shape), v in counts.items() if col == tgt)) if closed else None
    false_closure = claims_no_other_objects(prefix) and others_cov < 2
    if wrong_mentions or wrong_tgt or wrong_other_counts or (closed and implied != ans) or false_closure:
        cat = "incorrect"
    elif tgt_counts:
        cat = "answer_stated"
    elif closed and implied == ans or others_cov == 2:
        cat = "complete"
    elif others_cov == 1:
        cat = "partial"
    else:
        cat = "none"
    tgt_cov = sum((c is not None and o["color"] == tgt for o, c in others))
    return dict(
        cat=cat,
        closed=closed,
        implied=implied,
        cover=[c for c in cover],
        others_cov=others_cov,
        tgt_cov=tgt_cov,
        anchor_cov=cover[0] is not None,
        wrong_mentions=wrong_mentions,
        tgt_counts=tgt_counts,
        other_counts=other_counts,
        totals=[v for v, _ in totals],
        total_wrong=bool(total_wrong),
        types={f"{k[0]} {k[1]}": v for k, v in counts.items()},
    )
