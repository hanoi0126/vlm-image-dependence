"""Batching."""

from __future__ import annotations

import hashlib
from typing import Any

from vlm_image_dependence.generation.batched_access import (
    compare_native_access_reference,
    run_access_batch,
    run_native_access_batch_reference,
)
from vlm_image_dependence.interventions.attention_knockout import (
    AccessCondition,
    ImageAccessSettings,
    image_access_condition,
    row_group_layer_condition,
)


def measurement_settings(row: dict[str, Any], n_layers: int) -> tuple[ImageAccessSettings, AccessCondition]:
    groups = row.get("row_group_layer_starts")
    if groups is not None:
        # Standard channels stay at full access; the row-group starts define the whole mask.
        return ImageAccessSettings(False, False, None), row_group_layer_condition(
            question_from=groups["question"],
            header_from=groups["header"],
            decode_from=groups["decode"],
            num_layers=n_layers,
        )
    layer, cutoff = row["blocked_layer_start"], row["answer_image_access_cutoff"]
    blocked = cutoff is not None or layer not in (None, n_layers)
    settings = ImageAccessSettings(
        row["block_question_image_access"],
        blocked,
        ("full" if cutoff is None else cutoff) if blocked else None,
    )
    return settings, image_access_condition(
        block_question_image_access=settings.block_question_image_access,
        block_answer_image_access=settings.block_answer_image_access,
        answer_image_access_cutoff=settings.answer_image_access_cutoff,
        blocked_layer_start=layer if layer not in (None, n_layers) else None,
    )


def needs_parity(row: dict[str, Any], n_layers: int, parity_items: int) -> bool:
    return (
        row["item_index"] < parity_items
        and row.get("row_group_layer_starts") is None
        and not row["block_question_image_access"]
        and row["answer_image_access_cutoff"] is None
        and row["blocked_layer_start"] in (None, n_layers)
    )


def forced_prefixes_for_group(
    indices: list[int],
    measurements: list[dict[str, Any]],
    forced_prefixes: dict[tuple[str, str], list[int]] | None,
) -> list[list[int]] | None:
    """Look up each row's recorded prefix; a tensor batch is either fully forced or free."""
    sources = [measurements[index].get("forced_prefix_source") for index in indices]
    if all(source is None for source in sources):
        return None
    if forced_prefixes is None:
        raise ValueError("Forced prefix sources were scheduled without recorded prefixes")
    prefixes = []
    for index, source in zip(indices, sources, strict=True):
        if source is None:
            raise ValueError("A condition group cannot mix forced and freely decoded rows")
        key = (measurements[index]["item_id"], source)
        if key not in forced_prefixes:
            raise ValueError(f"No recorded forced prefix for {key}")
        prefixes.append(list(forced_prefixes[key]))
    return prefixes + [prefixes[-1]] * (4 - len(prefixes))


def generate_group(
    indices: list[int],
    *,
    measurements: list[dict[str, Any]],
    n_layers: int,
    parity_items: int,
    common: dict[str, Any],
    forced_prefixes: dict[tuple[str, str], list[int]] | None = None,
) -> list[dict[str, Any]]:
    """Always execute four rows, including when the last group has fewer cells."""
    conditions = [measurement_settings(measurements[index], n_layers)[1] for index in indices]
    if not 1 <= len(conditions) <= 4:
        raise ValueError("A condition group must have one to four logical rows")
    padded = conditions + [conditions[-1]] * (4 - len(conditions))
    forced = forced_prefixes_for_group(indices, measurements, forced_prefixes)
    # Keep the legacy call unchanged when nothing is forced.
    extra = {} if forced is None else {"forced_prefix_token_ids": forced}
    rows = run_access_batch(conditions=padded, **common, **extra)[: len(indices)]
    parity_slots = [
        slot
        for slot, index in enumerate(indices)
        if needs_parity(measurements[index], n_layers, parity_items)
    ]
    if parity_slots:
        # Native attention with the same forced prefixes; only the attention implementation differs.
        native = run_native_access_batch_reference(batch_size=4, **common, **extra)
        for slot in parity_slots:
            rows[slot]["parity"] = compare_native_access_reference(rows[slot], native[slot])
            if not rows[slot]["parity"]["passed"]:
                raise ValueError("Scored full-access batch failed same-shape native parity")
    for row in rows:
        logits = row.pop("first_token_logits")
        row["first_logits_sha256"] = hashlib.sha256(logits.contiguous().numpy().tobytes()).hexdigest()
        row["batch_execution"]["measurement_indices"] = indices
        row["batch_execution"]["logical_rows"] = len(indices)
        row["batch_execution"]["padding_policy"] = "duplicate_last_condition"
    return rows
