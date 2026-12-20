"""Attention knockout."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

PREFILL_ROW_SUBSETS: tuple[str, ...] = ("all", "user_turn", "assistant_header")

ROW_GROUPS: tuple[str, ...] = ("question", "header", "decode")

ASSISTANT_HEADER_TEXT = "<|im_start|>assistant\n"


@dataclass(frozen=True)
class AccessCondition:
    """One Turn-2 image-access policy.

    ``prefill_rows`` selects which rows of the cached query append the
    controller owns; ``blocked_layer_indices`` is ``None`` for every layer.
    """

    name: str
    query_prefill_blocked: bool
    assistant_decode_blocked: bool
    prefill_rows: str = "all"
    blocked_layer_indices: tuple[int, ...] | None = None
    assistant_decode_start_step: int = 0
    generation_layer_cutoff: int | None = None
    generation_token_cutoff: int | None = None
    # (question, header, decode): first severed layer per row group, None = never severed.
    row_group_layer_starts: tuple[int | None, int | None, int | None] | None = None

    def __post_init__(self) -> None:
        if self.prefill_rows not in PREFILL_ROW_SUBSETS:
            raise ValueError(f"unknown prefill row subset {self.prefill_rows!r}")
        if self.assistant_decode_start_step < 0:
            raise ValueError("assistant_decode_start_step must be non-negative")
        if self.generation_layer_cutoff is not None and self.generation_layer_cutoff < 0:
            raise ValueError("generation_layer_cutoff must be non-negative")
        if self.generation_token_cutoff is not None and self.generation_token_cutoff < 0:
            raise ValueError("generation_token_cutoff must be non-negative")
        starts = self.row_group_layer_starts
        if starts is not None:
            if len(starts) != len(ROW_GROUPS) or any(
                v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0) for v in starts
            ):
                raise ValueError(
                    "row_group_layer_starts must give one non-negative integer or None per row group"
                )
            if all(v is None for v in starts):
                raise ValueError("row_group_layer_starts must sever at least one row group")
            if (
                self.generation_layer_cutoff is not None
                or self.generation_token_cutoff is not None
                or self.blocked_layer_indices is not None
            ):
                raise ValueError(
                    "row-group layer starts replace the layer/token cutoffs; do not combine them"
                )


@dataclass(frozen=True)
class ImageAccessSettings:
    """Question and answer settings, compiled into exact cached-forward rows.

    ``full`` explicitly disables the temporal cutoff for a layer-only sweep.
    An omitted cutoff with answer blocking enabled means zero. A prompt marker
    such as "Answer:" belongs to the header. Teacher-forced output tokens
    count toward the cutoff just like freely selected output tokens.
    """

    block_question_image_access: bool = False
    block_answer_image_access: bool = False
    answer_image_access_cutoff: int | str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.block_question_image_access, bool) or not isinstance(
            self.block_answer_image_access, bool
        ):
            raise ValueError("Image access blocking settings must be booleans")
        cutoff = self.answer_image_access_cutoff
        if not self.block_answer_image_access and cutoff is not None:
            raise ValueError("Specify cutoff only when answer image access blocking is enabled")
        if self.block_answer_image_access and cutoff is None:
            object.__setattr__(self, "answer_image_access_cutoff", 0)
        elif (
            cutoff is not None
            and cutoff != "full"
            and (isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < 0)
        ):
            raise ValueError("Answer cutoff must be nonnegative or the explicit layer-only value 'full'")

    def as_record(self) -> dict[str, bool | int | str]:
        record: dict[str, bool | int | str] = {
            "block_question_image_access": self.block_question_image_access,
            "block_answer_image_access": self.block_answer_image_access,
        }
        if self.answer_image_access_cutoff is not None:
            record["answer_image_access_cutoff"] = self.answer_image_access_cutoff
        return record


def image_access_condition(
    *,
    block_question_image_access: bool = False,
    block_answer_image_access: bool = False,
    answer_image_access_cutoff: int | str | None = None,
    blocked_layer_start: int | None = None,
) -> AccessCondition:
    """Compile settings: suffix layers OR generated-token cutoff remove edges.

    The layer suffix applies to answer header and decode rows. Question rows
    are controlled independently across all layers. A layer-only operation
    requires the explicit temporal value ``full``; omitted cutoff means zero.
    """
    settings = ImageAccessSettings(
        block_question_image_access, block_answer_image_access, answer_image_access_cutoff
    )
    if not block_answer_image_access and blocked_layer_start is not None:
        raise ValueError("Answer layer blocking requires block_answer_image_access")
    cutoff = settings.answer_image_access_cutoff
    if cutoff == "full" and blocked_layer_start is None:
        raise ValueError("A layer-only full temporal cutoff needs blocked_layer_start")
    token_cutoff = cutoff if isinstance(cutoff, int) else None
    header_blocked = token_cutoff == 0 or blocked_layer_start is not None
    subset = (
        "all"
        if block_question_image_access and header_blocked
        else "user_turn"
        if block_question_image_access
        else "assistant_header"
    )
    names = {
        (False, False): "full_access",
        (True, False): "block_question_image_access",
        (False, True): "block_answer_image_access",
        (True, True): "block_question_and_answer_image_access",
    }
    name = names[(block_question_image_access, block_answer_image_access)]
    if block_answer_image_access:
        name += f"_from_token_{cutoff}"
    if blocked_layer_start is not None:
        name += f"_or_from_layer_{blocked_layer_start}"
    return AccessCondition(
        name,
        block_question_image_access or header_blocked,
        block_answer_image_access,
        subset,
        assistant_decode_start_step=0 if token_cutoff is None else token_cutoff,
        generation_layer_cutoff=blocked_layer_start,
        generation_token_cutoff=token_cutoff,
    )


def row_group_layer_condition(
    *,
    question_from: int | None = None,
    header_from: int | None = None,
    decode_from: int | None = None,
    num_layers: int,
) -> AccessCondition:
    """Sever image edges per Turn-2 row group at layers ``k >= start``, each group on its own.

    ``question_from`` covers the Turn-2 user rows, ``header_from`` the assistant-header
    rows, ``decode_from`` every generated row from decode step 0.  ``None`` leaves the
    group untouched at every layer.  There is no token cutoff, and the header does not
    follow the decode rows as it does under ``image_access_condition``.  This is the
    row-wise generalisation of the 2026-08 prefill-side sweep (question + header rows
    at layers >= L, decode rows free) inside the cached Turn-2 runtime.
    """
    starts = (question_from, header_from, decode_from)
    for group, value in zip(ROW_GROUPS, starts, strict=True):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < num_layers
        ):
            raise ValueError(f"{group} layer start must be None or an integer in [0, num_layers)")
    if all(value is None for value in starts):
        raise ValueError("A row-group condition must sever at least one row group; use full_access otherwise")
    name = "row_groups_" + "_".join(
        f"{group[0]}{'none' if value is None else value}"
        for group, value in zip(ROW_GROUPS, starts, strict=True)
    )
    return AccessCondition(
        name,
        question_from is not None or header_from is not None,
        decode_from is not None,
        "all",
        row_group_layer_starts=starts,
    )


def _row_group_mask_plan(
    condition: AccessCondition,
    *,
    prefix_positions: tuple[int, ...],
    assistant_header_row_count: int,
    num_layers: int,
) -> tuple[dict[int, tuple[int, ...]], dict[int, int]]:
    """Per-layer rows for a row-group condition: each group is severed from its own layer start."""
    if not 0 < assistant_header_row_count < len(prefix_positions):
        raise ValueError("Assistant header must be a proper suffix of the appended prefix")
    if condition.row_group_layer_starts is None:
        raise ValueError("A row group mask requires layer starts")
    question_from, header_from, decode_from = condition.row_group_layer_starts
    for value in (question_from, header_from, decode_from):
        if value is not None and not 0 <= value < num_layers:
            raise ValueError("row-group layer starts must lie inside the model depth")
    header = prefix_positions[-assistant_header_row_count:]
    question = prefix_positions[:-assistant_header_row_count]
    prefill = {
        layer: tuple(question if question_from is not None and layer >= question_from else ())
        + tuple(header if header_from is not None and layer >= header_from else ())
        for layer in range(num_layers)
    }
    decode = {layer: 0 for layer in range(num_layers) if decode_from is not None and layer >= decode_from}
    return prefill, decode


def layer_token_mask_plan(
    condition: AccessCondition,
    *,
    prefix_positions: tuple[int, ...],
    assistant_header_row_count: int,
    num_layers: int,
) -> tuple[dict[int, tuple[int, ...]], dict[int, int]]:
    """Compile exact query rows and first masked decode step for each layer."""
    if condition.row_group_layer_starts is not None:
        return _row_group_mask_plan(
            condition,
            prefix_positions=prefix_positions,
            assistant_header_row_count=assistant_header_row_count,
            num_layers=num_layers,
        )
    layer_start = condition.generation_layer_cutoff
    if layer_start is None or not 0 <= layer_start <= num_layers:
        raise ValueError("A layer cutoff within the model depth is required")
    if not 0 < assistant_header_row_count < len(prefix_positions):
        raise ValueError("Assistant header must be a proper suffix of the appended prefix")
    header = prefix_positions[-assistant_header_row_count:]
    question = prefix_positions[:-assistant_header_row_count]
    block_question = condition.query_prefill_blocked and condition.prefill_rows in {"all", "user_turn"}
    cutoff = condition.generation_token_cutoff
    prefill = {
        layer: tuple(question if block_question else ())
        + tuple(header if layer >= layer_start or cutoff == 0 else ())
        for layer in range(num_layers)
    }
    decode = {}
    for layer in range(num_layers):
        if layer >= layer_start:
            decode[layer] = 0
        elif cutoff is not None:
            decode[layer] = cutoff
    return prefill, decode


def split_turn2_prefill_rows(
    prefix_input_ids: torch.Tensor,
    *,
    assistant_header_input_ids: torch.Tensor,
) -> int:
    """Return the number of trailing assistant-header rows in the Turn-2 prefix.

    Fail-closed: the header must be an exact token suffix of the prefix, and it
    must leave at least one user-turn row behind.
    """
    if prefix_input_ids.ndim != 2 or prefix_input_ids.shape[0] != 1:
        raise ValueError("Turn-2 prefix ids must have shape [1, length]")
    if assistant_header_input_ids.ndim != 2 or assistant_header_input_ids.shape[0] != 1:
        raise ValueError("assistant header ids must have shape [1, length]")
    header = assistant_header_input_ids.to(device=prefix_input_ids.device, dtype=prefix_input_ids.dtype)
    header_length = int(header.shape[1])
    prefix_length = int(prefix_input_ids.shape[1])
    if header_length < 1 or header_length >= prefix_length:
        raise ValueError(
            f"assistant header length {header_length} is not a proper suffix of a {prefix_length}-token prefix"
        )
    if not torch.equal(prefix_input_ids[:, -header_length:], header):
        raise ValueError("the Turn-2 prefix does not end with the assistant generation header")
    return header_length


def select_prefill_rows(
    prefix_positions: Sequence[int],
    *,
    subset: str,
    assistant_header_row_count: int,
) -> tuple[int, ...]:
    """Absolute positions the controller owns for one row subset."""
    positions = tuple(int(value) for value in prefix_positions)
    header = int(assistant_header_row_count)
    if header < 1 or header >= len(positions):
        raise ValueError(
            f"assistant header row count {header} is not a proper suffix of {len(positions)} prefill rows"
        )
    if subset == "all":
        return positions
    if subset == "user_turn":
        return positions[:-header]
    if subset == "assistant_header":
        return positions[-header:]
    raise ValueError(f"unknown prefill row subset {subset!r}")
