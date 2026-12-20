"""Phase attention."""

from __future__ import annotations

import math
import types
from collections import defaultdict
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Generator, Protocol

import torch
from torch import nn

from vlm_image_dependence.generation.cached_session import (
    CachedSessionInvariantError,
    StageBForwardEvent,
    StageBForwardPhase,
)


@dataclass(frozen=True)
class PhaseAttentionSufficientStatistics:
    """Pre-intervention attention and structural edge totals for one phase."""

    forward_layer_rows: int
    eligible_query_rows: int
    eligible_attention_observations: int
    eligible_edge_count: int
    selected_edge_count: int
    eligible_attention_mass: float
    removed_attention_mass: float


def blocked_layer_summary(audit: dict[str, Any]) -> dict[str, Any]:
    """Expose the same layer counts for a single continuation and a batch row."""
    return {
        "planned_blocked_layer_indices": audit["planned_blocked_layer_indices"],
        "planned_blocked_layer_count": audit["planned_blocked_layer_count"],
        "blocked_layer_indices": audit["blocked_layer_indices"],
        "blocked_layer_count": audit["blocked_layer_count"],
    }


class DelayedDemandPhaseController:
    """Own the current top-level Stage-B event and aggregate layer evidence."""

    def __init__(
        self,
        *,
        query_prefill_blocked: bool,
        assistant_decode_blocked: bool,
        query_prefill_absolute_positions: Sequence[int],
        image_key_indices: Sequence[int],
        expected_num_layers: int,
        blocked_layer_indices: Sequence[int] | None = None,
        blocked_query_absolute_positions: Sequence[int] | None = None,
        assistant_decode_start_step: int = 0,
        prefill_rows_by_layer: dict[int, tuple[int, ...]] | None = None,
        decode_start_steps_by_layer: dict[int, int] | None = None,
    ) -> None:
        if int(expected_num_layers) < 1:
            raise CachedSessionInvariantError("expected_num_layers must be positive")
        if assistant_decode_start_step < 0:
            raise CachedSessionInvariantError("assistant_decode_start_step must be non-negative")
        self.assistant_decode_start_step = int(assistant_decode_start_step)
        query_positions = tuple(int(value) for value in query_prefill_absolute_positions)
        image_positions = tuple(int(value) for value in image_key_indices)
        if not query_positions or len(set(query_positions)) != len(query_positions):
            raise CachedSessionInvariantError("query-prefill absolute positions must be non-empty and unique")
        if not image_positions or len(set(image_positions)) != len(image_positions):
            raise CachedSessionInvariantError("image-key positions must be non-empty and unique")
        if min(query_positions) < 0 or min(image_positions) < 0:
            raise CachedSessionInvariantError("absolute query/image positions must be non-negative")

        # The rows the policy actually removes, which may be a proper subset of
        # the rows the controller *observes*.  Keeping the eligible set at every
        # Turn-2 query row is what lets a run attest "the rows outside the target
        # kept their image edges" rather than merely never looking at them.
        # ``None`` reproduces the frozen behaviour: block every observed row.
        if blocked_query_absolute_positions is None:
            blocked_query_positions = query_positions
        else:
            blocked_query_positions = tuple(int(value) for value in blocked_query_absolute_positions)
            if len(set(blocked_query_positions)) != len(blocked_query_positions):
                raise CachedSessionInvariantError("blocked query-prefill positions must be unique")
            if not blocked_query_positions:
                raise CachedSessionInvariantError(
                    "blocked query-prefill positions must be non-empty when given; pass None to block every observed row"
                )
            if not set(blocked_query_positions).issubset(query_positions):
                raise CachedSessionInvariantError(
                    "blocked query-prefill positions must be a subset of the observed query rows"
                )

        if blocked_layer_indices is None:
            blocked_layers = tuple(range(int(expected_num_layers)))
        else:
            blocked_layers = tuple(sorted({int(value) for value in blocked_layer_indices}))
            if len(blocked_layers) != len(tuple(blocked_layer_indices)):
                raise CachedSessionInvariantError("blocked layer indices must be unique")
            if not blocked_layers:
                raise CachedSessionInvariantError(
                    "blocked layer indices must be non-empty when given; pass None to block every layer"
                )
            if blocked_layers[0] < 0 or blocked_layers[-1] >= int(expected_num_layers):
                raise CachedSessionInvariantError(
                    f"blocked layer indices {blocked_layers} fall outside the frozen model"
                )

        self.query_prefill_blocked = bool(query_prefill_blocked)
        self.assistant_decode_blocked = bool(assistant_decode_blocked)
        self.query_prefill_absolute_positions = query_positions
        self.blocked_query_absolute_positions = tuple(
            position for position in query_positions if position in set(blocked_query_positions)
        )
        self.image_key_indices = image_positions
        self.expected_num_layers = int(expected_num_layers)
        self.current_event: StageBForwardEvent | None = None
        self._blocked_layer_set = set(blocked_layers)
        self._blocked_query_position_set = set(blocked_query_positions)
        if (prefill_rows_by_layer is None) != (decode_start_steps_by_layer is None):
            raise CachedSessionInvariantError(
                "Layer-specific prefill and decode schedules must be provided together"
            )
        self.prefill_rows_by_layer = prefill_rows_by_layer
        self.decode_start_steps_by_layer = decode_start_steps_by_layer
        if prefill_rows_by_layer is not None:
            if set(prefill_rows_by_layer) != set(range(self.expected_num_layers)):
                raise CachedSessionInvariantError("Prefill schedule must cover every layer")
            for positions in prefill_rows_by_layer.values():
                if len(set(positions)) != len(positions) or not set(positions).issubset(query_positions):
                    raise CachedSessionInvariantError("Layer prefill rows must be unique observed positions")
            for layer, step in (decode_start_steps_by_layer or {}).items():
                if not 0 <= layer < self.expected_num_layers or not isinstance(step, int) or step < 0:
                    raise CachedSessionInvariantError("Invalid layer-specific decode start")
        self._selected_query_rows_by_layer: dict[tuple[str, int], set[int]] = defaultdict(set)
        self._selected_query_rows_by_phase: dict[str, set[int]] = defaultdict(set)
        self._seen_layers_by_event: dict[tuple[str, int], set[int]] = defaultdict(set)
        self._cell_totals: dict[tuple[str, int], dict[str, float | int]] = {
            (phase.value, layer_index): {
                "forward_layer_rows": 0,
                "eligible_query_rows": 0,
                "eligible_attention_observations": 0,
                "eligible_edge_count": 0,
                "selected_edge_count": 0,
                # What this cell would remove if its layer were blocked.  Derived
                # from the targeted rows, so it is the yardstick a row-restricted
                # policy is checked against instead of the eligible count.
                "blockable_edge_count": 0,
            }
            for phase in (
                StageBForwardPhase.CACHED_QUERY_APPEND,
                StageBForwardPhase.ASSISTANT_DECODE,
            )
            for layer_index in range(int(expected_num_layers))
        }
        self._eligible_mass_by_cell: dict[tuple[str, int], torch.Tensor | None] = dict.fromkeys(
            self._cell_totals
        )
        self._removed_mass_by_cell: dict[tuple[str, int], torch.Tensor | None] = dict.fromkeys(
            self._cell_totals
        )

    @property
    def any_intervention(self) -> bool:
        return self.query_prefill_blocked or self.assistant_decode_blocked

    @property
    def blocks_every_observed_row(self) -> bool:
        """Whether the policy targets every Turn-2 query row it observes."""
        return len(self.blocked_query_absolute_positions) == len(self.query_prefill_absolute_positions)

    def observe_forward(self, event: StageBForwardEvent) -> None:
        """Set the event before its top-level Qwen forward enters text layers."""
        if event.phase not in {
            StageBForwardPhase.CACHED_QUERY_APPEND,
            StageBForwardPhase.ASSISTANT_DECODE,
        }:
            raise CachedSessionInvariantError(f"unsupported production Stage-B phase: {event.phase.value}")
        if event.stage_b_local_step == 0 and event.phase is not StageBForwardPhase.CACHED_QUERY_APPEND:
            raise CachedSessionInvariantError("Stage-B local step zero must be the cached query append")
        if event.stage_b_local_step > 0 and event.phase is not StageBForwardPhase.ASSISTANT_DECODE:
            raise CachedSessionInvariantError("positive Stage-B local steps must be assistant decode")
        self.current_event = event

    def _phase_blocked(self, phase: StageBForwardPhase) -> bool:
        if phase is StageBForwardPhase.CACHED_QUERY_APPEND:
            return self.query_prefill_blocked
        if phase is StageBForwardPhase.ASSISTANT_DECODE:
            return self.assistant_decode_blocked
        raise CachedSessionInvariantError(f"unexpected phase {phase.value}")

    def _edge_blocked(self, phase: StageBForwardPhase, layer_index: int) -> bool:
        """Blocking is the conjunction of the phase policy and the layer set."""
        if self.prefill_rows_by_layer is not None:
            if phase is StageBForwardPhase.CACHED_QUERY_APPEND:
                return bool(self.prefill_rows_by_layer[layer_index])
            start = (self.decode_start_steps_by_layer or {}).get(layer_index)
            return (
                start is not None
                and self.current_event is not None
                and self.current_event.stage_b_local_step >= start
            )
        time_allowed = (
            phase is StageBForwardPhase.CACHED_QUERY_APPEND
            or self.current_event is not None
            and self.current_event.stage_b_local_step >= self.assistant_decode_start_step
        )
        return self._phase_blocked(phase) and int(layer_index) in self._blocked_layer_set and time_allowed

    def build_masks(
        self,
        *,
        layer_index: int,
        cache_position: torch.Tensor | None,
        batch_size: int,
        query_length: int,
        key_value_length: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, StageBForwardPhase]:
        """Return eligible and selected absolute query-to-image edge masks."""
        event = self.current_event
        if event is None:
            raise CachedSessionInvariantError(
                "attention layer ran before a Stage-B forward event was observed"
            )
        if not 0 <= int(layer_index) < self.expected_num_layers:
            raise CachedSessionInvariantError(f"layer index {layer_index} is outside the frozen model")
        if int(batch_size) != 1:
            raise CachedSessionInvariantError("production phase masking requires batch size one")
        if not isinstance(cache_position, torch.Tensor) or cache_position.ndim != 1:
            raise CachedSessionInvariantError("Qwen attention did not expose rank-1 cache_position")
        event_key = (event.phase.value, int(event.stage_b_local_step))
        seen_layers = self._seen_layers_by_event[event_key]
        if int(layer_index) in seen_layers:
            raise CachedSessionInvariantError(
                f"layer {layer_index} ran more than once for Stage-B event {event_key}"
            )
        if not seen_layers:
            observed_rows = tuple(int(value) for value in cache_position.detach().cpu().tolist())
            if observed_rows != event.cache_positions:
                raise CachedSessionInvariantError(
                    f"attention cache_position differs from Stage-B event: {observed_rows} vs {event.cache_positions}"
                )
        absolute_rows = event.cache_positions
        if len(absolute_rows) != int(query_length):
            raise CachedSessionInvariantError(
                "attention query length differs from absolute cache_position length"
            )
        expected_key_value_length = event.cache_length_before + int(query_length)
        if int(key_value_length) != expected_key_value_length:
            raise CachedSessionInvariantError(
                "attention key/value length differs from the cache event: "
                f"expected {expected_key_value_length}, observed {key_value_length}"
            )
        seen_layers.add(int(layer_index))

        valid_image_keys = [
            position for position in self.image_key_indices if 0 <= position < int(key_value_length)
        ]
        if len(valid_image_keys) != len(self.image_key_indices):
            raise CachedSessionInvariantError(
                "one or more frozen image keys are absent from the Stage-B cache"
            )

        if event.phase is StageBForwardPhase.CACHED_QUERY_APPEND:
            eligible_absolute_rows = set(self.query_prefill_absolute_positions)
            local_query_rows = [
                local_index
                for local_index, absolute_position in enumerate(absolute_rows)
                if absolute_position in eligible_absolute_rows
            ]
            if len(local_query_rows) != len(self.query_prefill_absolute_positions):
                raise CachedSessionInvariantError(
                    "cached query append does not contain every frozen Stage-B user/prefix row"
                )
            targeted_positions = (
                set(self.prefill_rows_by_layer[layer_index])
                if self.prefill_rows_by_layer is not None
                else self._blocked_query_position_set
            )
            local_blocked_rows = [
                local_index
                for local_index, absolute_position in enumerate(absolute_rows)
                if absolute_position in targeted_positions
            ]
            if len(local_blocked_rows) != len(targeted_positions):
                raise CachedSessionInvariantError(
                    "cached query append does not contain every targeted Stage-B row"
                )
            blocked_absolute_rows = [absolute_rows[local_index] for local_index in local_blocked_rows]
        elif event.phase is StageBForwardPhase.ASSISTANT_DECODE:
            if int(query_length) != 1:
                raise CachedSessionInvariantError("assistant decode must use exactly one query row")
            local_query_rows = [0]
            local_blocked_rows = [0]
            blocked_absolute_rows = [absolute_rows[0]]
        else:  # pragma: no cover - guarded in observe_forward
            raise CachedSessionInvariantError(f"unsupported phase {event.phase.value}")

        eligible = torch.zeros(
            (1, 1, int(query_length), int(key_value_length)),
            dtype=torch.bool,
            device=device,
        )
        query_tensor = torch.tensor(local_query_rows, dtype=torch.long, device=device)
        image_tensor = torch.tensor(valid_image_keys, dtype=torch.long, device=device)
        eligible[0, 0, query_tensor[:, None], image_tensor[None, :]] = True
        selected = torch.zeros_like(eligible)
        if self._edge_blocked(event.phase, int(layer_index)):
            blocked_tensor = torch.tensor(local_blocked_rows, dtype=torch.long, device=device)
            selected[0, 0, blocked_tensor[:, None], image_tensor[None, :]] = True
            self._selected_query_rows_by_phase[event.phase.value].update(
                int(value) for value in blocked_absolute_rows
            )
            self._selected_query_rows_by_layer[(event.phase.value, layer_index)].update(blocked_absolute_rows)
        return eligible, selected, event.phase

    def record(
        self,
        *,
        layer_index: int,
        phase: StageBForwardPhase,
        pre_attention_weights: torch.Tensor,
        eligible_mask: torch.Tensor,
        selected_mask: torch.Tensor,
    ) -> None:
        """Accumulate head-expanded attention mass and edge counts."""
        if not 0 <= int(layer_index) < self.expected_num_layers:
            raise CachedSessionInvariantError(f"layer index {layer_index} is outside the frozen model")
        if pre_attention_weights.ndim != 4 or eligible_mask.shape[1] != 1:
            raise CachedSessionInvariantError("unexpected attention/mask rank in production phase recorder")
        if pre_attention_weights.shape[0] != 1 or pre_attention_weights.shape[2:] != eligible_mask.shape[2:]:
            raise CachedSessionInvariantError(
                "attention weights and phase mask disagree on batch/query/key axes"
            )
        if selected_mask.shape != eligible_mask.shape:
            raise CachedSessionInvariantError("selected and eligible phase masks differ in shape")

        n_heads = int(pre_attention_weights.shape[1])
        expanded_eligible = eligible_mask.expand(-1, n_heads, -1, -1)
        expanded_selected = selected_mask.expand(-1, n_heads, -1, -1)
        detached = pre_attention_weights.detach().to(dtype=torch.float32)
        cell = (phase.value, int(layer_index))
        totals = self._cell_totals[cell]
        eligible_query_rows = (
            len(self.query_prefill_absolute_positions)
            if phase is StageBForwardPhase.CACHED_QUERY_APPEND
            else 1
        )
        blocked_query_rows = (
            len(self.blocked_query_absolute_positions)
            if phase is StageBForwardPhase.CACHED_QUERY_APPEND
            else 1
        )
        if phase is StageBForwardPhase.CACHED_QUERY_APPEND and self.prefill_rows_by_layer is not None:
            blocked_query_rows = len(self.prefill_rows_by_layer[layer_index])
        eligible_edges = eligible_query_rows * len(self.image_key_indices) * n_heads
        blockable_edges = blocked_query_rows * len(self.image_key_indices) * n_heads
        selected_edges = blockable_edges if self._edge_blocked(phase, int(layer_index)) else 0
        totals["forward_layer_rows"] = int(totals["forward_layer_rows"]) + 1
        totals["eligible_query_rows"] = int(totals["eligible_query_rows"]) + eligible_query_rows
        totals["eligible_attention_observations"] = (
            int(totals["eligible_attention_observations"]) + eligible_query_rows * n_heads
        )
        totals["eligible_edge_count"] = int(totals["eligible_edge_count"]) + eligible_edges
        totals["blockable_edge_count"] = int(totals["blockable_edge_count"]) + blockable_edges
        totals["selected_edge_count"] = int(totals["selected_edge_count"]) + selected_edges
        eligible_mass = (detached * expanded_eligible).sum()
        removed_mass = (detached * expanded_selected).sum()
        previous_eligible = self._eligible_mass_by_cell[cell]
        previous_removed = self._removed_mass_by_cell[cell]
        self._eligible_mass_by_cell[cell] = (
            eligible_mass if previous_eligible is None else previous_eligible + eligible_mass
        )
        self._removed_mass_by_cell[cell] = (
            removed_mass if previous_removed is None else previous_removed + removed_mass
        )

    def finalize(self, trace: Sequence[StageBForwardEvent]) -> dict[str, Any]:
        """Validate complete layer coverage and serialize phase evidence."""
        if not trace:
            raise CachedSessionInvariantError("Stage-B trace is empty")
        expected_event_keys = {(event.phase.value, int(event.stage_b_local_step)) for event in trace}
        if set(self._seen_layers_by_event) != expected_event_keys:
            raise CachedSessionInvariantError(
                "attention event coverage differs from continuation trace: "
                f"observed={sorted(self._seen_layers_by_event)}, expected={sorted(expected_event_keys)}"
            )
        expected_layers = set(range(self.expected_num_layers))
        incomplete = {
            key: sorted(expected_layers.difference(layers))
            for key, layers in self._seen_layers_by_event.items()
            if layers != expected_layers
        }
        if incomplete:
            raise CachedSessionInvariantError(f"phase attention missed model layers: {incomplete}")

        query_event_count = sum(event.phase is StageBForwardPhase.CACHED_QUERY_APPEND for event in trace)
        decode_event_count = sum(event.phase is StageBForwardPhase.ASSISTANT_DECODE for event in trace)
        if query_event_count != 1:
            raise CachedSessionInvariantError(
                f"expected one cached query append, observed {query_event_count}"
            )

        serialized: dict[str, Any] = {
            "query_prefill_blocked": self.query_prefill_blocked,
            "assistant_decode_blocked": self.assistant_decode_blocked,
            "query_prefill_absolute_positions": list(self.query_prefill_absolute_positions),
            "blocked_query_absolute_positions": list(self.blocked_query_absolute_positions),
            "blocks_every_observed_row": self.blocks_every_observed_row,
            "image_key_indices": list(self.image_key_indices),
            "expected_num_layers": self.expected_num_layers,
            "query_prefill_event_count": query_event_count,
            "assistant_decode_event_count": decode_event_count,
            "prefill_rows_by_layer": self.prefill_rows_by_layer,
            "decode_start_steps_by_layer": self.decode_start_steps_by_layer,
            "phases": {},
        }
        # Count each layer once across both phases. EOS or a token budget may
        # end a continuation before a scheduled decode mask selects any edges.
        planned_layers: set[int] = set()
        blocked_layers: set[int] = set()
        for phase in (
            StageBForwardPhase.CACHED_QUERY_APPEND,
            StageBForwardPhase.ASSISTANT_DECODE,
        ):
            phase_events = (
                query_event_count if phase is StageBForwardPhase.CACHED_QUERY_APPEND else decode_event_count
            )
            phase_planned: set[int] = set()
            phase_blocked: set[int] = set()
            per_layer: dict[str, dict[str, Any]] = {}
            aggregate = dict.fromkeys(
                (
                    "forward_layer_rows",
                    "eligible_query_rows",
                    "eligible_attention_observations",
                    "eligible_edge_count",
                    "blockable_edge_count",
                    "selected_edge_count",
                ),
                0,
            )
            eligible_mass_total = 0.0
            removed_mass_total = 0.0
            phase_expected_selected = 0
            for layer_index in range(self.expected_num_layers):
                cell = (phase.value, layer_index)
                raw = self._cell_totals[cell]
                eligible_mass_tensor = self._eligible_mass_by_cell[cell]
                removed_mass_tensor = self._removed_mass_by_cell[cell]
                layer_eligible_mass = (
                    0.0 if eligible_mass_tensor is None else float(eligible_mass_tensor.detach().cpu().item())
                )
                layer_removed_mass = (
                    0.0 if removed_mass_tensor is None else float(removed_mass_tensor.detach().cpu().item())
                )
                layer_blocked = self._phase_blocked(phase) and layer_index in self._blocked_layer_set
                if self.prefill_rows_by_layer is not None:
                    layer_blocked = (
                        bool(self.prefill_rows_by_layer[layer_index])
                        if phase is StageBForwardPhase.CACHED_QUERY_APPEND
                        else layer_index in (self.decode_start_steps_by_layer or {})
                    )
                layer_eligible_edges = int(raw["eligible_edge_count"])
                layer_blockable_edges = int(raw["blockable_edge_count"])
                layer_selected_edges = int(raw["selected_edge_count"])

                # Every layer must have run once per phase event, so an unblocked
                # layer proves absence of leakage rather than absence of coverage.
                if int(raw["forward_layer_rows"]) != phase_events:
                    raise CachedSessionInvariantError(
                        f"{phase.value} layer {layer_index} ran {int(raw['forward_layer_rows'])} times, expected {phase_events}"
                    )
                scheduled_events = (
                    phase_events
                    if phase is StageBForwardPhase.CACHED_QUERY_APPEND
                    else sum(
                        event.phase is phase and event.stage_b_local_step >= self.assistant_decode_start_step
                        for event in trace
                    )
                )
                if self.prefill_rows_by_layer is not None:
                    start = (self.decode_start_steps_by_layer or {}).get(layer_index)
                    scheduled_events = (
                        phase_events
                        if phase is StageBForwardPhase.CACHED_QUERY_APPEND
                        else sum(
                            event.phase is phase and start is not None and event.stage_b_local_step >= start
                            for event in trace
                        )
                    )
                expected_selected = (
                    layer_blockable_edges * scheduled_events // phase_events if phase_events else 0
                )
                phase_expected_selected += expected_selected if layer_blocked else 0
                if layer_blocked and layer_selected_edges != expected_selected:
                    raise CachedSessionInvariantError(
                        f"{phase.value} layer {layer_index} did not select every targeted image edge"
                    )
                if not layer_blocked and layer_selected_edges != 0:
                    raise CachedSessionInvariantError(
                        f"{phase.value} layer {layer_index} selected edges despite an allowed policy"
                    )
                if not layer_blocked and layer_removed_mass != 0.0:
                    raise CachedSessionInvariantError(
                        f"{phase.value} layer {layer_index} removed attention mass despite an allowed policy"
                    )
                # With every observed row targeted the two masses must agree
                # exactly.  With a row-restricted policy the removed mass is the
                # part of the eligible mass that the targeted rows own, so only
                # the upper bound is an invariant -- the untargeted rows keep
                # whatever is left, which is the point of the row split.  A row
                # restriction only ever applies to the query append; decode
                # observes one row and blocks it, so it stays exact either way.
                every_row = (
                    len(self.prefill_rows_by_layer[layer_index]) == len(self.query_prefill_absolute_positions)
                    if self.prefill_rows_by_layer is not None
                    else self.blocks_every_observed_row
                )
                exact_mass_expected = (
                    every_row or phase is StageBForwardPhase.ASSISTANT_DECODE
                ) and scheduled_events == phase_events
                if layer_blocked and exact_mass_expected:
                    if not math.isclose(layer_removed_mass, layer_eligible_mass, rel_tol=1e-6, abs_tol=1e-6):
                        raise CachedSessionInvariantError(
                            f"{phase.value} layer {layer_index} removed-mass attestation is inconsistent"
                        )
                elif layer_blocked and layer_removed_mass > layer_eligible_mass * (1.0 + 1e-6) + 1e-6:
                    raise CachedSessionInvariantError(
                        f"{phase.value} layer {layer_index} removed more mass than the rows it observes could hold"
                    )

                for key in aggregate:
                    aggregate[key] = int(aggregate[key]) + int(raw[key])
                eligible_mass_total += layer_eligible_mass
                removed_mass_total += layer_removed_mass
                if layer_blocked:
                    phase_planned.add(layer_index)
                if layer_selected_edges > 0:
                    phase_blocked.add(layer_index)
                per_layer[str(layer_index)] = {
                    "planned_blocked": layer_blocked,
                    "blocked": layer_selected_edges > 0,
                    "selected_query_absolute_rows": sorted(
                        self._selected_query_rows_by_layer.get(cell, set())
                    ),
                    "forward_layer_rows": int(raw["forward_layer_rows"]),
                    "eligible_edge_count": layer_eligible_edges,
                    "blockable_edge_count": layer_blockable_edges,
                    "selected_edge_count": layer_selected_edges,
                    "eligible_attention_mass": layer_eligible_mass,
                    "removed_attention_mass": layer_removed_mass,
                }

            stats = PhaseAttentionSufficientStatistics(
                forward_layer_rows=int(aggregate["forward_layer_rows"]),
                eligible_query_rows=int(aggregate["eligible_query_rows"]),
                eligible_attention_observations=int(aggregate["eligible_attention_observations"]),
                eligible_edge_count=int(aggregate["eligible_edge_count"]),
                selected_edge_count=int(aggregate["selected_edge_count"]),
                eligible_attention_mass=eligible_mass_total,
                removed_attention_mass=removed_mass_total,
            )
            expected_layer_rows = phase_events * self.expected_num_layers
            if stats.forward_layer_rows != expected_layer_rows:
                raise CachedSessionInvariantError(
                    f"{phase.value} layer-row count {stats.forward_layer_rows} != {expected_layer_rows}"
                )
            expected_selected_edges = phase_expected_selected
            if stats.selected_edge_count != expected_selected_edges:
                raise CachedSessionInvariantError(
                    f"{phase.value} selected {stats.selected_edge_count} edges, expected {expected_selected_edges}"
                )
            planned_layers.update(phase_planned)
            blocked_layers.update(phase_blocked)
            # The rows the run *actually* removed edges from, read back off the
            # masks rather than off the policy.  Empty for an allowed phase, which
            # is what makes "the untargeted rows were left alone" checkable.
            selected_rows = sorted(self._selected_query_rows_by_phase.get(phase.value, set()))
            serialized["phases"][phase.value] = {
                **asdict(stats),
                "planned_blocked": bool(phase_planned),
                "planned_blocked_layer_count": len(phase_planned),
                "blocked": bool(phase_blocked),
                "blocked_layer_count": len(phase_blocked),
                "blockable_edge_count": int(aggregate["blockable_edge_count"]),
                "expected_forward_layer_rows": expected_layer_rows,
                "selected_query_absolute_rows": selected_rows,
                "per_layer": per_layer,
            }
        serialized.update(
            planned_blocked_layer_indices=sorted(planned_layers),
            planned_blocked_layer_count=len(planned_layers),
            blocked_layer_indices=sorted(blocked_layers),
            blocked_layer_count=len(blocked_layers),
            blocks_every_layer=blocked_layers == expected_layers,
        )
        return serialized


class BatchedPhaseController:
    """Independent policies for equal-length branches of one cached prompt.

    Finished rows stay in the tensor batch but never enter a later audit.
    """

    def __init__(self, controllers: Sequence[DelayedDemandPhaseController]) -> None:
        if not controllers or len({id(c) for c in controllers}) != len(controllers):
            raise CachedSessionInvariantError("batch requires distinct, nonempty controllers")
        self.controllers = tuple(controllers)
        self.expected_num_layers = controllers[0].expected_num_layers
        if any(c.expected_num_layers != self.expected_num_layers for c in controllers):
            raise CachedSessionInvariantError("batched controllers must use the same model")
        self.active = tuple(True for _ in controllers)
        self.traces: list[list[StageBForwardEvent]] = [[] for _ in controllers]
        self.current_event: StageBForwardEvent | None = None

    def observe_forward(self, event: StageBForwardEvent, active: Sequence[bool]) -> None:
        if len(active) != len(self.controllers) or not any(active):
            raise CachedSessionInvariantError(
                "batch activity must match controllers and contain an active row"
            )
        if any(now and not before for now, before in zip(active, self.active, strict=True)):
            raise CachedSessionInvariantError("a completed batch row cannot become active again")
        self.active = tuple(active)
        self.current_event = event
        for index, (controller, enabled) in enumerate(zip(self.controllers, self.active, strict=True)):
            if enabled:
                controller.observe_forward(event)
                self.traces[index].append(event)

    def _edge_blocked(self, phase: StageBForwardPhase, layer_index: int) -> bool:
        return any(
            c._edge_blocked(phase, layer_index)
            for c, enabled in zip(self.controllers, self.active, strict=True)
            if enabled
        )

    def build_masks(
        self,
        *,
        layer_index: int,
        cache_position: torch.Tensor | None,
        batch_size: int,
        query_length: int,
        key_value_length: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, StageBForwardPhase]:
        if batch_size != len(self.controllers) or self.current_event is None:
            raise CachedSessionInvariantError("attention batch differs from the observed condition batch")
        eligible_rows, selected_rows = [], []
        for controller, enabled in zip(self.controllers, self.active, strict=True):
            if enabled:
                eligible, selected, phase = controller.build_masks(
                    layer_index=layer_index,
                    cache_position=cache_position,
                    batch_size=1,
                    query_length=query_length,
                    key_value_length=key_value_length,
                    device=device,
                )
                if phase is not self.current_event.phase:
                    raise CachedSessionInvariantError("batch row phase mismatch")
            else:
                eligible = torch.zeros(
                    (1, 1, query_length, key_value_length), dtype=torch.bool, device=device
                )
                selected = torch.zeros_like(eligible)
            eligible_rows.append(eligible)
            selected_rows.append(selected)
        return torch.cat(eligible_rows), torch.cat(selected_rows), self.current_event.phase

    def record(
        self,
        *,
        layer_index: int,
        phase: StageBForwardPhase,
        pre_attention_weights: torch.Tensor,
        eligible_mask: torch.Tensor,
        selected_mask: torch.Tensor,
    ) -> None:
        if pre_attention_weights.shape[0] != len(self.controllers):
            raise CachedSessionInvariantError("recorded attention has the wrong batch size")
        for index, (controller, enabled) in enumerate(zip(self.controllers, self.active, strict=True)):
            if enabled:
                controller.record(
                    layer_index=layer_index,
                    phase=phase,
                    pre_attention_weights=pre_attention_weights[index : index + 1],
                    eligible_mask=eligible_mask[index : index + 1],
                    selected_mask=selected_mask[index : index + 1],
                )

    def finalize(self) -> list[dict[str, Any]]:
        return [
            controller.finalize(trace)
            for controller, trace in zip(self.controllers, self.traces, strict=True)
        ]


class _QwenAttention(Protocol):
    q_proj: nn.Linear
    k_proj: nn.Linear
    v_proj: nn.Linear
    o_proj: nn.Linear
    head_dim: int
    num_heads: int
    num_key_value_groups: int
    layer_idx: int
    rope_scaling: dict[str, Any]
    attention_dropout: float
    training: bool


class _PhaseSelectiveAttentionPatch:
    """Transformers-4.52.3 Qwen eager attention with a phase-specific mask."""

    def __init__(
        self, *, layer_index: int, controller: DelayedDemandPhaseController | BatchedPhaseController
    ) -> None:
        self.layer_index = int(layer_index)
        self.controller = controller
        self.original_forward: Any = None
        try:
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (  # noqa: PLC0415
                apply_multimodal_rotary_pos_emb,
                repeat_kv,
            )
        except Exception as error:  # pragma: no cover - import is environment-specific
            raise CachedSessionInvariantError(
                "Qwen phase masking requires Transformers Qwen2.5-VL support"
            ) from error
        self._apply_multimodal_rotary_pos_emb = apply_multimodal_rotary_pos_emb
        self._repeat_kv = repeat_kv

    def install(self, attention: nn.Module) -> None:
        if self.original_forward is not None:
            raise CachedSessionInvariantError("phase attention patch was installed twice")
        self.original_forward = attention.forward
        patch = self

        def wrapped_forward(
            module_self: _QwenAttention,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_value: Any | None = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: torch.LongTensor | None = None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None, Any | None]:
            del position_ids, use_cache
            batch_size, query_length, _ = hidden_states.size()
            query_states = module_self.q_proj(hidden_states)
            key_states = module_self.k_proj(hidden_states)
            value_states = module_self.v_proj(hidden_states)
            query_states = query_states.view(batch_size, query_length, -1, module_self.head_dim).transpose(
                1, 2
            )
            key_states = key_states.view(batch_size, query_length, -1, module_self.head_dim).transpose(1, 2)
            value_states = value_states.view(batch_size, query_length, -1, module_self.head_dim).transpose(
                1, 2
            )
            if position_embeddings is None:
                raise CachedSessionInvariantError("Qwen phase masking requires position_embeddings")
            cos, sin = position_embeddings
            query_states, key_states = patch._apply_multimodal_rotary_pos_emb(
                query_states,
                key_states,
                cos,
                sin,
                module_self.rope_scaling["mrope_section"],
            )
            if past_key_value is None:
                raise CachedSessionInvariantError("production Stage-B attention unexpectedly lacks a cache")
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(
                key_states,
                value_states,
                module_self.layer_idx,
                cache_kwargs,
            )
            key_states = patch._repeat_kv(key_states, module_self.num_key_value_groups)
            value_states = patch._repeat_kv(value_states, module_self.num_key_value_groups)
            logits = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(module_self.head_dim)
            key_value_length = int(key_states.shape[-2])
            if attention_mask is not None:
                logits = logits + attention_mask[:, :, :, :key_value_length]
            if query_states.dtype == torch.float16:
                logits = torch.where(torch.isinf(logits), torch.zeros_like(logits), logits)
            pre_attention = nn.functional.softmax(
                logits,
                dim=-1,
                dtype=torch.float32,
            ).to(query_states.dtype)
            eligible, selected, phase = patch.controller.build_masks(
                layer_index=patch.layer_index,
                cache_position=cache_position,
                batch_size=batch_size,
                query_length=query_length,
                key_value_length=key_value_length,
                device=logits.device,
            )
            patch.controller.record(
                layer_index=patch.layer_index,
                phase=phase,
                pre_attention_weights=pre_attention,
                eligible_mask=eligible,
                selected_mask=selected,
            )
            final_attention = pre_attention
            if patch.controller._edge_blocked(phase, patch.layer_index):
                masked_logits = logits.masked_fill(selected, torch.finfo(logits.dtype).min)
                final_attention = nn.functional.softmax(
                    masked_logits,
                    dim=-1,
                    dtype=torch.float32,
                ).to(query_states.dtype)
            final_attention = nn.functional.dropout(
                final_attention,
                p=module_self.attention_dropout,
                training=module_self.training,
            )
            attention_output = torch.matmul(final_attention, value_states)
            expected_shape = (
                batch_size,
                module_self.num_heads,
                query_length,
                module_self.head_dim,
            )
            if attention_output.size() != expected_shape:
                raise CachedSessionInvariantError(
                    f"Qwen phase attention output {tuple(attention_output.size())} != {expected_shape}"
                )
            attention_output = attention_output.transpose(1, 2).contiguous()
            attention_output = attention_output.reshape(batch_size, query_length, -1)
            attention_output = module_self.o_proj(attention_output)
            returned_attention = final_attention if output_attentions else None
            return attention_output, returned_attention, past_key_value

        attention.forward = types.MethodType(wrapped_forward, attention)

    def remove(self, attention: nn.Module) -> None:
        if self.original_forward is not None:
            attention.forward = self.original_forward
            self.original_forward = None


class _Qwen2PhaseAttentionPatch(_PhaseSelectiveAttentionPatch):
    """Native Qwen2 eager math and two-value return used by InternVL3."""

    def install(self, attention: Any) -> None:
        from transformers.models.qwen2.modeling_qwen2 import (
            apply_rotary_pos_emb,
            repeat_kv,
        )

        if self.original_forward is not None:
            raise CachedSessionInvariantError("phase attention patch was installed twice")
        if attention.config._attn_implementation != "eager" or attention.config.use_sliding_window:
            raise CachedSessionInvariantError(
                "Qwen2 phase masking requires audited eager full-context attention"
            )
        self.original_forward = attention.forward
        patch = self

        def wrapped_forward(
            module_self: Any,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            past_key_value: Any | None = None,
            cache_position: torch.LongTensor | None = None,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, module_self.head_dim)
            query = module_self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key = module_self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value = module_self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            query, key = apply_rotary_pos_emb(query, key, cos, sin)
            if past_key_value is None:
                raise CachedSessionInvariantError("Cached Qwen2 attention unexpectedly lacks a cache")
            key, value = past_key_value.update(
                key, value, module_self.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
            )
            key = repeat_kv(key, module_self.num_key_value_groups)
            value = repeat_kv(value, module_self.num_key_value_groups)
            logits = torch.matmul(query, key.transpose(2, 3)) * module_self.scaling
            if attention_mask is not None:
                logits = logits + attention_mask[:, :, :, : key.shape[-2]]
            before = nn.functional.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
            eligible, selected, phase = patch.controller.build_masks(
                layer_index=patch.layer_index,
                cache_position=cache_position,
                batch_size=int(input_shape[0]),
                query_length=int(input_shape[1]),
                key_value_length=int(key.shape[-2]),
                device=logits.device,
            )
            patch.controller.record(
                layer_index=patch.layer_index,
                phase=phase,
                pre_attention_weights=before,
                eligible_mask=eligible,
                selected_mask=selected,
            )
            weights = before
            if patch.controller._edge_blocked(phase, patch.layer_index):
                weights = nn.functional.softmax(
                    logits.masked_fill(selected, torch.finfo(logits.dtype).min), dim=-1, dtype=torch.float32
                ).to(query.dtype)
            weights = nn.functional.dropout(
                weights, p=module_self.attention_dropout, training=module_self.training
            )
            output = torch.matmul(weights, value).transpose(1, 2).contiguous()
            output = output.reshape(*input_shape, -1).contiguous()
            return module_self.o_proj(output), weights

        attention.forward = types.MethodType(wrapped_forward, attention)


def _qwen_text_layers(model: nn.Module) -> list[nn.Module]:
    for path in ("model.language_model", "language_model.model", "language_model", "model"):
        candidate: nn.Module | None = model
        for part in path.split("."):
            candidate = getattr(candidate, part, None)
        layers = getattr(candidate, "layers", None)
        if isinstance(layers, (nn.ModuleList, list, tuple)):
            return list(layers)
    raise CachedSessionInvariantError("unsupported Qwen layer structure for delayed-demand production")


def _layer_attention(layer: nn.Module) -> nn.Module:
    for name in ("self_attn", "attn", "attention", "self_attention", "mha"):
        candidate = getattr(layer, name, None)
        if isinstance(candidate, nn.Module):
            return candidate
    raise CachedSessionInvariantError("a frozen Qwen layer has no self-attention module")


@contextmanager
def install_phase_attention_intervention(
    *,
    model: nn.Module,
    controller: DelayedDemandPhaseController | BatchedPhaseController,
) -> Generator[None]:
    """Install all-layer phase patches and restore every original forward."""
    layers = _qwen_text_layers(model)
    if len(layers) != controller.expected_num_layers:
        raise CachedSessionInvariantError(
            f"model exposes {len(layers)} text layers, expected {controller.expected_num_layers}"
        )
    installed: list[tuple[nn.Module, _PhaseSelectiveAttentionPatch]] = []
    try:
        for layer_index, layer in enumerate(layers):
            attention = _layer_attention(layer)
            patch_type = (
                _Qwen2PhaseAttentionPatch
                if getattr(getattr(attention, "config", None), "model_type", None) == "qwen2"
                else _PhaseSelectiveAttentionPatch
            )
            patch = patch_type(
                layer_index=layer_index,
                controller=controller,
            )
            patch.install(attention)
            installed.append((attention, patch))
        if len(installed) != controller.expected_num_layers:
            raise CachedSessionInvariantError("not every Qwen layer received the production phase patch")
        yield
    finally:
        for attention, patch in reversed(installed):
            patch.remove(attention)
