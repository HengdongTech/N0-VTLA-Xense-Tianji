"""Physical-time tactile ring buffer & explicit sensor-ID routing for online inference.

Implements P0-5 requirements cleanly without hardware or ZMQ dependencies:
- Explicit sensor-ID mapping from ZMQ wire keys to canonical model views (never positional zip).
- Ring buffer keyed by ``(session_id, episode_id, sensor_id)`` using capture timestamps / frame IDs.
- Strict same-episode, past-only history lookup targeting ``prev_delta_s=0.1`` (~100 ms).
- Deterministic handling of out-of-order frames, sensor drops, duplicate frames, episode resets,
  and session reconnects, with telemetry for actual ``dt`` and fallback rates.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Sequence


CANONICAL_WIRE_TO_SENSOR_ID: dict[str, str] = {
    "observation/left_wrist_left_tactile": "left_wrist_left_tactile",
    "observation/left_wrist_right_tactile": "left_wrist_right_tactile",
    "observation/right_wrist_left_tactile": "right_wrist_left_tactile",
    "observation/right_wrist_right_tactile": "right_wrist_right_tactile",
}

LEGACY_TWO_VIEW_WIRE_ALIASES: dict[str, str] = {
    "observation/left_tactile": "left_wrist_left_tactile",
    "observation/right_tactile": "left_wrist_right_tactile",
}


def map_tactile_wire_keys_by_id(
    msg: dict[str, Any],
    expected_views: Sequence[str],
    *,
    allow_legacy_two_view_aliases: bool = True,
) -> dict[str, str]:
    """Map wire tactile keys to configured model view IDs explicitly by sensor name.

    Returns ``{model_view_name: wire_key}`` without using positional ``zip`` so omitting or
    reordering sensors never causes view-ID cross-assignment.
    """
    expected_set = set(expected_views)
    mapped: dict[str, str] = {}
    for wire_key in msg:
        if not isinstance(wire_key, str):
            continue
        bare = wire_key[len("observation/") :] if wire_key.startswith("observation/") else wire_key
        if bare not in expected_set and not bare.endswith("_tactile"):
            continue
        candidate: str | None = None
        if wire_key in CANONICAL_WIRE_TO_SENSOR_ID:
            candidate = CANONICAL_WIRE_TO_SENSOR_ID[wire_key]
        elif bare in expected_set:
            candidate = bare
        elif allow_legacy_two_view_aliases and wire_key in LEGACY_TWO_VIEW_WIRE_ALIASES:
            candidate = LEGACY_TWO_VIEW_WIRE_ALIASES[wire_key]
            if candidate not in expected_set:
                raise KeyError(f"Alias {wire_key!r} requires an explicit left-wrist sensor")
        if candidate is None:
            raise KeyError(
                f"Unrecognized tactile wire key {wire_key!r}; expected one corresponding to {list(expected_views)}."
            )
        if candidate not in expected_set:
            continue
        if candidate in mapped:
            raise ValueError(
                f"Conflicting tactile wire keys both map to sensor {candidate!r}: {mapped[candidate]!r} and {wire_key!r}"
            )
        mapped[candidate] = wire_key
    return mapped


@dataclasses.dataclass(frozen=True)
class TactileFrameRecord:
    session_id: str
    episode_id: str | int
    sensor_id: str
    capture_timestamp: float
    frame_id: int
    image: Any
    valid: bool = True


@dataclasses.dataclass(frozen=True)
class HistoryLookupResult:
    record: TactileFrameRecord
    actual_dt_s: float
    dt_error_s: float
    used_fallback: bool
    fallback_reason: str | None


class TactileRingBuffer:
    """Episode-scoped physical-time ring buffer for Sparsh ``[curr, prev]`` & baseline queries."""

    def __init__(
        self,
        *,
        prev_delta_s: float = 0.1,
        max_dt_error_s: float = 0.08,
        max_frames_per_sensor: int = 256,
    ) -> None:
        if prev_delta_s < 0:
            raise ValueError(f"prev_delta_s must be non-negative, got {prev_delta_s}")
        if max_dt_error_s < 0:
            raise ValueError(f"max_dt_error_s must be non-negative, got {max_dt_error_s}")
        self.prev_delta_s = float(prev_delta_s)
        self.max_dt_error_s = float(max_dt_error_s)
        self.max_frames_per_sensor = int(max_frames_per_sensor)

        self._session_id: str | None = None
        self._episode_id: str | int | None = None
        self._buffers: dict[str, list[TactileFrameRecord]] = {}
        self._baselines: dict[str, TactileFrameRecord] = {}
        self._seen_keys: dict[str, set[tuple[int, float]]] = {}

        self._query_count = 0
        self._fallback_count = 0
        self._drop_count = 0
        self._duplicate_count = 0
        self._out_of_order_count = 0
        self._dt_values: list[float] = []
        self._dt_errors: list[float] = []

    def reset(self, *, session_id: str, episode_id: str | int) -> None:
        self._session_id = session_id
        self._episode_id = episode_id
        self._buffers.clear()
        self._baselines.clear()
        self._seen_keys.clear()
        self._query_count = self._fallback_count = self._drop_count = 0
        self._duplicate_count = self._out_of_order_count = 0
        self._dt_values.clear()
        self._dt_errors.clear()

    def push(self, record: TactileFrameRecord) -> bool:
        """Insert a tactile observation into the ring buffer. Returns False if duplicate."""
        if not math.isfinite(record.capture_timestamp):
            raise ValueError(f"Non-finite capture_timestamp={record.capture_timestamp!r}")
        if self._session_id is None and self._episode_id is None:
            self.reset(session_id=record.session_id, episode_id=record.episode_id)
        elif record.session_id != self._session_id or record.episode_id != self._episode_id:
            # Explicit cross-session/cross-episode boundary: auto-reset cleanly or fail?
            # Resetting automatically prevents stale cross-episode leakage while handling reconnects.
            self.reset(session_id=record.session_id, episode_id=record.episode_id)

        dedup_key = (int(record.frame_id), float(record.capture_timestamp))
        seen = self._seen_keys.setdefault(record.sensor_id, set())
        if dedup_key in seen:
            self._duplicate_count += 1
            return False
        seen.add(dedup_key)

        if not record.valid:
            self._drop_count += 1
            return True

        buf = self._buffers.setdefault(record.sensor_id, [])
        if buf and (record.capture_timestamp, record.frame_id) < (buf[-1].capture_timestamp, buf[-1].frame_id):
            self._out_of_order_count += 1
        buf.append(record)
        buf.sort(key=lambda r: (r.capture_timestamp, r.frame_id))
        if len(buf) > self.max_frames_per_sensor:
            for old in buf[:-self.max_frames_per_sensor]:
                seen.discard((old.frame_id, old.capture_timestamp))
            del buf[:-self.max_frames_per_sensor]

        if record.sensor_id not in self._baselines:
            self._baselines[record.sensor_id] = buf[0]
        elif (record.capture_timestamp, record.frame_id) < (
            self._baselines[record.sensor_id].capture_timestamp,
            self._baselines[record.sensor_id].frame_id,
        ):
            self._baselines[record.sensor_id] = record
        return True

    def get_baseline(self, sensor_id: str) -> TactileFrameRecord | None:
        return self._baselines.get(sensor_id)

    def query_history(
        self,
        *,
        session_id: str,
        episode_id: str | int,
        sensor_id: str,
        current_timestamp: float,
        current_frame_id: int | None = None,
        fallback_current_record: TactileFrameRecord | None = None,
    ) -> HistoryLookupResult:
        """Return best valid PAST frame targeting ``current_timestamp - prev_delta_s``.

        Tie-break rule: on equal distance to target timestamp, select the EARLIER frame
        (smaller ``capture_timestamp``, then smaller ``frame_id``).
        """
        if session_id != self._session_id or episode_id != self._episode_id:
            if fallback_current_record is None:
                raise KeyError(
                    f"Active episode mismatch: query=({session_id}, {episode_id}) vs "
                    f"buffer=({self._session_id}, {self._episode_id})"
                )
            self._query_count += 1
            self._fallback_count += 1
            return HistoryLookupResult(
                record=fallback_current_record,
                actual_dt_s=0.0,
                dt_error_s=self.prev_delta_s,
                used_fallback=True,
                fallback_reason="episode_mismatch",
            )

        self._query_count += 1
        buf = self._buffers.get(sensor_id, [])
        candidates = [
            r
            for r in buf
            if r.valid
            and r.capture_timestamp <= current_timestamp + 1e-12
            and (current_frame_id is None or r.frame_id <= current_frame_id)
        ]

        if not candidates:
            if fallback_current_record is None:
                raise KeyError(f"No valid past tactile frames for sensor={sensor_id!r}")
            self._fallback_count += 1
            return HistoryLookupResult(
                record=fallback_current_record,
                actual_dt_s=0.0,
                dt_error_s=self.prev_delta_s,
                used_fallback=True,
                fallback_reason="no_past_frames",
            )

        target_ts = float(current_timestamp) - self.prev_delta_s
        # Tie-breaker: (abs error to target, capture_timestamp, frame_id) -> deterministic earlier frame.
        best = min(
            candidates,
            key=lambda r: (abs(r.capture_timestamp - target_ts), r.capture_timestamp, r.frame_id),
        )
        actual_dt = float(current_timestamp) - float(best.capture_timestamp)
        dt_err = abs(actual_dt - self.prev_delta_s)
        self._dt_values.append(actual_dt)
        self._dt_errors.append(dt_err)

        baseline = self._baselines.get(sensor_id)
        elapsed_since_start = (
            float(current_timestamp) - float(baseline.capture_timestamp)
            if baseline is not None
            else 0.0
        )

        used_fallback = False
        fallback_reason: str | None = None
        if elapsed_since_start + 1e-9 < self.prev_delta_s:
            # Normal episode-start clamp to earliest frame (matches Teacher training convention).
            used_fallback = False
            fallback_reason = "episode_start_clamp"
        elif dt_err > self.max_dt_error_s:
            used_fallback = True
            fallback_reason = "dt_tolerance_exceeded"
            self._fallback_count += 1

        return HistoryLookupResult(
            record=best,
            actual_dt_s=actual_dt,
            dt_error_s=dt_err,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )

    def telemetry(self) -> dict[str, Any]:
        n = len(self._dt_values)
        return {
            "session_id": self._session_id,
            "episode_id": self._episode_id,
            "queries": self._query_count,
            "fallbacks": self._fallback_count,
            "fallback_rate": (self._fallback_count / self._query_count) if self._query_count > 0 else 0.0,
            "drops_recorded": self._drop_count,
            "duplicates_ignored": self._duplicate_count,
            "out_of_order_count": self._out_of_order_count,
            "mean_dt_s": (sum(self._dt_values) / n) if n > 0 else None,
            "max_abs_dt_error_s": max(self._dt_errors) if self._dt_errors else None,
        }
