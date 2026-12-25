"""In-memory structured telemetry sink for non-blocking audit and monitoring."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time


@dataclass(frozen=True)
class TelemetryEvent:
    """Single structured telemetry record."""

    timestamp: float
    event_type: str
    payload: dict[str, object]


class InMemoryTelemetrySink:
    """Bounded in-memory telemetry buffer supporting non-blocking writes."""

    def __init__(self, max_events: int = 5000) -> None:
        self._events: deque[TelemetryEvent] = deque(maxlen=max_events)

    def record(self, event_type: str, payload: dict[str, object]) -> None:
        self._events.append(
            TelemetryEvent(
                timestamp=time.time(),
                event_type=event_type,
                payload=dict(payload),
            )
        )

    @property
    def events(self) -> list[TelemetryEvent]:
        return list(self._events)

    def count_by_type(self, event_type: str) -> int:
        return sum(1 for e in self._events if e.event_type == event_type)
