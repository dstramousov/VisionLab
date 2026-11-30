"""Typed event delivery and conservative detector count transitions."""
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable
from uuid import uuid4


class EventType(StrEnum):
    """Events currently supported by the perception pipeline."""

    MOTION_START = 'MOTION_START'
    MOTION_END = 'MOTION_END'
    DETECTION_SNAPSHOT = 'DETECTION_SNAPSHOT'
    DETECTION_BASELINE = 'DETECTION_BASELINE'
    OBJECT_COUNT_CHANGED = 'OBJECT_COUNT_CHANGED'
    TRACKING_UPDATE = 'TRACKING_UPDATE'
    ANALYSIS_COMPLETED = 'ANALYSIS_COMPLETED'
    RULE_TRANSITION = 'RULE_TRANSITION'


@dataclass(frozen=True)
class VisualEvent:
    """An event tied to the source generation and its captured timestamp."""

    type: EventType
    source_epoch: int
    payload: dict[str, Any]
    id: str = field(default_factory=lambda: uuid4().hex)

    def packet(self) -> dict[str, Any]:
        """Return the backward-compatible journal record."""
        return {**self.payload, 'event_id': self.id, 'event_type': self.type.value,
                'source_epoch': self.source_epoch}


class EventDispatcher:
    """Publish typed events to registered consumers under the caller's lock.

    Consumers must be short and must not execute inference or publish recursively.
    Model job scheduling is deliberately handled by a separate layer.
    """

    def __init__(self, sink: Callable[[dict[str, Any]], None]) -> None:
        self._sink = sink
        self._subscribers: dict[EventType, list[Callable[[VisualEvent], None]]] = {}
        self._dispatching = False
        self.delivered = 0

    def subscribe(self, kind: EventType, consumer: Callable[[VisualEvent], None]) -> None:
        """Register a typed consumer during initialization."""
        if self._dispatching:
            raise RuntimeError('Cannot subscribe during event delivery')
        self._subscribers.setdefault(kind, []).append(consumer)

    def publish(self, event: VisualEvent) -> dict[str, Any]:
        """Deliver one event to the journal and its typed consumers."""
        if self._dispatching:
            raise RuntimeError('Recursive event dispatch is not supported')
        self._dispatching = True
        try:
            packet = event.packet()
            self._sink(packet)
            self.delivered += 1
            for consumer in self._subscribers.get(event.type, ()):
                consumer(event)
            return packet
        finally:
            self._dispatching = False


@dataclass
class CountState:
    """Consecutive independent measurements for one class."""

    confirmed: int | None = None
    candidate: int | None = None
    samples: int = 0


class CountStabilizer:
    """Confirm count changes, not physical arrivals or individual identities."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget measurements on source or detector configuration changes."""
        self.key: tuple | None = None
        self.sequence = -1
        self.states: dict[str, CountState] = {}

    def observe(self, key: tuple, sequence: int, totals: dict[str, int]) -> list[dict[str, Any]]:
        """Require three samples for a baseline/increase and five for a decrease."""
        if key != self.key:
            self.reset()
            self.key = key
        if sequence <= self.sequence:
            return []
        self.sequence = sequence
        changes = []
        for label, count in totals.items():
            state = self.states.setdefault(label, CountState())
            if count == state.confirmed:
                state.candidate, state.samples = None, 0
                continue
            if count != state.candidate:
                state.candidate, state.samples = count, 0
            state.samples += 1
            required = 5 if state.confirmed is not None and count < state.confirmed else 3
            if state.samples >= required:
                changes.append({'label': label, 'previous': state.confirmed,
                                'current': count, 'samples': state.samples})
                state.confirmed = count
                state.candidate, state.samples = None, 0
        return changes
