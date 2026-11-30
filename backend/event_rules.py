"""Bounded motion-triggered detector scheduling, independent of inference I/O."""
from dataclasses import dataclass, field
from datetime import datetime

from pydantic import BaseModel, Field

from backend.detection import DetectorSchedule
from backend.dispatcher import EventType, VisualEvent


class RuleCommand(BaseModel):
    """Configure the single supported event rule."""

    enabled: bool
    schedule: DetectorSchedule | None = None
    quiet_seconds: float = Field(default=5.0, ge=0.2, le=60)
    analyze_changes: bool = False
    analysis_cooldown: float = Field(default=15.0, ge=5, le=120)


@dataclass
class DetectionSample:
    """Keep one accepted automatic result independently of the live overlay."""

    captured: str
    sequence: int
    counts: dict[str, int]
    confirmed: dict[str, int]

    def packet(self) -> dict:
        """Expose the captured frame timestamp and its wall-clock age."""
        try:
            age = max(0.0, (datetime.now().astimezone() -
                            datetime.fromisoformat(self.captured)).total_seconds())
        except (ValueError, TypeError):
            age = None
        return {'captured': self.captured, 'sequence': self.sequence,
                'counts': dict(self.counts), 'confirmed': dict(self.confirmed),
                'age_seconds': round(age, 1) if age is not None else None}


@dataclass
class DetectionCycle:
    """Bounded aggregate for one contiguous motion-triggered sampling window."""

    number: int
    submitted: int = 0
    completed: int = 0
    failed: int = 0
    last: DetectionSample | None = None
    minimum: dict[str, int] = field(default_factory=dict)
    maximum: dict[str, int] = field(default_factory=dict)

    def record(self, sample: DetectionSample) -> None:
        """Accumulate accepted measurements, including valid zero counts."""
        self.completed += 1
        self.last = sample
        for label, count in sample.counts.items():
            self.minimum[label] = min(self.minimum.get(label, count), count)
            self.maximum[label] = max(self.maximum.get(label, count), count)

    def packet(self) -> dict:
        """Summarize the cycle without borrowing a result from an older cycle."""
        return {'number': self.number, 'submitted': self.submitted,
                'completed': self.completed, 'failed': self.failed,
                'unaccepted': max(0, self.submitted - self.completed - self.failed),
                'last': self.last.packet() if self.last else None,
                'minimum': dict(self.minimum), 'maximum': dict(self.maximum)}


@dataclass
class MotionRule:
    """Coalesce motion into one active window and one pending sampling slot."""

    schedule: DetectorSchedule | None = None
    epoch: int = -1
    quiet_seconds: float = 5.0
    moving: bool = False
    deadline: float | None = None
    running: bool = False
    submitted: int = 0
    completed: int = 0
    last_sequence: int = -1
    failed: int = 0
    last_sample: DetectionSample | None = None
    cycle: DetectionCycle | None = None
    cycle_number: int = 0

    def arm(self, schedule: DetectorSchedule, epoch: int, quiet: float, moving: bool) -> None:
        """Start a new rule session for one temporal source."""
        self.schedule, self.epoch, self.quiet_seconds = schedule, epoch, quiet
        self.moving, self.deadline, self.running = moving, None, False
        self.submitted = self.completed = self.failed = 0
        self.last_sequence = -1
        self.last_sample = None
        self.cycle = None
        self.cycle_number = 0

    def begin_cycle(self) -> None:
        """Open a new aggregate only when sampling actually starts."""
        self.cycle_number += 1
        self.cycle = DetectionCycle(self.cycle_number)
        self.running = True

    def record_submission(self, sequence: int) -> None:
        """Count only jobs owned by the current automatic cycle."""
        self.submitted += 1
        self.last_sequence = sequence
        if self.cycle is not None:
            self.cycle.submitted += 1

    def record_result(self, captured: str, sequence: int, totals: dict[str, int],
                      confirmed: dict[str, int]) -> None:
        """Retain a valid result and its associated confirmation snapshot."""
        sample = DetectionSample(captured, sequence, dict(totals), dict(confirmed))
        self.completed += 1
        self.last_sample = sample
        if self.cycle is not None:
            self.cycle.record(sample)

    def record_failure(self) -> None:
        """Count a failed inference separately from a valid zero result."""
        self.failed += 1
        if self.cycle is not None:
            self.cycle.failed += 1

    def disarm(self) -> None:
        """Forget all pending automatic work."""
        self.schedule = None
        self.moving = self.running = False
        self.deadline = None

    def consume(self, event: VisualEvent, now: float) -> None:
        """Update intent only; never run inference or publish recursively."""
        if self.schedule is None or event.source_epoch != self.epoch:
            return
        if event.type == EventType.MOTION_START:
            self.moving, self.deadline = True, None
        elif event.type == EventType.MOTION_END:
            self.moving, self.deadline = False, now + self.quiet_seconds

    def wanted(self, now: float) -> bool:
        """Return whether the event window still requires detection."""
        return self.schedule is not None and (self.moving or (
            self.deadline is not None and now < self.deadline))
