"""Bounded motion-triggered detector scheduling, independent of inference I/O."""
from dataclasses import dataclass

from pydantic import BaseModel, Field

from backend.detection import DetectorSchedule
from backend.dispatcher import EventType, VisualEvent


class RuleCommand(BaseModel):
    """Configure the single supported event rule."""

    enabled: bool
    schedule: DetectorSchedule | None = None
    quiet_seconds: float = Field(default=5.0, ge=0.2, le=60)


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

    def arm(self, schedule: DetectorSchedule, epoch: int, quiet: float, moving: bool) -> None:
        """Start a new rule session for one temporal source."""
        self.schedule, self.epoch, self.quiet_seconds = schedule, epoch, quiet
        self.moving, self.deadline, self.running = moving, None, False
        self.submitted = self.completed = 0
        self.last_sequence = -1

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
