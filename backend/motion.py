"""Independent motion sensing on a bounded grayscale image grid."""
from dataclasses import dataclass, field

import cv2
import numpy as np
from pydantic import BaseModel, Field


class MotionSettings(BaseModel):
    """Thresholds for local motion and temporal hysteresis."""

    threshold: int = Field(default=20, ge=5, le=100)
    min_area: float = Field(default=0.3, ge=0.05, le=30)
    quiet_seconds: float = Field(default=0.6, ge=0.2, le=5)


class MotionCommand(MotionSettings):
    """Explicitly enable or disable the sensor."""

    enabled: bool


@dataclass
class MotionSensor:
    """Compare consecutive samples; state belongs to one source epoch."""

    settings: MotionSettings = field(default_factory=MotionSettings)
    enabled: bool = False
    epoch: int = -1
    sequence: int = -1
    previous: np.ndarray | None = None
    sampled_at: float = -1.0
    active: bool = False
    first_hit: float | None = None
    last_hit: float | None = None
    boxes: list[list[float]] = field(default_factory=list)
    intensity: float = 0.0

    def reset(self, epoch: int = -1) -> None:
        """Forget temporal history on a discontinuity without emitting motion."""
        self.epoch = epoch
        self.sequence = -1
        self.previous = None
        self.sampled_at = -1.0
        self.active = False
        self.first_hit = self.last_hit = None
        self.boxes = []
        self.intensity = 0.0

    def sample(self, image: np.ndarray, sequence: int, epoch: int,
               now: float) -> str | None:
        """Return a start/end transition, using seconds on the source clock."""
        if not self.enabled:
            return None
        if epoch != self.epoch or now < self.sampled_at:
            self.reset(epoch)
        if self.sampled_at >= 0 and now - self.sampled_at < 0.095:
            return None
        self.sequence = sequence
        self.sampled_at = now
        h, w = image.shape[:2]
        scale = min(1.0, 320 / max(h, w))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (max(1, round(w*scale)), max(1, round(h*scale))),
                          interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        previous, self.previous = self.previous, gray
        if previous is None or previous.shape != gray.shape:
            self.boxes = []
            return None
        # Remove a uniform brightness offset before thresholding local changes.
        delta = gray.astype(np.int16) - previous.astype(np.int16)
        delta = np.abs(delta - np.median(delta))
        mask = (delta >= self.settings.threshold).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, kernel, iterations=2)
        height, width = mask.shape
        total = height * width
        self.intensity = round(100 * cv2.countNonZero(mask) / total, 2)
        self.boxes = []
        # Large global changes are not reliable evidence of local object motion.
        if self.intensity < 65:
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            for x, y, bw, bh, area in stats[1:n]:
                if area >= total * self.settings.min_area / 100:
                    self.boxes.append([x/width, y/height, (x+bw)/width, (y+bh)/height])
        if self.boxes:
            self.last_hit = now
            if self.first_hit is None:
                self.first_hit = now
            if not self.active and now - self.first_hit >= 0.09:
                self.active = True
                return 'start'
        else:
            self.first_hit = None
            if self.active and self.last_hit is not None and now-self.last_hit >= self.settings.quiet_seconds:
                self.active = False
                return 'end'
        return None

    def packet(self) -> dict:
        """Expose normalized regions and the last sampled motion score."""
        return {'enabled': self.enabled, 'active': self.active,
                'boxes': self.boxes, 'intensity': self.intensity,
                'sample_sequence': self.sequence,
                'settings': self.settings.model_dump()}
