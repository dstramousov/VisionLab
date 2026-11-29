"""Validated detector contract and snapshot annotations."""
from collections import Counter
import math

from pydantic import BaseModel, Field, field_validator


class DetectionRequest(BaseModel):
    """Text classes and confidence threshold for one detection pass."""

    classes: list[str] = Field(min_length=1, max_length=32)
    confidence: float = Field(default=0.25, ge=0.05, le=0.95)

    @field_validator('classes')
    @classmethod
    def clean_classes(cls, values: list[str]) -> list[str]:
        """Normalize English class names and reject empty or duplicate labels."""
        names = [value.strip().lower() for value in values]
        if any(not name or len(name) > 80 or not name.isascii() or not name.isprintable() for name in names):
            raise ValueError('Use printable English class names, 1–80 characters')
        if len(set(names)) != len(names):
            raise ValueError('Duplicate class names')
        return names


def validate_detections(items: list[dict], request: DetectionRequest) -> list[dict]:
    """Reject malformed detector output before displaying or counting boxes."""
    if not isinstance(items, list) or len(items) > 100:
        raise ValueError('Invalid detection list')
    valid = []
    for item in items:
        label, score, box = item['label'], float(item['confidence']), item['box']
        if (label not in request.classes or not math.isfinite(score) or not 0 <= score <= 1
                or len(box) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in box)
                or not (box[0] < box[2] and box[1] < box[3])):
            raise ValueError('Invalid detector box')
        if score + 1e-6 >= request.confidence:
            valid.append({'label': label, 'confidence': score, 'box': list(box)})
    return valid


def counts(items: list[dict], classes: list[str]) -> dict[str, int]:
    """Include zero counts for requested but undetected classes."""
    totals = Counter(item['label'] for item in items)
    return {label: totals[label] for label in classes}


def annotate(frame: bytes, items: list[dict]) -> bytes:
    """Draw normalized boxes on the exact submitted snapshot."""
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Invalid detector frame')
    h, w = image.shape[:2]
    for item in items:
        x1, y1, x2, y2 = [round(v * (w - 1 if i % 2 == 0 else h - 1))
                          for i, v in enumerate(item['box'])]
        color = (80, 230, 80)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{item['label']} {item['confidence']:.0%}",
                    (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode('.jpg', image)
    if not ok:
        raise ValueError('Cannot encode detector frame')
    return encoded.tobytes()
