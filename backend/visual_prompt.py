"""Bounded candidate selection for directed visual attention."""
import math
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from backend.tracking import pixel_box

MAX_CANDIDATES = 16
MAX_TRACK_START_AGE = 14.0


class Selection(BaseModel):
    """A selector may only choose a supplied candidate or abstain."""

    model_config = ConfigDict(extra='forbid', strict=True)
    state: Literal['selected', 'ambiguous', 'missing']
    candidate: int | None = Field(ge=1, le=MAX_CANDIDATES)


def parse_selection(raw: str, size: int) -> Selection:
    """Reject invalid indices and inconsistent selection results."""
    result = Selection.model_validate_json(raw)
    if result.state == 'selected':
        if result.candidate is None or result.candidate > size:
            raise ValueError('Invalid candidate index')
    elif result.candidate is not None:
        raise ValueError('Abstention cannot select a candidate')
    return result


def normalized_box(item: dict[str, Any]) -> list[int]:
    """Convert detector edges to the existing focus coordinate contract."""
    x1, y1, x2, y2 = item['box']
    return [math.floor(x1 * 1000), math.floor(y1 * 1000),
            math.ceil(x2 * 1000), math.ceil(y2 * 1000)]


def candidate_image(frame: bytes, items: list[dict[str, Any]]) -> bytes:
    """Mark candidate indices on a separate copy; never modify the source JPEG."""
    image = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Invalid source JPEG')
    height, width = image.shape[:2]
    for number, item in enumerate(items, 1):
        x, y, w, h = pixel_box(normalized_box(item), width, height)
        cv2.rectangle(image, (x, y), (x+w-1, y+h-1), (0, 220, 255), 2)
        label = str(number)
        baseline = max(18, y+18)
        cv2.rectangle(image, (x, baseline-18), (min(width-1, x+28), baseline+3), (0, 0, 0), -1)
        cv2.putText(image, label, (x+2, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 220, 255), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode('.jpg', image)
    if not ok:
        raise ValueError('Cannot encode candidate image')
    return encoded.tobytes()


def selection_prompt() -> str:
    """Read the separate experimental selection instruction."""
    path = Path(__file__).resolve().parents[1] / 'config/prompts/visual_select.txt'
    text = path.read_text(encoding='utf-8').strip()
    if not 1 <= len(text) <= 4000:
        raise ValueError('Invalid selection prompt')
    return text
