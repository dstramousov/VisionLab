"""Independent frozen search results, separate from background detector state."""
from dataclasses import dataclass
import re
from typing import Any

from backend.commands import WORDS
from backend.detection import DetectionRequest, counts


def timed_search(text: str) -> bool:
    """Recognize explicit numeric durations that this release cannot execute."""
    normalized = text.casefold()
    return bool(re.search(r'\b(?:найди|отыщи|ищи|шукай|знайди|выдели|обозначь|следи|find|locate|search|look for|track|highlight)\b', normalized)
                and re.search(r'\b\d+\s*(?:сек(?:унд[ыу]?|ундами)?|мин(?:ут[ыу]?|уты)?|час(?:а|ов)?|секунд[иу]?|хвилин[уи]?|годин[уи]?|seconds?|minutes?|hours?)\b', normalized))


def snapshot_request(labels: list[str], confidence: float) -> DetectionRequest:
    """Build a temporary detector request without modifying persistent classes."""
    classes = list(dict.fromkeys(WORDS.get(label, label) for label in labels))
    return DetectionRequest(classes=classes, confidence=confidence)


@dataclass
class SearchController:
    """Own one immutable source snapshot and a monotonic invalidation token.

    The caller serializes access with the Lab state lock.
    """

    revision: int = 0
    result: dict[str, Any] | None = None
    frame: bytes | None = None
    diagnostic: dict[str, Any] | None = None

    def clear(self) -> None:
        """Invalidate previous results and outstanding requests."""
        self.revision += 1
        self.result = None
        self.frame = None
        self.diagnostic = None

    def begin(self, request: DetectionRequest, stamp: str) -> int:
        """Reserve a new independent result revision."""
        self.clear()
        self.diagnostic = {'mode': 'snapshot', 'state': 'running', 'captured': stamp,
                           'classes': request.classes, 'confidence': request.confidence}
        return self.revision

    def publish(self, request: DetectionRequest, frame: bytes, stamp: str,
                items: list[dict[str, Any]], elapsed: float, device: str) -> None:
        """Publish only validated detector coordinates on their original JPEG."""
        self.frame = frame
        self.result = {'revision': self.revision, 'captured': stamp,
                       'detections': items, 'counts': counts(items, request.classes),
                       'seconds': round(elapsed, 2), 'confidence': request.confidence,
                       'device': device, 'snapshot_search': True}
