"""Lightweight frame-to-frame tracking and detector reconciliation."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Track:
    """One session-local object hypothesis, with last detector confidence."""

    id: int
    label: str
    confidence: float
    box: list[float]
    confirmed: float
    misses: int = 0
    failures: int = 0

    def packet(self) -> dict:
        """Return a normalized box and its stable session-local identifier."""
        return {'track_id': self.id, 'label': self.label, 'confidence': self.confidence,
                'box': list(self.box), 'tracked': True}


def gray_frame(image: np.ndarray) -> np.ndarray:
    """Downscale optical-flow input independently of the displayed image."""
    height, width = image.shape[:2]
    scale = min(1.0, 480 / max(height, width))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA)
    return gray


def overlap(a: list[float], b: list[float]) -> float:
    """Compute intersection over union of normalized bounding boxes."""
    common = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - common
    return common / area if area else 0.0


def propagate(previous: np.ndarray, current: np.ndarray, boxes: list[list[float]]) -> list[list[float] | None]:
    """Estimate per-box translations using forward/backward sparse optical flow."""
    if previous.shape != current.shape:
        return [None] * len(boxes)
    if np.array_equal(previous, current):
        return [list(box) for box in boxes]
    h, w = previous.shape
    points, owners = [], []
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = (round(box[0]*w), round(box[1]*h), round(box[2]*w), round(box[3]*h))
        if x2-x1 < 5 or y2-y1 < 5:
            continue
        corners = cv2.goodFeaturesToTrack(previous[y1:y2, x1:x2], maxCorners=16,
                                          qualityLevel=.01, minDistance=4, blockSize=3)
        if corners is not None:
            points.extend(corners.reshape(-1, 2) + np.array([x1, y1]))
            owners.extend([index] * len(corners))
    result: list[list[float] | None] = [None] * len(boxes)
    if not points:
        return result
    p = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    q, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, p, None, winSize=(21, 21), maxLevel=2)
    if q is None or status is None:
        return result
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, q, None, winSize=(21, 21), maxLevel=2)
    if back is None or reverse is None:
        return result
    delta = (q-p).reshape(-1, 2)
    good = (status.ravel() == 1) & (reverse.ravel() == 1) & (np.linalg.norm((back-p).reshape(-1, 2), axis=1) < 1.5)
    good &= np.isfinite(delta).all(axis=1)
    owners = np.asarray(owners)
    for index, box in enumerate(boxes):
        offsets = delta[good & (owners == index)]
        if len(offsets) < 3:
            continue
        dx, dy = np.median(offsets, axis=0)
        moved = [box[0]+dx/w, box[1]+dy/h, box[2]+dx/w, box[3]+dy/h]
        if moved[2] <= 0 or moved[3] <= 0 or moved[0] >= 1 or moved[1] >= 1:
            continue
        clipped = [float(min(1, max(0, v))) for v in moved]
        if clipped[2]-clipped[0] >= 2/w and clipped[3]-clipped[1] >= 2/h:
            result[index] = clipped
    return result


class MultiTracker:
    """Track multiple objects between asynchronous detector results.

    The caller serializes updates and resets with the source state lock.
    """

    def __init__(self) -> None:
        self.next_id = 1
        self.reset()

    def reset(self) -> None:
        """Discard temporal state without recycling session-local identifiers."""
        self.gray: np.ndarray | None = None
        self.tracks: list[Track] = []
        self.sequence = -1
        self.fps = 0.0
        self.tick = 0.0
        self.frames = 0

    def advance(self, image: np.ndarray, sequence: int, now: float, lifetime: float) -> None:
        """Move existing boxes to the new frame and expire unconfirmed tracks."""
        current = gray_frame(image)
        if self.gray is not None and self.tracks:
            try:
                moved = propagate(self.gray, current, [track.box for track in self.tracks])
            except cv2.error:
                moved = [None] * len(self.tracks)
            for track, box in zip(self.tracks, moved):
                if box is None:
                    track.failures += 1
                else:
                    track.box, track.failures = box, 0
            self.tracks = [t for t in self.tracks if t.failures < 3 and now-t.confirmed <= lifetime]
        self.gray, self.sequence = current, sequence
        if not self.tick:
            self.tick = now
        self.frames += 1
        if now-self.tick >= 1:
            self.fps = self.frames/(now-self.tick)
            self.tick, self.frames = now, 0

    def reconcile(self, source: np.ndarray, sequence: int, items: list[dict], now: float) -> None:
        """Align detections to the current frame before class-aware association."""
        if self.gray is None or sequence > self.sequence:
            return
        boxes = [item['box'] for item in items]
        if sequence != self.sequence:
            try:
                boxes = propagate(source, self.gray, boxes)
            except cv2.error:
                return
        candidates = [(item, box) for item, box in zip(items, boxes) if box is not None]
        # Unalignable results must not erase current tracks or create stale boxes.
        if items and not candidates:
            return
        scores = sorted(((overlap(track.box, box), i, j)
                         for i, track in enumerate(self.tracks)
                         for j, (item, box) in enumerate(candidates) if track.label == item['label']), reverse=True)
        matched_tracks, matched_items = set(), set()
        for score, i, j in scores:
            if score < .2 or i in matched_tracks or j in matched_items:
                continue
            track = self.tracks[i]
            item, box = candidates[j]
            track.box, track.confidence, track.confirmed = box, item['confidence'], now
            track.misses = track.failures = 0
            matched_tracks.add(i)
            matched_items.add(j)
        for i, track in enumerate(self.tracks):
            if i not in matched_tracks:
                track.misses += 1
        self.tracks = [track for track in self.tracks if track.misses < 2]
        for j, (item, box) in enumerate(candidates):
            if j not in matched_items:
                self.tracks.append(Track(self.next_id, item['label'], item['confidence'], box, now))
                self.next_id += 1
        self.tracks = self.tracks[:100]

    def packet(self) -> list[dict]:
        """Expose only tracks whose latest optical-flow update succeeded."""
        return [track.packet() for track in self.tracks if not track.failures]
