"""Bounded short-term memory of spatial object hypotheses, not identities."""
from dataclasses import dataclass
from typing import Any

from backend.fusion import frame_age, MAX_NEARBY_SECONDS
from backend.multitracking import overlap

MAX_OBJECTS = 100
RETENTION_SECONDS = 60.0


@dataclass
class SceneObject:
    """A session-local hypothesis associated across detector measurements."""

    id: int
    label: str
    box: list[float]
    confidence: float
    first_seen: str
    last_seen: str
    hits: int = 1
    misses: int = 0
    lost: bool = False


class SceneMemory:
    """Associate same-class boxes conservatively using spatial overlap.

    The caller serializes access. No measurements means no negative evidence.
    IDs are not biometric identities and may change after loss or occlusion.
    """

    def __init__(self) -> None:
        self.next_id = 1
        self.reset()

    def reset(self) -> None:
        """Discard source-specific observations without reusing IDs."""
        self.key: tuple | None = None
        self.sequence = -1
        self.captured = ''
        self.objects: list[SceneObject] = []

    def observe(self, key: tuple, sequence: int, stamp: str,
                items: list[dict[str, Any]]) -> None:
        """Associate one independent, successful detector measurement."""
        if key != self.key:
            self.reset()
            self.key = key
        if sequence <= self.sequence or frame_age(stamp, stamp) is None:
            return
        if self.captured and frame_age(stamp, self.captured) is None:
            return
        self.sequence, self.captured = sequence, stamp
        self.objects = [obj for obj in self.objects
                        if (frame_age(stamp, obj.last_seen) or 0) <= RETENTION_SECONDS]
        scores = sorted(((overlap(obj.box, item['box']), i, j)
                         for i, obj in enumerate(self.objects) if not obj.lost
                         for j, item in enumerate(items) if obj.label == item['label']),
                        key=lambda match: (-match[0], match[1], match[2]))
        matched_objects, matched_items = set(), set()
        for score, i, j in scores:
            if score < .25 or i in matched_objects or j in matched_items:
                continue
            obj, item = self.objects[i], items[j]
            obj.box, obj.confidence = list(item['box']), item['confidence']
            obj.last_seen, obj.misses = stamp, 0
            obj.hits += 1
            matched_objects.add(i)
            matched_items.add(j)
        for i, obj in enumerate(self.objects):
            if i not in matched_objects and not obj.lost:
                obj.misses += 1
                if obj.misses >= 5 and (frame_age(stamp, obj.last_seen) or 0) >= 2:
                    obj.lost = True
        for j, item in enumerate(items):
            if j not in matched_items:
                self.objects.append(SceneObject(self.next_id, item['label'], list(item['box']),
                                                item['confidence'], stamp, stamp))
                self.next_id += 1
        # Keep recently observed objects ahead of unmatched historical hypotheses.
        self.objects.sort(key=lambda obj: (obj.lost, obj.misses, -obj.id))
        self.objects = self.objects[:MAX_OBJECTS]

    def snapshot(self, epoch: int, stamp: str, limit: int = 12) -> dict[str, Any]:
        """Expose last-known observations, separating stale data from losses."""
        if self.key is None or self.key[0] != epoch or frame_age(stamp, self.captured) is None:
            return {'state': 'unavailable'}
        records = []
        for obj in self.objects:
            age = frame_age(stamp, obj.last_seen)
            if age is None or age > RETENTION_SECONDS:
                continue
            state = ('lost' if obj.lost else 'stale' if age > MAX_NEARBY_SECONDS
                     else 'missing' if obj.misses else 'observed' if obj.hits >= 2 else 'tentative')
            x, y = (obj.box[0] + obj.box[2]) / 2, (obj.box[1] + obj.box[3]) / 2
            records.append({'scene_id': obj.id, 'label': obj.label, 'state': state,
                            'first_seen': obj.first_seen, 'last_seen': obj.last_seen,
                            'age_seconds': age, 'last_confidence': round(obj.confidence, 3),
                            'hits': obj.hits, 'misses': obj.misses,
                            'last_position': ['left' if x < 1/3 else 'right' if x > 2/3 else 'center',
                                              'top' if y < 1/3 else 'bottom' if y > 2/3 else 'middle']})
            if state in ('observed', 'tentative'):
                records[-1]['last_box'] = [round(v, 3) for v in obj.box]
        age = frame_age(stamp, self.captured)
        return {'state': 'historical' if age > MAX_NEARBY_SECONDS else 'recent',
                'last_measurement': self.captured, 'age_seconds': age,
                'objects': records[:limit], 'objects_omitted': max(0, len(records)-limit)}
