"""Bounded, timestamped sensor evidence for a single visual question."""
from datetime import datetime
from typing import Any

MAX_BOXES = 12
MAX_NEARBY_SECONDS = 2.0


def frame_age(current: str, observed: str) -> float | None:
    """Return elapsed capture time, rejecting invalid or future observations."""
    try:
        age = (datetime.fromisoformat(current) - datetime.fromisoformat(observed)).total_seconds()
    except (ValueError, TypeError):
        return None
    return round(age, 3) if age >= 0 else None


def bounded_boxes(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep a bounded set of highest-scored normalized object hypotheses."""
    result = []
    for item in sorted(items, key=lambda item: item['confidence'], reverse=True)[:MAX_BOXES]:
        box = {'label': item['label'], 'confidence': round(item['confidence'], 3),
               'box': [round(v, 3) for v in item['box']]}
        if 'track_id' in item:
            box['track_id'] = item['track_id']
            if 'confirmation_age_seconds' in item:
                box['confirmation_age_seconds'] = item['confirmation_age_seconds']
        result.append(box)
    return result


def detection_evidence(sample: dict[str, Any] | None, epoch: int, sequence: int,
                       stamp: str) -> dict[str, Any]:
    """Separate exact, nearby and historical detector results from missing data."""
    if sample is None or sample['epoch'] != epoch or sample['sequence'] > sequence:
        return {'state': 'unavailable'}
    age = frame_age(stamp, sample['captured'])
    if age is None:
        return {'state': 'unavailable'}
    exact = sample['sequence'] == sequence and sample['captured'] == stamp
    state = 'same_frame' if exact else 'nearby' if age <= MAX_NEARBY_SECONDS else 'historical'
    evidence = {'state': state, 'captured': sample['captured'], 'age_seconds': age,
                'counts': dict(sample['counts']), 'threshold': sample['threshold']}
    if state != 'historical':
        evidence.update(objects=sample['objects'], boxes_omitted=sample['boxes_omitted'])
    return evidence
