"""Strict scene descriptions and independent sensor comparison."""
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from backend.generation import PROMPT_DIR


class SceneReport(BaseModel):
    """Model observations only; detector measurements are supplied by Python."""

    model_config = ConfigDict(extra='forbid', strict=True)
    visual_counts: dict[str, StrictInt | None] = Field(max_length=32)
    description: str = Field(min_length=1, max_length=280)
    uncertainty: str = Field(max_length=180)


def structured_prompt(comparison: bool) -> str:
    """Load the dedicated instruction without the dialogue prompt or history."""
    name = 'compare_scene.txt' if comparison else 'event_scene.txt'
    text = (PROMPT_DIR / name).read_text(encoding='utf-8').strip()
    if not 1 <= len(text) <= 4000:
        raise ValueError('Invalid structured prompt')
    return text


def validate_report(raw: str, detector_counts: dict[str, int]) -> dict[str, Any]:
    """Validate model output and compute discrepancies from independent evidence."""
    report = SceneReport.model_validate_json(raw)
    if set(report.visual_counts) != set(detector_counts):
        raise ValueError('Model must report exactly the requested classes')
    if any(n is not None and not 0 <= n <= 100 for n in report.visual_counts.values()):
        raise ValueError('Invalid visual count')
    differences = {label: n - detector_counts[label] if n is not None else None
                   for label, n in report.visual_counts.items()}
    agreement = (False if any(n not in (0, None) for n in differences.values()) else
                 None if any(n is None for n in differences.values()) else True)
    return {**report.model_dump(), 'detector_counts': dict(detector_counts),
            'differences': differences, 'agreement': agreement}


def report_text(report: dict[str, Any]) -> str:
    """Render a compact validated report without asking a model to do arithmetic."""
    rows = []
    for label, detected in report['detector_counts'].items():
        visual = report['visual_counts'][label]
        difference = report['differences'][label]
        rows.append(f'{label}: Qwen {visual if visual is not None else "неясно"}, '
                    f'YOLOE {detected}, разница {difference:+d}' if difference is not None else
                    f'{label}: Qwen неясно, YOLOE {detected}')
    verdict = {True: 'Количество совпадает.', False: 'Есть расхождения.',
               None: 'Недостаточно данных для сравнения.'}[report['agreement']]
    return '\n'.join([*rows, verdict, report['description'],
                      *([f"Неопределённость: {report['uncertainty']}"] if report['uncertainty'] else [])])


@dataclass(frozen=True)
class SceneJob:
    """A bounded automatic job containing the exact accepted detector frame."""

    epoch: int
    session: int
    frame: bytes
    stamp: str
    sequence: int
    queued_at: float
    detector: dict[str, Any]
