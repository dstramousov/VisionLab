"""Conservative classification of completed, unchanged-scene reports."""
import re
from dataclasses import asdict, dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.generation import PROMPT_DIR

# Require every sentence to be an unambiguous no-change statement.
_NO_CHANGE = re.compile(
    r'(?:'
    r'(?:(?:никаких|визуальных|видимых) )?изменений'
    r'(?: (?:между (?:предыдущим и текущим|текущим и предыдущим) кадрами|в кадре|в сцене))?'
    r' не (?:обнаружено|наблюдается|видно|замечено|произошло)'
    r'|(?:кадр|сцена|изображение) (?:остал(?:ся|ась|ось) )?'
    r'(?:идентичен|идентична|идентично|не изменился|не изменилась|не изменилось|без изменений)'
    r'(?: предыдущ(?:ему|ей))?'
    r'|кадры идентичны|(?:никаких )?изменений нет|нет (?:видимых )?изменений'
    r'|(?:видимих |візуальних )?змін не (?:виявлено|помічено|спостерігається)|кадр ідентичний|змін немає'
    r'|no (?:visible |visual )?changes(?: (?:were |are )?(?:detected|observed|visible|found))?'
    r'|(?:the )?(?:frame|image|scene) (?:is |remains )?(?:unchanged|identical)(?: to the previous (?:frame|image))?'
    r')', re.IGNORECASE,
)


def unchanged_report(answer: str) -> bool:
    """Return True only if all report sentences explicitly say nothing changed.

    Ambiguous, mixed, empty, and unrecognized responses remain visible.
    """
    if '?' in answer:
        return False
    normalized = ' '.join(answer.casefold().replace('ё', 'е').split())
    sentences = [part.strip() for part in re.split(r'[.!?]+', normalized) if part.strip()]
    # A qualified restatement is safe only alongside an explicit no-change claim.
    return (any(_NO_CHANGE.fullmatch(part) for part in sentences)
            and all(_NO_CHANGE.fullmatch(part) or part == 'кадр практически идентичен'
                    for part in sentences))


class PeriodicReport(BaseModel):
    """Strict Qwen result for a baseline or a two-frame comparison."""

    model_config = ConfigDict(extra='forbid', strict=True)
    changed: bool
    description: str = Field(max_length=600)

    @model_validator(mode='after')
    def validate_description(self) -> 'PeriodicReport':
        """Reject contradictory or empty changed reports."""
        if self.changed != bool(self.description.strip()):
            raise ValueError('changed must agree with presence of description')
        return self


def periodic_prompt() -> str:
    """Read the dedicated periodic-analysis instruction."""
    text = (PROMPT_DIR / 'periodic_scene.txt').read_text(encoding='utf-8').strip()
    if not 1 <= len(text) <= 4000:
        raise ValueError('Invalid periodic scene prompt')
    return text


@dataclass
class PeriodicStats:
    """Process-lifetime counters for scheduled periodic analysis only."""

    checked: int = 0
    skipped: int = 0
    submitted: int = 0
    completed: int = 0
    suppressed: int = 0
    published: int = 0
    invalid: int = 0
    comparison_errors: int = 0

    def packet(self) -> dict[str, int | float]:
        """Return counters and avoided-call percentage among scheduled checks."""
        return {**asdict(self), 'saved_percent': round(100 * self.skipped / self.checked, 2)
                if self.checked else 0.0}
