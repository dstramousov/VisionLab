"""Model-specific generation defaults and conservative repetition detection."""
from pydantic import BaseModel, Field


class GenerationProfile(BaseModel):
    """Bounded generation settings for one model."""

    max_tokens: int = Field(default=2048, ge=128, le=4096)
    temperature: float = Field(default=0.4, ge=0, le=2)
    prompt: str = Field(min_length=1, max_length=4000)
    repeat_penalty: float = Field(default=1.1, ge=1, le=2)
    repeat_last_n: int = Field(default=128, ge=0, le=1024)


def default_profile(model_id: str) -> GenerationProfile:
    """Return defaults without overriding a previously saved profile."""
    if model_id == 'qwen':
        return GenerationProfile(prompt='Описывай только наблюдаемые детали кадра. Отвечай по-русски. Не выдумывай события.', repeat_penalty=1.0)
    return GenerationProfile(max_tokens=256, temperature=0.2,
                             prompt='Describe only visible facts. Do not speculate.')


def repeated_suffix(text: str) -> bool:
    """Detect a long exact repeated suffix, not ordinary repeated words."""
    tail = text[-768:]
    for size in range(4, min(128, len(tail) // 4) + 1):
        unit = tail[-size:]
        count = max(4, (80 + size - 1) // size)
        if unit.strip() and tail.endswith(unit * count):
            return True
    return False
