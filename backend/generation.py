"""Model-specific generation defaults and conservative repetition detection."""
from pathlib import Path

from pydantic import BaseModel, Field


PROMPT_DIR = Path(__file__).resolve().parents[1] / 'config' / 'prompts'


def model_prompt(model_id: str) -> str:
    """Read the configured instruction for a supported scene model.

    Args:
        model_id: Registered scene model identifier.

    Returns:
        Validated UTF-8 instruction text.

    Raises:
        ValueError: If the model or prompt file is invalid.
    """
    names = {'qwen': 'qwen.txt', 'smol500': 'smolvlm.txt', 'smol22': 'smolvlm.txt'}
    if model_id not in names:
        raise ValueError(f'Unknown scene model: {model_id}')
    path = PROMPT_DIR / names[model_id]
    try:
        prompt = path.read_text(encoding='utf-8').strip()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f'Cannot read prompt: {path}') from exc
    if not 1 <= len(prompt) <= 4000:
        raise ValueError(f'Prompt must contain 1–4000 characters: {path}')
    return prompt


class GenerationProfile(BaseModel):
    """Bounded generation settings for one model."""

    max_tokens: int = Field(default=512, ge=128, le=4096)
    temperature: float = Field(default=0.4, ge=0, le=2)
    prompt: str = Field(min_length=1, max_length=4000)
    repeat_penalty: float = Field(default=1.1, ge=1, le=2)
    repeat_last_n: int = Field(default=128, ge=0, le=1024)
    thinking: bool = False


def default_profile(model_id: str) -> GenerationProfile:
    """Return defaults without overriding a previously saved profile."""
    if model_id == 'qwen':
        return GenerationProfile(prompt=model_prompt(model_id), repeat_penalty=1.0)
    return GenerationProfile(max_tokens=128 if model_id == 'smol500' else 256, temperature=0.2,
                             prompt=model_prompt(model_id))


def migrate_generation_defaults(model_id: str, values: dict) -> dict:
    """Upgrade untouched legacy defaults while preserving custom profiles.

    Args:
        model_id: Scene model identifier.
        values: Previously saved generation settings.

    Returns:
        A copy with the new Thinking setting and any updated default limit.
    """
    result = dict(values)
    if 'thinking' in result:
        return result
    legacy = {
        'qwen': (2048, 0.4, 1.0, 128),
        'smol500': (256, 0.2, 1.1, 128),
    }
    fields = ('max_tokens', 'temperature', 'repeat_penalty', 'repeat_last_n')
    if model_id in legacy and tuple(result.get(key) for key in fields) == legacy[model_id]:
        result['max_tokens'] = default_profile(model_id).max_tokens
    result['thinking'] = False
    return result


def repeated_suffix(text: str) -> bool:
    """Detect a long exact repeated suffix, not ordinary repeated words."""
    tail = text[-768:]
    for size in range(4, min(128, len(tail) // 4) + 1):
        unit = tail[-size:]
        count = max(4, (80 + size - 1) // size)
        if unit.strip() and tail.endswith(unit * count):
            return True
    return False
