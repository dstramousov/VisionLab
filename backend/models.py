"""Local model registry; no automatic downloads or runtime installation."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    """Describe a local inference backend and its experimental capabilities."""

    name: str
    weights: str
    projector: str = ''
    engine: str = 'llama.cpp'
    context: int = 4096
    grounding: bool = False

    def paths(self, root: Path) -> tuple[Path, ...]:
        """Resolve required files relative to the vision model directory."""
        base = root / 'models/vision'
        return tuple(base / p for p in (self.weights, self.projector) if p)


def smol(size: str, video: bool = True) -> ModelSpec:
    """Build a GGUF registry entry using the downloaded file naming scheme."""
    name = f'SmolVLM2-{size}-' + ('Video-Instruct' if video else 'Instruct')
    return ModelSpec(name + ' Q8', f'{name}/{name}-Q8_0.gguf',
                     f'{name}/mmproj-{name}-Q8_0.gguf')


MODELS = {
    'qwen': ModelSpec('Qwen3.5 4B Q4_K_M', 'Qwen3.5-4B-Q4_K_M.gguf',
                      'mmproj-Qwen3.5-4B-BF16.gguf', context=8192, grounding=True),
    'smol256': smol('256M'),
    'smol500': smol('500M'),
    'smol22': smol('2.2B', False),
    'moon05': ModelSpec('Moondream 0.5B', 'Moondream2-0.5B/moondream-0_5b-int8.bin.gz', engine='Moondream'),
    'moon2': ModelSpec('Moondream 2B', 'Moondream2-2B/model.safetensors', engine='PyTorch'),
    'florence': ModelSpec('Florence-2', 'Florence-2-base/model.safetensors', engine='PyTorch'),
    'yoloe': ModelSpec('YOLOE-11s', 'YOLOE/yoloe-11s-seg.pt', engine='Ultralytics'),
    'sam2': ModelSpec('SAM 2.1 Tiny', 'SAM2/sam2.1_hiera_tiny.pt', engine='PyTorch'),
}


def catalog(root: Path) -> list[dict]:
    """Report installed weights separately from implemented engines."""
    return [{'id': key, 'name': spec.name, 'engine': spec.engine,
             'installed': all(p.is_file() for p in spec.paths(root)),
             'supported': spec.engine == 'llama.cpp', 'grounding': spec.grounding,
             'context': spec.context} for key, spec in MODELS.items()]
