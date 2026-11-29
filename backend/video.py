"""Local video-file decoding and frame-based playback state."""
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
from pydantic import BaseModel, Field

MAX_VIDEO_BYTES = 256 * 1024 * 1024
MAX_FRAME_EDGE = 1280


class VideoCommand(BaseModel):
    """Validated player controls; positions are zero-based frame indices."""

    frame: int = Field(default=0, ge=0)
    rate: float = Field(default=1.0, ge=0.25, le=2.0)


class VideoPlayback:
    """Own one uploaded MP4; callers serialize decoder access with a lock."""

    def __init__(self, path: Path, name: str) -> None:
        self.path = path
        self.name = name
        self.id = uuid4().hex
        self.cap = cv2.VideoCapture(str(path))
        self.playing = False
        self.rate = 1.0
        self.next_at = 0.0
        self.index = 0
        try:
            if not self.cap.isOpened():
                raise ValueError('Не удалось открыть видео MP4')
            self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
            count = float(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not math.isfinite(self.fps) or not 0 < self.fps <= 240:
                raise ValueError('Некорректная частота кадров видео')
            if not math.isfinite(count) or not 1 <= count <= 2**31 - 1:
                raise ValueError('Не удалось определить число кадров видео')
            self.count = int(count)
            ok, image = self.cap.read()
            if not ok or image is None:
                raise ValueError('Не удалось декодировать первый кадр')
            height, width = image.shape[:2]
            self.original_size = (width, height)
            self.image = self.resize(image)
        except Exception:
            self.cap.release()
            raise

    @staticmethod
    def resize(image: np.ndarray) -> np.ndarray:
        """Bound the working image using the existing still-image policy."""
        height, width = image.shape[:2]
        scale = min(1.0, MAX_FRAME_EDGE / max(height, width))
        if scale < 1:
            return cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))),
                              interpolation=cv2.INTER_AREA)
        return image

    def seek(self, index: int) -> np.ndarray:
        """Pause and decode a requested frame, leaving the old image on failure."""
        self.playing = False
        index = min(max(0, index), self.count - 1)
        if not self.cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise RuntimeError('Перемотка для этого файла недоступна')
        ok, image = self.cap.read()
        if not ok or image is None:
            # Restore sequential decoding position if the requested frame failed.
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.index + 1)
            raise RuntimeError('Не удалось прочитать выбранный кадр')
        self.index = index
        self.image = self.resize(image)
        return self.image

    def advance(self, now: float) -> np.ndarray | None:
        """Decode at most one due frame without creating a catch-up queue."""
        if not self.playing or now < self.next_at:
            return None
        if self.index >= self.count - 1:
            self.playing = False
            return None
        ok, image = self.cap.read()
        if not ok or image is None:
            self.playing = False
            raise RuntimeError('Не удалось декодировать следующий кадр')
        self.index += 1
        self.image = self.resize(image)
        self.next_at = max(now, self.next_at + 1 / (self.fps * self.rate))
        if self.index == self.count - 1:
            self.playing = False
        return self.image

    def state(self) -> dict[str, Any]:
        """Return frame-based media time and immutable metadata for the UI."""
        return {'id': self.id, 'name': self.name, 'frame': self.index, 'frames': self.count,
                'fps': self.fps, 'position': self.index / self.fps,
                'duration': self.count / self.fps, 'playing': self.playing,
                'rate': self.rate, 'size': list(self.original_size),
                'working_size': [self.image.shape[1], self.image.shape[0]]}

    def close(self) -> None:
        """Release the decoder and delete only the owned temporary copy."""
        self.playing = False
        self.cap.release()
        self.path.unlink(missing_ok=True)
