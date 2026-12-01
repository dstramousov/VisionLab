"""Persistent launch profiles and serialized, cancellable lifecycle operations."""
import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from backend.detection import DetectionRequest, DetectorSchedule
from backend.motion import MotionSettings

LOG = logging.getLogger(__name__)
BUILTINS = {'camera': 'Только камера', 'detection': 'Детекция',
            'autonomous': 'Автономное наблюдение', 'command': 'Командный режим (Qwen + YOLOE)'}


class LaunchOptions(BaseModel):
    """Describe enabled engines and the scheduler for a camera session."""

    language: bool = False
    detector: Literal['off', 'ready', 'continuous', 'event'] = 'off'
    motion: bool = False
    tracking: bool = True
    periodic: bool = False
    schedule: DetectorSchedule = Field(default_factory=lambda: DetectorSchedule(
        request=DetectionRequest(classes=['person'], confidence=0.4)))
    motion_settings: MotionSettings = Field(default_factory=MotionSettings)
    quiet_seconds: float = Field(default=10, ge=0.2, le=60)
    analyze_changes: bool = False
    analysis_cooldown: float = Field(default=15, ge=5, le=120)
    overlays: dict[Literal['show-boxes', 'show-tooltips', 'show-labels',
                           'show-confidence', 'motion-boxes'], bool] = Field(default_factory=dict)

    @model_validator(mode='after')
    def dependencies(self) -> 'LaunchOptions':
        """Reject incompatible automatic modes before touching any device."""
        if self.detector == 'event' and not self.motion:
            raise ValueError('Auto requires Motion')
        if self.periodic and not self.language:
            raise ValueError('Analyze requires a language model')
        if self.analyze_changes and (not self.language or self.detector != 'event'):
            raise ValueError('Event analysis requires Auto and Qwen')
        return self


class StartupPreference(BaseModel):
    """Choose an explicitly enabled backend startup policy."""

    mode: Literal['manual', 'last', 'fixed'] = 'manual'
    profile_id: str = 'autonomous'


class ProfileStore(BaseModel):
    """Store only local settings, never frames or inference history."""

    profiles: dict[str, dict] = Field(default_factory=dict)
    preference: StartupPreference = Field(default_factory=StartupPreference)
    last: str | None = None

    def load(self, path: Path) -> None:
        """Load saved profiles; invalid files fail closed to manual mode."""
        if not path.exists():
            return
        try:
            value = self.model_validate_json(path.read_text())
            self.profiles, self.preference, self.last = value.profiles, value.preference, value.last
        except (OSError, ValueError):
            LOG.exception('Cannot load startup profiles')

    def save(self, path: Path) -> None:
        """Atomically replace the local profile file."""
        tmp = path.with_suffix('.tmp')
        tmp.write_text(self.model_dump_json(indent=2), encoding='utf-8')
        tmp.replace(path)

    def add(self, profile: dict) -> str:
        """Allocate a stable local identifier for a custom profile."""
        key = uuid4().hex
        self.profiles[key] = profile
        return key

    def names(self) -> dict[str, str]:
        """Return built-in and custom labels."""
        return {**BUILTINS, **{key: str(value.get('name', key)) for key, value in self.profiles.items()}}

    def startup_id(self) -> str | None:
        """Resolve the startup target without implicitly choosing a fallback."""
        key = self.last if self.preference.mode == 'last' else self.preference.profile_id
        return key if self.preference.mode != 'manual' and key in self.names() else None


class LaunchCancelled(RuntimeError):
    """Signal explicit cancellation of a pending launch."""


class LaunchController:
    """Run at most one lifecycle transition; keep status available during startup."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None
        self.phase = 'idle'
        self.step = ''
        self.error = ''
        self.active: str | None = None
        self.revision = 0
        self.applied: dict | None = None

    def packet(self) -> dict:
        """Return an atomic lifecycle snapshot."""
        with self.lock:
            return {'phase': self.phase, 'step': self.step, 'error': self.error,
                    'active': self.active, 'revision': self.revision, 'applied': self.applied}

    def check(self) -> None:
        """Stop between lifecycle steps when cancellation is requested."""
        if self.cancel.is_set():
            raise LaunchCancelled('Запуск отменён')

    def wait(self, check: Callable[[], bool], timeout: float, name: str) -> None:
        """Wait for real readiness, not just a running process."""
        with self.lock:
            self.step = name
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check()
            if check():
                return
            self.cancel.wait(0.15)
        raise RuntimeError(f'{name}: превышено время ожидания')

    def start(self, key: str, launch: Callable[[], None], cleanup: Callable[[], None]) -> None:
        """Start the requested profile, rolling back on failure or cancellation."""
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError('Уже выполняется запуск или остановка')
            self.cancel.clear()
            self.phase, self.step, self.error, self.active = 'starting', 'Подготовка', '', None
            self.applied = None
            def run() -> None:
                try:
                    launch()
                    self.check()
                    with self.lock:
                        if self.cancel.is_set():
                            raise LaunchCancelled('Запуск отменён')
                        self.phase, self.step, self.active = 'running', '', key
                    return
                except Exception as exc:
                    if not isinstance(exc, LaunchCancelled):
                        LOG.exception('Profile start failed')
                    with self.lock:
                        self.phase, self.step = 'stopping', 'Освобождение ресурсов'
                    try:
                        cleanup()
                    except Exception as stop_error:
                        exc = RuntimeError(f'{exc}; остановка: {stop_error}')
                    with self.lock:
                        self.phase = 'idle' if isinstance(exc, LaunchCancelled) else 'error'
                        self.step, self.error, self.active = '', '' if isinstance(exc, LaunchCancelled) else str(exc), None
            self.thread = threading.Thread(target=run, daemon=True, name='profile-start')
            self.thread.start()

    def stop(self, cleanup: Callable[[], None]) -> None:
        """Cancel startup or schedule a serialized stop of owned resources."""
        with self.lock:
            if self.phase in ('starting', 'stopping'):
                self.cancel.set()
                return
            # A completed launch may be finishing its thread after publishing running.
            self.phase, self.step, self.error = 'stopping', 'Освобождение ресурсов', ''
            def run() -> None:
                try:
                    cleanup()
                    with self.lock:
                        self.phase, self.step, self.active = 'idle', '', None
                except Exception as exc:
                    LOG.exception('Profile stop failed')
                    with self.lock:
                        self.phase, self.step, self.error, self.active = 'error', '', str(exc), None
            self.thread = threading.Thread(target=run, daemon=True, name='profile-stop')
            self.thread.start()

    def finish(self) -> None:
        """Cancel and join a pending lifecycle operation before backend shutdown."""
        self.cancel.set()
        thread = self.thread
        if thread and thread.is_alive():
            thread.join()
