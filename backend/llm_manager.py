"""Single transport and bounded user queue for the resident language server."""
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Any, Iterator

import requests


@dataclass(frozen=True)
class DialogueJob:
    """Capture the source and model generation at submission time."""

    text: str
    source_epoch: int
    model_revision: int
    submitted: float
    stamp: str


class LLMManager:
    """Serialize HTTP inference; the Lab owns the server and scheduling lock.

    Queue operations are called under the Lab state lock. The transport lock
    is independent and is never acquired by the scheduler or status endpoint.
    """

    def __init__(self, api: str, capacity: int = 16) -> None:
        self.url = f'{api}/v1/chat/completions'
        self.capacity = capacity
        self.jobs: deque[DialogueJob] = deque()
        self._transport = Lock()
        self.active_role: str | None = None

    def enqueue(self, job: DialogueJob) -> None:
        """Add a user task in FIFO order or reject a full queue."""
        if len(self.jobs) >= self.capacity:
            raise RuntimeError('Очередь языковых запросов заполнена')
        self.jobs.append(job)

    def pop(self) -> DialogueJob | None:
        """Return the oldest waiting user task."""
        return self.jobs.popleft() if self.jobs else None

    def cancel(self) -> list[DialogueJob]:
        """Drain pending requests without interrupting active inference."""
        jobs = list(self.jobs)
        self.jobs.clear()
        return jobs

    def complete(self, role: str, payload: dict[str, Any], *, timeout: tuple[int, int] = (10, 90)) -> requests.Response:
        """Perform a non-streaming request in an isolated message context."""
        with self._transport:
            self.active_role = role
            try:
                return requests.post(self.url, json=payload, timeout=timeout)
            finally:
                self.active_role = None

    @contextmanager
    def stream(self, role: str, payload: dict[str, Any]) -> Iterator[requests.Response]:
        """Hold the inference slot until the streaming response is closed."""
        with self._transport:
            self.active_role = role
            try:
                with requests.post(self.url, json=payload, timeout=(10, 180), stream=True) as response:
                    yield response
            finally:
                self.active_role = None

    def packet(self) -> dict[str, Any]:
        """Expose current task and pending count without waiting for inference."""
        return {'role': self.active_role, 'queued': len(self.jobs), 'capacity': self.capacity}
