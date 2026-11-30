"""Local motion evidence and read-only access to persisted journal entries."""
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4


@dataclass
class EvidenceFrame:
    """A clean JPEG and the spatial metadata sampled from that same frame."""

    jpeg: bytes
    metadata: dict[str, Any]


@dataclass
class MotionEvidence:
    """Bounded in-memory evidence for one confirmed motion episode."""

    start: EvidenceFrame
    peak: EvidenceFrame
    id: str = field(default_factory=lambda: uuid4().hex)

    def observe(self, frame: EvidenceFrame) -> None:
        """Keep only the strongest sampled motion frame."""
        if frame.metadata['intensity'] > self.peak.metadata['intensity']:
            self.peak = frame


def initialize(db: sqlite3.Connection) -> None:
    """Add the evidence table without changing existing event records."""
    db.execute('''CREATE TABLE IF NOT EXISTS motion_evidence (
        id TEXT PRIMARY KEY, metadata TEXT NOT NULL,
        start_jpeg BLOB NOT NULL, peak_jpeg BLOB NOT NULL, end_jpeg BLOB
    )''')


def save_evidence(path: Path, evidence: MotionEvidence, state: str,
                  end: EvidenceFrame | None = None,
                  duration: float | None = None) -> None:
    """Persist up to three clean frames; never write an artificial end frame."""
    frames = {'start': evidence.start.metadata, 'peak': evidence.peak.metadata}
    if end is not None:
        frames['end'] = end.metadata
    metadata = {'id': evidence.id, 'state': state, 'duration': duration, 'frames': frames}
    with sqlite3.connect(path, timeout=0.1) as db:
        initialize(db)
        db.execute('''INSERT INTO motion_evidence VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata,
            peak_jpeg=excluded.peak_jpeg, end_jpeg=excluded.end_jpeg''',
                   (evidence.id, json.dumps(metadata, ensure_ascii=False),
                    evidence.start.jpeg, evidence.peak.jpeg, end.jpeg if end else None))


def evidence_metadata(path: Path, evidence_id: str) -> dict[str, Any] | None:
    """Read metadata only, without loading image blobs."""
    if not path.exists():
        return None
    with sqlite3.connect(path) as db:
        row = db.execute('SELECT metadata FROM motion_evidence WHERE id=?', (evidence_id,)).fetchone()
    return json.loads(row[0]) if row else None


def evidence_image(path: Path, evidence_id: str, phase: str) -> bytes | None:
    """Read one allowlisted phase of the archived episode."""
    columns = {'start': 'start_jpeg', 'peak': 'peak_jpeg', 'end': 'end_jpeg'}
    column = columns.get(phase)
    if column is None or not path.exists():
        return None
    with sqlite3.connect(path) as db:
        row = db.execute(f'SELECT {column} FROM motion_evidence WHERE id=?', (evidence_id,)).fetchone()
    return row[0] if row else None


def archive_page(path: Path, before: int | None, limit: int) -> dict[str, Any]:
    """Read a bounded page of non-dialogue records, newest first."""
    if not path.exists():
        return {'items': [], 'next_before': None}
    with sqlite3.connect(path) as db:
        where = "kind != 'question'"
        args: list[int] = []
        if before is not None:
            where += ' AND id < ?'
            args.append(before)
        rows = db.execute(f'''SELECT id,captured,kind,question,answer,seconds,settings FROM events
            WHERE {where} ORDER BY id DESC LIMIT ?''', (*args, limit + 1)).fetchall()
    items = []
    for row_id, captured, kind, question, answer, seconds, settings in rows[:limit]:
        item = {'archive_id': row_id, 'captured': captured, 'kind': kind,
                'question': question, 'answer': answer, 'seconds': round(seconds or 0, 2)}
        if kind in ('motion', 'detection', 'dispatcher', 'structured'):
            try:
                payload = json.loads(answer)
                if isinstance(payload, dict):
                    item.update(payload)
            except (TypeError, ValueError):
                pass
        if kind in ('auto', 'snapshot', 'focus', 'track', 'refine') and settings:
            try:
                item['model_id'] = json.loads(settings).get('model_id')
            except (AttributeError, TypeError, ValueError):
                pass
        items.append(item)
    return {'items': items, 'next_before': rows[limit-1][0] if len(rows) > limit else None}
