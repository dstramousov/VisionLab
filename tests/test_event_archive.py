"""Verify local motion evidence, archive migration and non-destructive clearing."""
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend import event_archive
from backend.app import Lab, app


class EventArchiveTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.db = self.root / 'observations.sqlite3'
        with sqlite3.connect(self.db) as db:
            db.execute('CREATE TABLE events (id INTEGER PRIMARY KEY, captured TEXT, kind TEXT, question TEXT, answer TEXT, seconds REAL, settings TEXT, frame BLOB)')
            db.execute("INSERT INTO events (captured,kind,answer,seconds) VALUES ('old','tracking','legacy',0)")
            event_archive.initialize(db)
        self.lab = Lab()
        self.lab.motion.enabled = True
        for target, value in [('backend.app.DATA', self.root), ('backend.app.lab', self.lab)]:
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def sample(self, now: float, x: int | None, width: int = 25) -> bytes:
        """Publish a matching JPEG and synthetic motion sample."""
        image = np.zeros((120, 240, 3), np.uint8)
        if x is not None:
            image[30:85, x:x+width] = 220
        self.lab.frame = cv2.imencode('.jpg', image)[1].tobytes()
        self.lab.frame_sequence += 1
        self.lab.update_motion(image, now)
        return self.lab.frame

    def start(self) -> bytes:
        self.sample(0, None)
        self.sample(.12, 10)
        return self.sample(.24, 20)

    def test_three_clean_frames_and_archive_survives_clear(self) -> None:
        self.lab.settings.save_motion_frames = True
        start = self.start()
        evidence_id = self.lab.events[-1]['evidence_id']
        peak = self.sample(.36, 100, 65)
        self.sample(.48, 100, 65)
        end = self.sample(1.1, 100, 65)
        self.assertEqual(self.lab.events[-1]['transition'], 'end')
        self.assertEqual(self.lab.events[-1]['motion_duration'], .86)
        base = '/api/events/motion/' + evidence_id
        metadata = self.client.get(base).json()
        self.assertEqual(metadata['state'], 'complete')
        self.assertEqual(metadata['duration'], .86)
        self.assertTrue(metadata['frames']['peak']['boxes'])
        self.assertEqual(metadata['frames']['end']['boxes'], [])
        self.assertEqual(metadata['frames']['peak']['size'], [240, 120])
        for phase, expected in [('start', start), ('peak', peak), ('end', end)]:
            response = self.client.get(base + '/' + phase)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, expected)
            self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertEqual(self.client.get(base + '/invalid').status_code, 404)
        self.lab.events.append({'kind': 'question', 'answer': 'keep'})
        self.assertEqual(self.client.post('/api/events/clear').status_code, 200)
        self.assertEqual(self.lab.events, [{'kind': 'question', 'answer': 'keep'}])
        page = self.client.get('/api/events/archive?limit=1').json()
        self.assertEqual(page['items'][0]['evidence_id'], evidence_id)
        page2 = self.client.get(f"/api/events/archive?before={page['next_before']}").json()
        self.assertEqual(len(page2['items']), 2)
        self.assertEqual(page2['items'][-1]['answer'], 'legacy')
        # Archived evidence does not depend on the current Lab instance or source.
        with patch('backend.app.lab', Lab()):
            self.assertEqual(self.client.get(base + '/peak').content, peak)

    def test_recording_is_opt_in_and_requires_observations(self) -> None:
        self.assertFalse(self.lab.settings.save_motion_frames)
        self.start()
        self.assertNotIn('evidence_id', self.lab.events[-1])
        self.lab.reset_motion()
        self.lab.settings.save_motion_frames = True
        self.lab.settings.save_observations = False
        self.start()
        self.assertNotIn('evidence_id', self.lab.events[-1])
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM motion_evidence').fetchone()[0], 0)

    def test_interruption_preserves_peak_without_fake_end(self) -> None:
        self.lab.settings.save_motion_frames = True
        self.start()
        evidence_id = self.lab.events[-1]['evidence_id']
        peak = self.sample(.36, 100, 65)
        self.lab.reset_source_history()
        self.assertIsNone(self.lab.motion_evidence)
        base = '/api/events/motion/' + evidence_id
        self.assertEqual(self.client.get(base).json()['state'], 'interrupted')
        self.assertEqual(self.client.get(base + '/peak').content, peak)
        self.assertEqual(self.client.get(base + '/end').status_code, 404)

    def test_disabling_recording_discards_unsaved_peak(self) -> None:
        self.lab.settings.save_motion_frames = True
        start = self.start()
        evidence_id = self.lab.events[-1]['evidence_id']
        self.sample(.36, 100, 65)
        settings = self.lab.settings.model_dump()
        settings['save_motion_frames'] = False
        self.assertEqual(self.client.post('/api/settings', json=settings).status_code, 200)
        self.assertIsNone(self.lab.motion_evidence)
        base = '/api/events/motion/' + evidence_id
        self.assertEqual(self.client.get(base + '/peak').content, start)
        self.assertEqual(self.client.get(base).json()['state'], 'interrupted')
