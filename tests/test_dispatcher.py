"""Regression tests for event delivery, count filtering and journal persistence."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from backend.app import Lab
from backend.detection import DetectionRequest, DetectorSchedule
from backend.dispatcher import CountStabilizer, EventDispatcher, EventType, VisualEvent
from backend.event_archive import archive_page


class DispatcherTest(unittest.TestCase):
    def test_typed_delivery(self) -> None:
        journal, motion = [], []
        bus = EventDispatcher(journal.append)
        bus.subscribe(EventType.MOTION_START, motion.append)
        start = VisualEvent(EventType.MOTION_START, 5, {'captured': 'stamp'})
        end = VisualEvent(EventType.MOTION_END, 5, {'captured': 'later'})
        bus.publish(start)
        bus.publish(end)
        self.assertEqual(motion, [start])
        self.assertEqual([item['event_id'] for item in journal], [start.id, end.id])
        self.assertEqual(journal[0]['source_epoch'], 5)
        self.assertEqual(bus.delivered, 2)

    def test_duplicate_samples_and_configuration_reset(self) -> None:
        stabilizer = CountStabilizer()
        for seq in (1, 1, 1, 2):
            self.assertEqual(stabilizer.observe(('camera',), seq, {'person': 2}), [])
        self.assertEqual(stabilizer.observe(('camera',), 3, {'person': 2})[0]['current'], 2)
        for seq in (4, 5, 6, 7):
            self.assertEqual(stabilizer.observe(('camera',), seq, {'person': 0}), [])
        self.assertEqual(stabilizer.observe(('camera',), 8, {'person': 0})[0]['previous'], 2)
        self.assertEqual(stabilizer.observe(('video',), 1, {'person': 0}), [])
        self.assertEqual(stabilizer.observe(('video',), 2, {'person': 0}), [])
        self.assertIsNone(stabilizer.observe(('video',), 3, {'person': 0})[0]['previous'])

    def test_independent_classes_and_flicker(self) -> None:
        stabilizer = CountStabilizer()
        for seq in range(1, 4):
            stabilizer.observe(('key',), seq, {'person': 3, 'cup': 0})
        for seq in range(4, 14):
            changes = stabilizer.observe(('key',), seq, {'person': seq % 2 + 1, 'cup': 1})
            self.assertFalse(any(item['label'] == 'person' for item in changes))
            if seq == 6:
                self.assertEqual(changes, [{'label': 'cup', 'previous': 0, 'current': 1, 'samples': 3}])
        self.assertEqual(stabilizer.states['person'].confirmed, 3)

    def test_live_measurements_do_not_flood_journal_or_archive(self) -> None:
        lab = Lab()
        request = DetectionRequest(classes=['person'])
        lab.detector_auto = DetectorSchedule(request=request)
        lab.settings.save_observations = True
        lab.frame = cv2.imencode('.jpg', np.zeros((40, 60, 3), np.uint8))[1].tobytes()
        response = MagicMock()
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), \
                patch('backend.app.requests.post', return_value=response):
            path = Path(directory) / 'observations.sqlite3'
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('CREATE TABLE events (id INTEGER PRIMARY KEY, captured TEXT, kind TEXT, question TEXT, answer TEXT, seconds REAL, settings TEXT, frame BLOB)')
            series = [0] * 10 + [3] * 3 + [1, 2, 1, 2, 3] + [2] * 5 + [2] * 10
            for sequence, count in enumerate(series, 1):
                response.json.return_value = {'detections': [
                    {'label': 'person', 'confidence': .9, 'box': [.1, .1, .8, .8]}] * count}
                lab.detect(request, lab.frame, str(sequence), lab.detection_revision,
                           lab.settings, sequence=sequence, automatic=True)
                self.assertEqual(lab.detection['counts']['person'], count)
            self.assertEqual([e['event_type'] for e in lab.events], [
                'DETECTION_BASELINE', 'OBJECT_COUNT_CHANGED', 'OBJECT_COUNT_CHANGED'])
            self.assertEqual([e['count_change']['current'] for e in lab.events], [0, 3, 2])
            archived = archive_page(path, None, 100)['items']
            self.assertEqual(len(archived), 3)
            self.assertEqual(archived[0]['event_id'], lab.events[-1]['event_id'])
            # A manual snapshot still creates a journal entry even with auto mode enabled.
            lab.detect(request, lab.frame, 'manual', lab.detection_revision, lab.settings)
            self.assertEqual(lab.events[-1]['event_type'], 'DETECTION_SNAPSHOT')
            lab.clear_detection()
            self.assertFalse(lab.count_stabilizer.states)
            self.assertEqual(len(archive_page(path, None, 100)['items']), 4)
