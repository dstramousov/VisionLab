"""Exercise the motion rule without loading a GPU model or a physical camera."""
import json
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from backend.app import Lab, motion_rule, detect, detector_auto
from backend.detection import DetectionRequest, DetectorSchedule
from backend.dispatcher import EventType, VisualEvent
from backend.event_rules import MotionRule, RuleCommand
from fastapi import HTTPException


class EventRuleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lab = Lab()
        self.lab.settings.save_observations = False
        self.lab.frame = b'frame'
        self.lab.motion.enabled = True
        self.lab.detector_process = MagicMock()
        self.lab.detector_process.poll.return_value = None
        self.lab.detector_ready = MagicMock(return_value=True)
        self.schedule = DetectorSchedule(request=DetectionRequest(classes=['person']))
        self.clock = 10.0
        self.lab.rule_clock = lambda: self.clock

    def arm(self) -> None:
        with patch('backend.app.lab', self.lab):
            motion_rule(RuleCommand(enabled=True, schedule=self.schedule))

    def event(self, kind: EventType) -> None:
        self.lab.publish_event(kind, {'captured': 'test', 'kind': 'motion', 'answer': 'test'})

    def test_motion_window_and_epoch(self) -> None:
        rule = MotionRule()
        rule.arm(self.schedule, 2, 5, False)
        rule.consume(VisualEvent(EventType.MOTION_START, 1, {}), 10)
        self.assertFalse(rule.wanted(10))
        rule.consume(VisualEvent(EventType.MOTION_START, 2, {}), 10)
        self.assertTrue(rule.wanted(100))
        rule.consume(VisualEvent(EventType.MOTION_END, 2, {}), 11)
        self.assertTrue(rule.wanted(15.9))
        self.assertFalse(rule.wanted(16))
        rule.consume(VisualEvent(EventType.MOTION_START, 2, {}), 15)
        self.assertTrue(rule.wanted(30))
        rule.disarm()
        self.assertFalse(rule.wanted(30))

    def test_subscriber_starts_and_stops_shared_scheduler(self) -> None:
        self.arm()
        self.lab.tick_rule()
        self.assertIsNone(self.lab.detector_auto)
        self.event(EventType.MOTION_START)
        self.assertIsNone(self.lab.detector_auto)  # callback does not run work
        self.lab.tick_rule()
        self.assertEqual(self.lab.detector_auto, self.schedule)
        for sequence in range(1, 4):
            self.lab.count_stabilizer.observe((0, ('person',), .65), sequence, {'person': 2})
        self.event(EventType.MOTION_END)
        self.clock = 14.99
        self.lab.tick_rule()
        self.assertTrue(self.lab.rule.running)
        self.clock = 15
        self.lab.tick_rule()
        self.assertIsNone(self.lab.detector_auto)
        self.assertIsNotNone(self.lab.rule.schedule)
        self.assertEqual(self.lab.rule_status()['last_confirmed'], {'person': 2})
        self.assertIsNone(self.lab.detection)
        self.assertEqual(sum(e['event_type'] == 'RULE_TRANSITION' for e in self.lab.events), 3)
        self.event(EventType.MOTION_START)
        self.lab.tick_rule()
        self.assertTrue(self.lab.rule.running)
        self.lab.reset_source_history()
        self.assertIsNone(self.lab.rule.schedule)
        self.assertFalse(self.lab.count_stabilizer.states)

    def test_manual_priority_and_duplicate_frame(self) -> None:
        self.arm()
        self.event(EventType.MOTION_START)
        self.lab.tick_rule()
        self.lab.detector_busy = self.lab.rule_job = True
        manual = DetectionRequest(classes=['cup'])
        with patch('backend.app.lab', self.lab):
            detect(manual)
            with self.assertRaises(HTTPException):
                detect(manual)
        self.lab.detector_busy = self.lab.rule_job = False
        with patch.object(self.lab, 'submit_detection') as submit:
            self.lab.schedule_detector()
            submit.assert_called_once_with(manual)
            submit.reset_mock()
            self.lab.rule.last_sequence = self.lab.frame_sequence
            self.lab.schedule_detector()
            submit.assert_not_called()
            self.lab.frame_sequence += 1
            self.lab.schedule_detector()
            submit.assert_called_once_with(self.schedule.request, automatic=True)

    def test_manual_schedule_takes_ownership_and_requires_motion(self) -> None:
        self.lab.motion.enabled = False
        with self.assertRaises(HTTPException):
            self.arm()
        self.lab.motion.enabled = True
        self.arm()
        self.event(EventType.MOTION_START)
        self.lab.tick_rule()
        with patch('backend.app.lab', self.lab):
            detector_auto(self.schedule)
        self.assertIsNone(self.lab.rule.schedule)
        self.assertEqual(self.lab.detector_auto, self.schedule)

    def test_paused_video_and_dead_detector(self) -> None:
        self.lab.video_file = MagicMock(playing=False, index=0, fps=30, count=100)
        self.arm()
        self.lab.tick_rule()
        self.assertFalse(self.lab.rule.running)
        self.lab.video_file.playing = True
        self.event(EventType.MOTION_START)
        self.lab.tick_rule()
        self.assertTrue(self.lab.rule.running)
        self.lab.detector_process.poll.return_value = 1
        self.lab.tick_rule()
        self.assertIsNone(self.lab.rule.schedule)
        self.assertIsNone(self.lab.detector_auto)

    def submit_sample(self, count: int, *, automatic: bool = True,
                      run: bool = True) -> tuple:
        """Capture the actual worker arguments and optionally run a fake inference."""
        self.lab.frame_sequence += 1
        self.lab.frame_time = (datetime.now().astimezone() - timedelta(seconds=2)).isoformat()
        with patch('backend.app.threading.Thread') as thread:
            self.lab.submit_detection(self.schedule.request, automatic=automatic)
            job = thread.call_args.kwargs
        response = MagicMock()
        response.json.return_value = {'detections': [
            {'label': 'person', 'confidence': .9, 'box': [.1, .1, .2, .2]}
            for _ in range(count)], 'device': 'test'}
        if run:
            with patch('backend.app.requests.post', return_value=response):
                job['target'](*job['args'])
        return job, response

    def start_cycle(self) -> None:
        self.event(EventType.MOTION_START)
        self.lab.tick_rule()

    def finish_cycle(self) -> dict:
        self.event(EventType.MOTION_END)
        self.clock += self.lab.rule.quiet_seconds
        self.lab.tick_rule()
        return self.lab.events[-1]

    def test_cycle_reports_raw_results_and_confirmed_separately(self) -> None:
        self.arm()
        self.start_cycle()
        for count in (3, 3, 3, 1, 2):
            self.submit_sample(count)
        status = self.lab.rule_status()
        self.assertEqual(status['completed'], 5)
        self.assertEqual(status['last_measurement']['counts'], {'person': 2})
        self.assertEqual(status['last_confirmed'], {'person': 3})
        self.assertGreaterEqual(status['last_measurement']['age_seconds'], 2)
        summary = self.finish_cycle()
        self.assertEqual(summary['cycle']['minimum'], {'person': 1})
        self.assertEqual(summary['cycle']['maximum'], {'person': 3})
        self.assertIn('последний кадр: person: 2', summary['answer'])
        self.assertEqual(self.lab.rule_status()['last_measurement']['counts'], {'person': 2})
        self.assertIsNone(self.lab.detection)
        self.assertFalse(self.lab.rule.running)
        self.assertEqual(sum(e['event_type'] == 'DETECTION_BASELINE' for e in self.lab.events), 1)
        self.start_cycle()
        self.submit_sample(3)
        self.assertEqual(self.lab.rule_status()['cycle']['completed'], 1)
        self.assertEqual(self.lab.rule_status()['completed'], 6)

    def test_zero_empty_and_discarded_cycles_are_distinct(self) -> None:
        self.arm()
        self.start_cycle()
        self.submit_sample(0)
        summary = self.finish_cycle()
        self.assertEqual(summary['cycle']['last']['counts'], {'person': 0})
        self.start_cycle()
        job, response = self.submit_sample(4, run=False)
        summary = self.finish_cycle()
        self.assertIsNone(summary['cycle']['last'])
        self.assertEqual(summary['cycle']['unaccepted'], 1)
        self.assertIn('Нет успешных измерений', summary['answer'])
        with patch('backend.app.requests.post', return_value=response):
            job['target'](*job['args'])
        self.assertEqual(self.lab.rule_status()['completed'], 1)
        self.assertEqual(self.lab.rule_status()['last_measurement']['counts'], {'person': 0})
        self.assertIsNone(self.lab.rule_status()['cycle']['last'])
        self.lab.reset_source_history()
        self.assertIsNone(self.lab.rule_status()['last_measurement'])
        self.assertIsNone(self.lab.rule_status()['cycle'])

    def test_failure_is_not_zero_or_success(self) -> None:
        self.arm()
        self.start_cycle()
        job, _ = self.submit_sample(0, run=False)
        with patch('backend.app.requests.post', side_effect=RuntimeError('fake failure')):
            job['target'](*job['args'])
        summary = self.lab.events[-1]
        self.assertEqual(summary['cycle']['failed'], 1)
        self.assertEqual(summary['cycle']['completed'], 0)
        self.assertEqual(summary['cycle']['unaccepted'], 0)
        self.assertIsNone(summary['cycle']['last'])
        self.assertFalse(self.lab.rule_status()['enabled'])
        self.assertEqual(self.lab.rule_status()['failed'], 1)

    def test_manual_detection_not_counted_in_auto_cycle(self) -> None:
        self.arm()
        self.start_cycle()
        self.submit_sample(2)
        self.submit_sample(5, automatic=False)
        self.assertEqual(self.lab.rule_status()['completed'], 1)
        self.assertEqual(self.lab.rule_status()['last_measurement']['counts'], {'person': 2})
        self.assertEqual(self.finish_cycle()['cycle']['completed'], 1)

    def test_summary_persisted_on_interrupt(self) -> None:
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)):
            path = Path(directory) / 'observations.sqlite3'
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('CREATE TABLE events (id INTEGER PRIMARY KEY, captured TEXT, kind TEXT, question TEXT, answer TEXT, seconds REAL, settings TEXT, frame BLOB)')
            self.lab.settings.save_observations = True
            self.arm()
            self.start_cycle()
            self.submit_sample(2)
            self.lab.disarm_rule('Остановлен пользователем')
            with closing(sqlite3.connect(path)) as db:
                rows = db.execute("SELECT answer FROM events WHERE kind='dispatcher' ORDER BY id").fetchall()
            self.assertEqual(len(rows), 3)
            summary = json.loads(rows[-1][0])
            self.assertEqual(summary['cycle']['last']['counts'], {'person': 2})
            self.assertEqual(summary['cycle']['completed'], 1)
            self.assertEqual(summary['event_type'], 'RULE_TRANSITION')
            self.assertEqual(self.lab.rule_status()['last_measurement']['counts'], {'person': 2})
