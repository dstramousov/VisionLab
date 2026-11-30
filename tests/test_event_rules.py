"""Exercise the motion rule without loading a GPU model or a physical camera."""
import unittest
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
