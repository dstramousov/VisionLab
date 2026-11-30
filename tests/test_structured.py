"""Check independent visual reports and bounded automatic scene jobs."""
import base64
import json
import time
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

from backend.app import Lab
from backend.detection import DetectionRequest, DetectorSchedule
from backend.dispatcher import EventType, VisualEvent
from backend.structured import report_text, validate_report


class StructuredTest(unittest.TestCase):
    """Exercise the model boundary and shared language slot without GPU inference."""

    def setUp(self) -> None:
        self.lab = Lab()
        self.lab.settings.save_observations = False
        self.lab.process = MagicMock()
        self.lab.process.poll.return_value = None
        self.lab.frame = self.lab.detection_frame = b'old jpeg'
        self.lab.frame_time = datetime.now().astimezone().isoformat()
        self.lab.frame_sequence = 5
        self.lab.rule.arm(DetectorSchedule(request=DetectionRequest(classes=['person'])),
                          self.lab.orientation_epoch, 5, True)
        self.lab.rule.begin_cycle()
        self.lab.rule_job = True
        self.lab.scene_rule_enabled = True
        self.lab.fusion_detection = {'sequence': 5, 'captured': self.lab.frame_time,
                                     'counts': {'person': 3}, 'objects': [], 'epoch': 0}

    @staticmethod
    def raw(count: int | None = 2) -> str:
        """Return a valid compact model observation."""
        return json.dumps({'visual_counts': {'person': count}, 'description': 'Люди.',
                           'uncertainty': ''})

    def queue(self) -> None:
        """Deliver one confirmed detector event."""
        self.lab.queue_scene_analysis(VisualEvent(EventType.OBJECT_COUNT_CHANGED,
                                      self.lab.orientation_epoch, {'frame_sequence': 5}))

    def start(self) -> tuple:
        """Capture scheduled worker arguments without executing it yet."""
        with patch.object(self.lab, 'ready', return_value=True), patch('backend.app.threading.Thread') as thread:
            self.lab.schedule_scene_analysis()
            return thread.call_args.kwargs['args']

    def complete(self, args: tuple, raw: str, finish: str = 'stop') -> dict:
        """Mock a completed llama.cpp stream and return its request payload."""
        packet = {'choices': [{'delta': {'content': raw}, 'finish_reason': finish}]}
        with patch('backend.app.requests.post') as post:
            post.return_value.__enter__.return_value.iter_lines.return_value = [
                b'data: ' + json.dumps(packet).encode()]
            self.lab.structured_infer(*args)
            return post.call_args.kwargs['json']

    def test_validation_and_computed_disagreement(self) -> None:
        result = validate_report(self.raw(), {'person': 3})
        self.assertEqual(result['differences'], {'person': -1})
        self.assertFalse(result['agreement'])
        self.assertIn('YOLOE 3', report_text(result))
        self.assertIsNone(validate_report(self.raw(None), {'person': 3})['agreement'])
        for count in (True, '2', -1, 101, 2.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                validate_report(self.raw(count), {'person': 3})
        with self.assertRaises(ValueError):
            validate_report(self.raw(), {'cup': 3})
        with self.assertRaises(ValueError):
            validate_report('{"visual_counts":{}}', {'person': 3})

    def test_queue_coalesces_and_does_not_preempt_busy(self) -> None:
        self.queue()
        first = self.lab.scene_job
        self.queue()
        self.assertIsNot(first, self.lab.scene_job)
        self.lab.busy = True
        with patch('backend.app.threading.Thread') as thread:
            self.lab.schedule_scene_analysis()
            thread.assert_not_called()
        self.lab.busy = False
        args = self.start()
        self.assertTrue(self.lab.busy)
        self.assertIsNone(self.lab.scene_job)
        self.lab.frame = b'new jpeg'
        payload = self.complete(args, self.raw())
        image = payload['messages'][1]['content'][0]['image_url']['url']
        self.assertEqual(base64.b64decode(image.split(',')[1]), b'old jpeg')
        self.assertEqual(self.lab.last_structured['result']['detector_counts'], {'person': 3})
        self.assertEqual(self.lab.events[-1]['kind'], 'structured')
        self.assertFalse(self.lab.busy)
        self.assertIn('last_language_observation', self.lab.scene_memory_status())
        self.queue()
        with patch('backend.app.threading.Thread') as thread:
            self.lab.schedule_scene_analysis()
            thread.assert_not_called()

    def test_invalid_or_truncated_report_not_added_to_memory(self) -> None:
        for raw, finish in [('not json', 'stop'), (self.raw(), 'length')]:
            with self.subTest(finish=finish):
                self.lab.scene_rule_next = 0
                self.queue()
                self.complete(self.start(), raw, finish)
                self.assertIsNone(self.lab.last_scene_report)
                self.assertIsNone(self.lab.last_structured['result'])
                self.assertTrue(self.lab.last_structured['error'])
                self.assertFalse(self.lab.busy)

    def test_cancel_and_expiration(self) -> None:
        self.queue()
        with patch('backend.app.time.monotonic', return_value=time.monotonic()+11), patch('backend.app.threading.Thread') as thread:
            self.lab.schedule_scene_analysis()
            thread.assert_not_called()
        self.assertIsNone(self.lab.scene_job)
        self.queue()
        args = self.start()
        self.lab.disarm_rule()
        with patch('backend.app.requests.post') as post:
            self.lab.structured_infer(*args)
            post.assert_not_called()
        self.assertIsNone(self.lab.last_structured)
        self.assertFalse(self.lab.busy)

    def test_rule_disabled_or_unowned_detection_does_not_enqueue(self) -> None:
        self.lab.scene_rule_enabled = False
        self.queue()
        self.assertIsNone(self.lab.scene_job)
        self.lab.scene_rule_enabled = True
        self.lab.rule_job = False
        self.queue()
        self.assertIsNone(self.lab.scene_job)
