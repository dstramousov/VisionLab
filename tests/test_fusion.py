"""Exercise frozen sensor evidence and the Qwen request contract without GPU."""
import json
import unittest
from unittest.mock import patch

from backend.app import Lab
from backend.detection import DetectionRequest
from backend.fusion import detection_evidence

STAMP = '2026-11-30T12:00:00.000+02:00'


class FusionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lab = Lab()
        self.lab.settings.save_observations = False
        self.lab.frame = b'jpeg'
        self.lab.frame_time = STAMP
        self.lab.frame_sequence = 10
        self.sample = {'epoch': 0, 'sequence': 10, 'captured': STAMP,
                       'counts': {'person': 0}, 'threshold': .4,
                       'objects': [], 'boxes_omitted': 0}

    def test_age_and_epoch(self) -> None:
        self.assertEqual(detection_evidence(self.sample, 0, 10, STAMP)['state'], 'same_frame')
        nearby = detection_evidence(self.sample, 0, 11, '2026-11-30T12:00:01+02:00')
        self.assertEqual(nearby['state'], 'nearby')
        self.assertEqual(nearby['counts'], {'person': 0})
        old = detection_evidence(self.sample, 0, 20, '2026-11-30T12:00:03+02:00')
        self.assertEqual(old['state'], 'historical')
        self.assertNotIn('objects', old)
        for epoch, sequence, stamp in [(1, 10, STAMP), (0, 9, STAMP), (0, 10, 'bad')]:
            self.assertEqual(detection_evidence(self.sample, epoch, sequence, stamp), {'state': 'unavailable'})

    def test_detector_snapshot_survives_idle_but_not_clear(self) -> None:
        request = DetectionRequest(classes=['person'])
        with patch('backend.app.requests.post') as post:
            post.return_value.json.return_value = {'detections': [], 'device': 'cpu'}
            self.lab.detect(request, self.lab.frame, STAMP, 0, self.lab.settings, source_key=(0, 10))
        self.assertEqual(self.lab.fusion_snapshot(STAMP)['yoloe']['counts'], {'person': 0})
        self.lab.rule.running = True
        self.lab.stop_rule_sampling()
        self.assertEqual(self.lab.fusion_snapshot(STAMP)['yoloe']['state'], 'same_frame')
        self.lab.clear_detection()
        self.assertEqual(self.lab.fusion_snapshot(STAMP)['yoloe']['state'], 'unavailable')

    def test_freeze_and_opt_in(self) -> None:
        self.assertFalse(self.lab.settings.sensor_fusion)
        self.lab.fusion_detection = self.sample
        self.lab.settings.sensor_fusion = True
        with patch.object(self.lab, 'ready', return_value=True), patch('backend.app.threading.Thread') as thread:
            self.lab.submit('Describe', 'question', 'Describe')
        packet = thread.call_args.kwargs['kwargs']['fusion']
        self.lab.clear_detection()
        self.assertEqual(packet['yoloe']['counts'], {'person': 0})
        self.assertEqual(packet['motion'], {'state': 'unavailable'})
        self.assertEqual(packet['tracking'], {'state': 'unavailable'})

    def test_request_contract(self) -> None:
        packet = {'frame': {'captured': STAMP}, 'yoloe': {'state': 'unavailable'}}
        for model, enabled, kind, expected in [('qwen', True, 'question', True),
                ('qwen', False, 'question', False), ('qwen', True, 'focus', False),
                ('smol22', True, 'question', False)]:
            with self.subTest(model=model, enabled=enabled, kind=kind):
                settings = self.lab.settings.model_copy(update={'model_id': model, 'sensor_fusion': enabled})
                response = {'choices': [{'delta': {'content': 'answer'}, 'finish_reason': 'stop'}]}
                with patch('backend.app.requests.post') as post:
                    post.return_value.__enter__.return_value.iter_lines.return_value = [b'data: '+json.dumps(response).encode()]
                    self.lab.infer('test', kind, b'jpeg', STAMP, settings, 0, 0, 0, fusion=packet)
                payload = post.call_args.kwargs['json']
                content = payload['messages'][-1]['content']
                evidence = [part for part in content if 'Sensor evidence' in part.get('text', '')]
                self.assertEqual(bool(evidence), expected)
                self.assertEqual(sum(part['type'] == 'image_url' for part in content), 1)
                if expected:
                    self.assertEqual(json.loads(evidence[0]['text'].split('\n', 1)[1]), packet)
                    self.assertIn('Unavailable means unknown, not zero', payload['messages'][0]['content'])

    def test_motion_and_source_reset(self) -> None:
        self.lab.motion.enabled = True
        self.lab.motion.epoch = 0
        self.lab.motion.sequence = 10
        self.lab.motion.active = True
        self.lab.fusion_motion_stamp = STAMP
        self.assertTrue(self.lab.fusion_snapshot(STAMP)['motion']['active'])
        self.lab.reset_source_history()
        self.assertEqual(self.lab.fusion_snapshot(STAMP)['motion']['state'], 'unavailable')
