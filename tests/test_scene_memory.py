"""Exercise scene hypotheses and controlled same-frame inference without models."""
import base64
from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import patch

from backend.app import Lab
from backend.detection import DetectionRequest
from backend.scene_memory import SceneMemory


BASE = datetime(2026, 11, 30, tzinfo=timezone.utc)
KEY = (0, ('person',), .4)
PERSON = {'label': 'person', 'confidence': .8, 'box': [.1, .2, .3, .6]}
OTHER = {'label': 'person', 'confidence': .7, 'box': [.6, .2, .9, .6]}


def stamp(seconds: float) -> str:
    """Return a deterministic source capture timestamp."""
    return (BASE + timedelta(seconds=seconds)).isoformat()


class SceneMemoryTest(unittest.TestCase):
    def test_missing_stale_recovery_and_loss(self) -> None:
        memory = SceneMemory()
        memory.observe(KEY, 1, stamp(0), [PERSON])
        first = memory.snapshot(0, stamp(0))['objects'][0]
        self.assertEqual(first['state'], 'tentative')
        memory.observe(KEY, 2, stamp(.5), [PERSON])
        self.assertEqual(memory.snapshot(0, stamp(.5))['objects'][0]['state'], 'observed')
        memory.observe(KEY, 3, stamp(1), [])
        self.assertEqual(memory.snapshot(0, stamp(1))['objects'][0]['state'], 'missing')
        stale = memory.snapshot(0, stamp(4))['objects'][0]
        self.assertEqual(stale['state'], 'stale')
        self.assertNotIn('last_box', stale)
        self.assertEqual(stale['misses'], 1)
        memory.observe(KEY, 4, stamp(4), [PERSON])
        self.assertEqual(memory.snapshot(0, stamp(4))['objects'][0]['scene_id'], first['scene_id'])
        for seq in range(5, 10):
            memory.observe(KEY, seq, stamp(seq), [])
        self.assertEqual(memory.snapshot(0, stamp(9))['objects'][0]['state'], 'lost')
        memory.observe(KEY, 10, stamp(10), [PERSON])
        self.assertNotEqual(memory.snapshot(0, stamp(10))['objects'][0]['scene_id'], first['scene_id'])
        self.assertEqual(memory.snapshot(0, stamp(80))['objects'], [])

    def test_association_and_source_reset(self) -> None:
        memory = SceneMemory()
        memory.observe(KEY, 1, stamp(0), [PERSON, OTHER])
        initial = {tuple(item['last_position']): item['scene_id'] for item in memory.snapshot(0, stamp(0))['objects']}
        memory.observe(KEY, 2, stamp(1), [OTHER, PERSON])
        result = memory.snapshot(0, stamp(1))
        self.assertEqual({tuple(item['last_position']): item['scene_id'] for item in result['objects']}, initial)
        memory.observe(KEY, 2, stamp(1), [])  # duplicate frame is not a miss
        self.assertEqual(memory.snapshot(0, stamp(1)), result)
        self.assertEqual(memory.snapshot(1, stamp(1)), {'state': 'unavailable'})
        memory.observe((1, ('person',), .4), 1, stamp(2), [PERSON])
        self.assertNotIn(memory.snapshot(1, stamp(2))['objects'][0]['scene_id'], initial.values())

    def test_detector_ingestion_idle_and_reset(self) -> None:
        lab = Lab()
        lab.settings.save_observations = False
        lab.frame = b'frame'
        lab.frame_time = stamp(0)
        lab.frame_sequence = 1
        with patch('backend.app.requests.post') as post:
            post.return_value.json.return_value = {'detections': [PERSON]}
            lab.detect(DetectionRequest(classes=['person'], confidence=.4), lab.frame,
                       lab.frame_time, 0, lab.settings, source_key=(0, 1))
        lab.rule.running = True
        lab.stop_rule_sampling()
        lab.frame_time = stamp(5)
        self.assertEqual(lab.fusion_snapshot(lab.frame_time)['scene_memory']['objects'][0]['state'], 'stale')
        lab.reset_source_history()
        self.assertEqual(lab.fusion_snapshot(lab.frame_time)['scene_memory'], {'state': 'unavailable'})


class ComparisonTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lab = Lab()
        self.lab.settings.save_observations = False
        self.lab.frame, self.lab.frame_time, self.lab.frame_sequence = b'original JPEG', stamp(0), 1
        self.request = DetectionRequest(classes=['person'], confidence=.4)

    def test_same_bytes_no_history_and_no_live_mutation(self) -> None:
        lab = self.lab
        lab.events = [{'kind': 'question', 'question': 'OLD QUESTION', 'answer': 'OLD ANSWER'}]
        with patch.object(lab, 'ready', return_value=True), patch.object(lab, 'detector_ready', return_value=True), patch('backend.app.threading.Thread') as thread:
            lab.submit_comparison(self.request)
        args = thread.call_args.kwargs['args']
        self.assertTrue(lab.detector_busy and lab.busy)
        lab.frame, lab.frame_time, lab.frame_sequence = b'new JPEG', stamp(1), 2
        with patch.object(lab, 'ready', return_value=True), patch('backend.app.requests.post') as post:
            post.return_value.json.return_value = {'detections': [PERSON]}
            response = {'choices': [{'delta': {'content': json.dumps({'visual_counts': {'person': 2}, 'description': 'Два человека.', 'uncertainty': ''})}, 'finish_reason': 'stop'}]}
            post.return_value.__enter__.return_value.iter_lines.return_value = [b'data: '+json.dumps(response).encode()]
            lab.compare_frame(*args)
        detector, language = post.call_args_list
        self.assertEqual(base64.b64decode(detector.kwargs['json']['image']), b'original JPEG')
        payload = language.kwargs['json']
        self.assertEqual(len(payload['messages']), 2)
        part = next(p for p in payload['messages'][-1]['content'] if p['type'] == 'image_url')
        self.assertEqual(base64.b64decode(part['image_url']['url'].split(',')[1]), b'original JPEG')
        self.assertEqual(lab.last_fusion['yoloe']['state'], 'same_frame')
        self.assertEqual(lab.last_fusion['yoloe']['counts'], {'person': 1})
        self.assertFalse(lab.detector_busy or lab.busy)
        self.assertIsNone(lab.detection)
        self.assertIsNone(lab.scene_memory.key)
        self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])
        self.assertEqual(payload['response_format'], {'type': 'json_object'})
        self.assertNotIn('counts', payload['messages'][-1]['content'][-1]['text'])
        self.assertEqual(lab.last_structured['result']['differences'], {'person': 1})
        self.assertFalse(lab.last_structured['result']['agreement'])

    def test_error_and_source_change_release_slots(self) -> None:
        for change in (False, True):
            with self.subTest(change=change):
                lab = self.lab
                with patch.object(lab, 'ready', return_value=True), patch.object(lab, 'detector_ready', return_value=True), patch('backend.app.threading.Thread') as thread:
                    lab.submit_comparison(self.request)
                if change:
                    lab.orientation_epoch += 1
                with patch.object(lab, 'ready', return_value=True), patch('backend.app.requests.post') as post:
                    post.return_value.json.return_value = {'detections': []} if change else {'error': 'test'}
                    lab.compare_frame(*thread.call_args.kwargs['args'])
                self.assertEqual(post.call_count, 1)
                self.assertFalse(lab.busy or lab.detector_busy)
                self.assertIsNone(lab.last_fusion)
