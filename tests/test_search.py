"""Verify independent snapshot search and guarded routing with simulated engines."""
import base64
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from fastapi.testclient import TestClient

from backend import app as service
from backend.detection import DetectionRequest, DetectorSchedule
from backend.dialog import Command, guard_search, parse_command
from backend.visual_prompt import Selection


class SnapshotSearchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lab = service.Lab()
        self.lab.settings.save_observations = False
        self.lab.frame = b'original-jpeg'
        self.lab.frame_time = 'source-stamp'
        self.schedule = DetectorSchedule(request=DetectionRequest(classes=['person'], confidence=.35))
        self.lab.detector_config = self.schedule
        self.items = [{'label': 'potted plant', 'confidence': .44, 'box': [.1, .2, .3, .5]},
                      {'label': 'potted plant', 'confidence': .40, 'box': [.5, .2, .7, .6]}]
        self.command = Command(action='snapshot_find', add=['potted plant'])

    def reserve(self) -> tuple:
        with patch.object(self.lab, 'ready', return_value=True), \
                patch.object(self.lab, 'detector_ready', return_value=True), \
                patch('backend.app.threading.Thread') as thread:
            self.assertIsNone(self.lab.execute_dialog(self.command, 'Найди домашние цветы'))
            return thread.call_args.kwargs['args']

    def test_contract_and_route(self) -> None:
        self.assertEqual(parse_command('{"action":"snapshot_find","add":["potted plant"]}'), self.command)
        for raw in ('{"action":"snapshot_find"}', '{"action":"snapshot_find","add":[]}',
                    '{"action":"snapshot_find","add":["цветы"]}',
                    '{"action":"snapshot_find","add":["cup"],"remove":["dog"]}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_command(raw)
        continuous = Command(action='search_detection', add=['cup'])
        self.assertEqual(guard_search(continuous, 'Найди кружки').action, 'snapshot_find')
        self.assertEqual(guard_search(continuous, 'Ищи кружки').action, 'search_detection')
        self.assertEqual(guard_search(self.command, 'Шукай рослини').action, 'search_detection')
        self.assertEqual(guard_search(Command(action='select_find', target='все кружки', object_class='cup'),
                                      'Найди все кружки').action, 'snapshot_find')
        self.assertEqual(guard_search(Command(action='detection_on'), 'Найди кружки').action, 'clarify')

    def test_snapshot_preserves_background_and_matches_frame(self) -> None:
        lab = self.lab
        lab.detector_auto = self.schedule
        lab.auto = True
        lab.tracking = True
        lab.focus = {'target': 'person'}
        lab.detection = {'revision': 7}
        lab.detection_frame = b'background'
        args = self.reserve()
        self.assertEqual(args[0].confidence, .35)
        lab.frame = b'new-camera-frame'
        with patch('backend.app.requests.post') as post, patch.object(lab.llm, 'complete') as llm:
            post.return_value.json.return_value = {'detections': self.items, 'device': 'cuda'}
            lab.snapshot_search_infer(*args)
            llm.assert_not_called()
            self.assertEqual(base64.b64decode(post.call_args.kwargs['json']['image']), b'original-jpeg')
        self.assertEqual(lab.search.result['counts'], {'potted plant': 2})
        self.assertEqual(lab.search.result['detections'], self.items)
        self.assertEqual(lab.search.frame, b'original-jpeg')
        self.assertEqual(lab.detector_auto, self.schedule)
        self.assertEqual(lab.detector_config, self.schedule)
        self.assertEqual(lab.detection_frame, b'background')
        self.assertEqual(lab.focus, {'target': 'person'})
        self.assertTrue(lab.tracking and lab.auto)
        self.assertFalse(lab.busy or lab.detector_busy)
        self.assertEqual(lab.requested_view, 'snapshot')
        with patch.object(service, 'lab', lab):
            client = TestClient(service.app)
            self.addCleanup(client.close)
            revision = lab.search.revision
            self.assertEqual(client.get(f'/api/search/frame?r={revision}').content, b'original-jpeg')
            self.assertEqual(client.get(f'/api/search/frame?r={revision-1}').status_code, 404)

    def test_empty_detection_uses_original_frame_without_boxes(self) -> None:
        lab = self.lab
        args = self.reserve()
        with patch('backend.app.requests.post') as post, patch.object(lab.llm, 'complete') as llm:
            post.return_value.json.return_value = {'detections': []}
            llm.return_value.json.return_value = {'choices': [{'finish_reason': 'stop', 'message': {'content': 'Возможно, растение справа.'}}]}
            lab.snapshot_search_infer(*args)
            payload = llm.call_args.args[1]
            url = payload['messages'][1]['content'][0]['image_url']['url']
            self.assertEqual(base64.b64decode(url.split(',')[1]), b'original-jpeg')
        self.assertEqual(lab.search.result['detections'], [])
        self.assertEqual(lab.search.diagnostic['state'], 'fallback')
        self.assertIn('без подтверждённых рамок', lab.events[-1]['answer'])
        self.assertFalse(lab.busy or lab.detector_busy)

    def test_cancelled_source_discards_result(self) -> None:
        lab = self.lab
        args = self.reserve()
        def invalidate() -> dict:
            lab.reset_source_history()
            return {'detections': self.items}
        with patch('backend.app.requests.post') as post, patch.object(lab.llm, 'complete') as llm:
            post.return_value.json.side_effect = invalidate
            lab.snapshot_search_infer(*args)
            llm.assert_not_called()
        self.assertIsNone(lab.search.result)
        self.assertFalse(lab.busy or lab.detector_busy)

    def test_bad_detector_reply_does_not_stop_background(self) -> None:
        lab = self.lab
        lab.detector_auto = self.schedule
        args = self.reserve()
        with patch('backend.app.requests.post') as post:
            post.return_value.json.return_value = {'detections': [{'label': 'bad', 'confidence': .9, 'box': [0, 0, 1, 1]}]}
            lab.snapshot_search_infer(*args)
        self.assertIsNone(lab.search.result)
        self.assertEqual(lab.search.diagnostic['state'], 'error')
        self.assertEqual(lab.detector_auto, self.schedule)
        self.assertFalse(lab.busy or lab.detector_busy)

    def test_queued_search_reserves_after_background_detection(self) -> None:
        lab = self.lab
        lab.detector_busy = True
        with patch.object(lab, 'ready', return_value=True), \
                patch.object(lab, 'detector_ready', return_value=True), \
                patch('backend.app.threading.Thread') as thread:
            lab.execute_dialog(self.command, 'Найди цветы')
            self.assertIsNotNone(lab.visual_pending)
            thread.assert_not_called()
            lab.detector_busy = False
            lab.service_visual_pending()
            thread.return_value.start.assert_called_once()
            self.assertIsNone(lab.visual_pending)
            self.assertTrue(lab.busy and lab.detector_busy)

    def test_directed_search_uses_configured_threshold(self) -> None:
        with patch.object(self.lab, 'ready', return_value=True), \
                patch.object(self.lab, 'detector_ready', return_value=True), \
                patch('backend.app.threading.Thread') as thread:
            self.lab.execute_dialog(Command(action='select_find', target='растение справа', object_class='potted plant'), 'Найди растение справа')
            self.assertEqual(thread.call_args.kwargs['args'][0].confidence, .35)

    def test_directed_snapshot_preserves_existing_tracking(self) -> None:
        lab = self.lab
        lab.tracking = True
        lab.focus = {'target': 'person'}
        self.command = Command(action='select_find', target='растение справа', object_class='potted plant')
        args = self.reserve()
        with patch('backend.app.requests.post') as post, patch.object(lab, 'select_search_candidate',
                return_value=Selection(state='selected', candidate=2)) as select:
            post.return_value.json.return_value = {'detections': self.items}
            lab.snapshot_search_infer(*args)
            self.assertEqual(select.call_args.args[2], 'растение справа')
        self.assertTrue(lab.tracking)
        self.assertEqual(lab.focus, {'target': 'person'})
        self.assertEqual(lab.search.result['detections'], [self.items[1]])
        self.assertEqual(lab.search.diagnostic['mode'], 'directed_snapshot')

    def test_directed_empty_uses_visual_hint_not_a_box(self) -> None:
        lab = self.lab
        self.command = Command(action='select_find', target='растение справа', object_class='potted plant')
        lab.frame = cv2.imencode('.jpg', np.zeros((80, 120, 3), dtype=np.uint8))[1].tobytes()
        args = self.reserve()
        with patch('backend.app.requests.post') as post, patch.object(lab, 'describe_search_frame',
                return_value='Возможно, растение на полке.') as hint:
            post.return_value.json.return_value = {'detections': []}
            lab.visual_prompt_infer(*args)
            hint.assert_called_once_with(lab.frame, ['potted plant'], 'растение справа')
        self.assertIsNone(lab.focus['box'])
        self.assertEqual(lab.focus['state'], 'missing')
        self.assertIn('без подтверждённых рамок', lab.events[-1]['answer'])

    def test_timed_requests_not_silently_started(self) -> None:
        lab = self.lab
        for text in ('Найди домашние цветы и обозначь их на 5 секунд', 'Look for cups for 5 seconds'):
            with self.subTest(text=text):
                self.assertEqual(guard_search(self.command, text).action, 'clarify')
                with patch.object(lab, 'begin_dialog') as begin, patch.object(lab, 'execute_local') as local:
                    lab.submit_dialog(text)
                    begin.assert_not_called()
                    local.assert_not_called()
                self.assertIn('пока не поддерживается', lab.events[-1]['answer'])
        self.assertIsNone(lab.detector_auto)
