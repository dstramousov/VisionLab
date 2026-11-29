"""Regression tests for the YOLOE snapshot path without model weights."""
import base64
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app import Lab, app
from backend.detection import DetectionRequest, counts, validate_detections


class DetectionTest(unittest.TestCase):
    def test_counts_and_validation(self) -> None:
        request = DetectionRequest(classes=[' Person ', 'dog'])
        item = {'label': 'person', 'confidence': .8, 'box': [.1, .2, .6, .9]}
        items = validate_detections([item, item], request)
        self.assertEqual(counts(items, request.classes), {'person': 2, 'dog': 0})
        with self.assertRaises(ValueError):
            validate_detections([{**item, 'box': [0, 0, 2, 1]}], request)
        with self.assertRaises(ValueError):
            DetectionRequest(classes=['person', ' Person '])

    def test_snapshot_result_and_clear(self) -> None:
        lab = Lab()
        lab.settings.model_id = 'qwen'
        lab.busy = True
        lab.duration = 9.0
        lab.tokens_per_second = 42.0
        lab.settings.save_observations = False
        lab.frame = cv2.imencode('.jpg', np.zeros((80, 100, 3), dtype=np.uint8))[1].tobytes()
        lab.frame_time = 'test-frame'
        lab.static_image = True
        request = DetectionRequest(classes=['person', 'dog'])
        response = MagicMock()
        response.json.return_value = {'detections': [{'label': 'person', 'confidence': .9, 'box': [.1, .1, .8, .8]}], 'device': 'cuda:0'}
        with patch('backend.app.lab', lab), patch.object(lab, 'detector_ready', return_value=True), patch('backend.app.requests.post', return_value=response) as post:
            client = TestClient(app)
            with patch.object(lab, 'submit_detection') as submit:
                self.assertEqual(client.post('/api/detect', json=request.model_dump()).status_code, 200)
                submit.assert_called_once_with(request)
            with patch('backend.app.threading.Thread') as thread:
                lab.submit_detection(request)
                kwargs = thread.call_args.kwargs
            kwargs['target'](*kwargs['args'])
            self.assertEqual(base64.b64decode(post.call_args.kwargs['json']['image']), lab.frame)
            self.assertEqual(lab.detection['counts'], {'person': 1, 'dog': 0})
            marked = client.get('/api/detect/frame')
            self.assertEqual(marked.status_code, 200)
            self.assertEqual(marked.content, lab.frame)
            self.assertEqual(post.call_args.args[0], 'http://127.0.0.1:8085/detect')
            self.assertTrue(lab.busy)
            self.assertFalse(lab.detector_busy)
            self.assertEqual(lab.duration, 9.0)
            self.assertEqual(lab.tokens_per_second, 42.0)
            self.assertEqual(client.get('/api/detect/frame?r=999').status_code, 404)
            self.assertEqual(lab.events[-1]['kind'], 'detection')
            self.assertEqual(client.post('/api/question', json={'text': 'Hello'}).status_code, 409)
            self.assertEqual(client.post('/api/detect/clear').status_code, 200)
            self.assertEqual(client.get('/api/detect/frame').status_code, 404)
            self.assertEqual(len(lab.events), 1)

    def test_retired_settings_migrate(self) -> None:
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        lab = Lab()
        raw = lab.settings.model_dump()
        raw.update(model_id='yoloe', interval=19)
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), patch('backend.app.threading.Thread'):
            (Path(directory) / 'settings.json').write_text(json.dumps(raw))
            lab.setup()
        self.assertEqual(lab.settings.model_id, 'qwen')
        self.assertEqual(lab.settings.interval, 19)

    def test_schedule_and_clear_image(self) -> None:
        lab = Lab()
        lab.frame = b'clean'
        lab.static_image = True
        schedule = {'request': {'classes': ['person']}, 'interval': 1.0}
        with patch('backend.app.lab', lab), patch.object(lab, 'detector_ready', return_value=True):
            client = TestClient(app)
            self.assertEqual(client.post('/api/detect/auto', json=schedule).status_code, 409)
            lab.static_image = False
            self.assertEqual(client.post('/api/detect/auto', json=schedule).status_code, 200)
            self.assertEqual(lab.detector_auto.interval, 1.0)
            self.assertEqual(client.post('/api/detect/auto/stop').status_code, 200)
            self.assertIsNone(lab.detector_auto)
            lab.static_image = True
            revision = lab.detection_revision
            self.assertEqual(client.post('/api/image/clear').status_code, 200)
            self.assertIsNone(lab.frame)
            self.assertGreater(lab.detection_revision, revision)

    def test_lifecycles_are_independent(self) -> None:
        lab = Lab()
        model, detector = MagicMock(), MagicMock()
        model.poll.return_value = detector.poll.return_value = None
        lab.process, lab.detector_process = model, detector
        lab.detection = {'revision': 1}
        lab.model_off()
        model.terminate.assert_called_once()
        detector.terminate.assert_not_called()
        self.assertIsNotNone(lab.detection)
        lab.process = model
        lab.detector_off()
        detector.terminate.assert_called_once()
        self.assertIs(lab.process, model)
        self.assertIsNone(lab.detection)

    def test_stale_detection_cannot_replace_new_source(self) -> None:
        lab = Lab()
        lab.settings.save_observations = False
        lab.frame = b'new frame'
        lab.detection_revision = 8
        lab.detector_busy = True
        response = MagicMock()
        response.json.return_value = {'detections': [], 'device': 'cuda:0'}
        with patch('backend.app.requests.post', return_value=response):
            lab.detect(DetectionRequest(classes=['person']), b'old frame', 'old', 7, lab.settings)
        self.assertIsNone(lab.detection)
        self.assertIsNone(lab.detection_frame)
        self.assertEqual(lab.frame, b'new frame')
        self.assertFalse(lab.detector_busy)

    def test_vocabulary_cache(self) -> None:
        from backend.native_worker import NativeEngine
        engine = NativeEngine.__new__(NativeEngine)
        engine.device, engine.classes = 'cpu', ()
        engine.model = MagicMock()
        result = engine.model.predict.return_value[0].boxes
        for attr in ('xyxyn', 'conf', 'cls'):
            getattr(result, attr).cpu.return_value.tolist.return_value = []
        with patch('backend.native_worker.load_image', return_value=object()):
            for classes in (['person'], ['person'], ['bottle'], ['bottle']):
                engine.run({'request': {'classes': classes}})
        self.assertEqual(engine.model.get_text_pe.call_count, 2)
        self.assertEqual(engine.model.set_classes.call_count, 2)
        self.assertEqual(engine.model.predict.call_count, 4)
