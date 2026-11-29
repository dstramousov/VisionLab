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
        lab.settings.model_id = 'yoloe'
        lab.settings.save_observations = False
        lab.frame = cv2.imencode('.jpg', np.zeros((80, 100, 3), dtype=np.uint8))[1].tobytes()
        lab.frame_time = 'test-frame'
        lab.static_image = True
        request = DetectionRequest(classes=['person', 'dog'])
        response = MagicMock()
        response.json.return_value = {'detections': [{'label': 'person', 'confidence': .9, 'box': [.1, .1, .8, .8]}], 'device': 'cuda:0'}
        with patch('backend.app.lab', lab), patch.object(lab, 'ready', return_value=True), patch('backend.app.requests.post', return_value=response) as post:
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
            self.assertNotEqual(marked.content, lab.frame)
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
        raw.update(model_id='moon2', interval=19)
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), patch('backend.app.threading.Thread'):
            (Path(directory) / 'settings.json').write_text(json.dumps(raw))
            lab.setup()
        self.assertEqual(lab.settings.model_id, 'qwen')
        self.assertEqual(lab.settings.interval, 19)
