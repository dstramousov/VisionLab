"""Regression coverage for the latest-frame camera transport."""
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app import Lab, app


class CameraPreviewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lab = Lab()
        self.lab.camera_thread = MagicMock()
        self.lab.camera_thread.is_alive.return_value = True
        self.lab.orientation_epoch = 7
        self.lab.frame_sequence = 10
        self.lab.frame = self.jpeg(30)
        patcher = patch('backend.app.lab', self.lab)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    @staticmethod
    def jpeg(value: int) -> bytes:
        """Produce a distinguishable synthetic frame."""
        return cv2.imencode('.jpg', np.full((48, 64, 3), value, np.uint8))[1].tobytes()

    def test_fresh_frame_and_no_backlog(self) -> None:
        response = self.client.get('/api/camera/frame?epoch=7')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['x-frame-sequence'], '10')
        self.assertEqual(response.headers['cache-control'], 'no-store')
        self.assertEqual(response.content, self.lab.frame)
        self.assertEqual(self.client.get('/api/camera/frame?epoch=7&after=10').status_code, 204)
        self.lab.frame_sequence = 15
        self.lab.frame = self.jpeg(200)
        response = self.client.get('/api/camera/frame?epoch=7&after=10')
        self.assertEqual(response.headers['x-frame-sequence'], '15')
        self.assertEqual(response.content, self.lab.frame)

    def test_source_epoch_and_stop_guards(self) -> None:
        self.assertEqual(self.client.get('/api/camera/frame?epoch=6').status_code, 204)
        self.lab.static_image = True
        self.assertEqual(self.client.get('/api/camera/frame?epoch=7').status_code, 204)
        self.lab.static_image = False
        self.lab.video_file = MagicMock()
        self.assertEqual(self.client.get('/api/camera/frame?epoch=7').status_code, 204)
        self.lab.video_file = None
        self.lab.camera_stop.set()
        self.assertEqual(self.client.get('/api/camera/frame?epoch=7').status_code, 204)
        self.lab.camera_stop.clear()
        self.lab.orientation_epoch = 8
        self.lab.frame_sequence = 16
        self.assertEqual(self.client.get('/api/camera/frame?epoch=7').status_code, 204)
        self.assertEqual(self.client.get('/api/camera/frame?epoch=8').status_code, 200)

    def test_existing_single_tracker_preview(self) -> None:
        self.lab.tracking = True
        self.lab.track_frame = self.jpeg(120)
        response = self.client.get('/api/camera/frame?epoch=7')
        self.assertEqual(response.content, self.lab.track_frame)
