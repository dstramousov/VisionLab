"""Verify motion transitions, independent operation and source discontinuities."""
import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app import Lab, app
from backend.motion import MotionSensor


def scene(x: int | None = None, light: int = 30) -> np.ndarray:
    """Return a constant background with an optional moving rectangle."""
    image = np.full((120, 240, 3), light, np.uint8)
    if x is not None:
        image[35:85, x:x+35] = 220
    return image


class MotionTest(unittest.TestCase):
    def test_start_end_and_global_light(self) -> None:
        sensor = MotionSensor(enabled=True)
        self.assertIsNone(sensor.sample(scene(), 1, 1, 0))
        self.assertIsNone(sensor.sample(scene(light=80), 2, 1, .11))
        self.assertEqual(sensor.boxes, [])
        self.assertIsNone(sensor.sample(scene(20, 80), 3, 1, .22))
        self.assertEqual(sensor.sample(scene(35, 80), 4, 1, .33), 'start')
        self.assertTrue(sensor.active)
        self.assertTrue(sensor.boxes)
        self.assertIsNone(sensor.sample(scene(35, 80), 5, 1, .44))
        self.assertEqual(sensor.sample(scene(35, 80), 6, 1, 1.05), 'end')
        self.assertFalse(sensor.active)
        self.assertIsNone(sensor.sample(scene(160), 7, 2, 1.2))
        self.assertEqual(sensor.boxes, [])

    def test_motion_only_packet_and_photo_rejection(self) -> None:
        lab = Lab()
        lab.settings.save_observations = False
        lab.frame = cv2.imencode('.jpg', scene())[1].tobytes()
        with patch('backend.app.lab', lab):
            client = TestClient(app)
            self.addCleanup(client.close)
            lab.static_image = True
            self.assertEqual(client.post('/api/motion', json={'enabled': True}).status_code, 409)
            lab.static_image = False
            self.assertEqual(client.post('/api/motion', json={'enabled': True}).status_code, 200)
            self.assertIsNone(lab.process)
            self.assertIsNone(lab.detector_process)
            for index, image in enumerate((scene(), scene(20), scene(40))):
                lab.frame_sequence += 1
                lab.update_motion(image, index * .12)
            self.assertEqual(lab.events[-1]['transition'], 'start')
            response = client.get('/api/detect/live')
            length = int.from_bytes(response.content[:4], 'big')
            packet = json.loads(response.content[4:4+length])
            self.assertEqual(packet['detections'], [])
            self.assertTrue(packet['motion']['active'])
            self.assertEqual(response.content[4+length:], lab.frame)
            self.assertEqual(client.post('/api/motion', json={'enabled': False}).status_code, 200)
            self.assertEqual(client.get('/api/detect/live').status_code, 204)

    def test_real_video_motion_and_seek_reset(self) -> None:
        lab = Lab()
        lab.settings.save_observations = False
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), patch('backend.app.lab', lab):
            path = Path(directory) / 'motion.mp4'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (240, 120))
            if not writer.isOpened():
                self.skipTest('MP4 encoder unavailable')
            try:
                for i in range(35):
                    writer.write(scene(20 + min(i, 10) * 10))
            finally:
                writer.release()
            with TestClient(app) as client:
                try:
                    self.assertEqual(client.post('/api/video?name=motion.mp4', content=path.read_bytes()).status_code, 200)
                    self.assertEqual(client.post('/api/motion', json={'enabled': True}).status_code, 200)
                    self.assertEqual(client.post('/api/video/control/play', json={}).status_code, 200)
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline and not any(e.get('transition') == 'end' for e in lab.events):
                        time.sleep(.025)
                    self.assertEqual([e['transition'] for e in lab.events if e['kind']=='motion'], ['start', 'end'])
                    self.assertEqual(client.post('/api/video/control/seek', json={'frame': 3}).status_code, 200)
                    self.assertIsNone(lab.motion.previous)
                    self.assertFalse(lab.motion.active)
                    self.assertEqual(client.get('/api/detect/live').status_code, 204)
                finally:
                    lab.camera_off()
