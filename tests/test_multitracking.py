"""Verify synchronized tracking without model weights or a physical camera."""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app import Lab, app
from backend.detection import DetectionRequest, DetectorSchedule
from backend.multitracking import MultiTracker, gray_frame


def scene(offset: int = 0) -> np.ndarray:
    """Construct two textured objects with known independent translations."""
    image = np.zeros((180, 320, 3), np.uint8)
    rng = np.random.default_rng(15)
    first = rng.integers(0, 256, (60, 60, 3), dtype=np.uint8)
    second = rng.integers(0, 256, (60, 50, 3), dtype=np.uint8)
    image[40:100, 30+offset:90+offset] = first
    image[80:140, 220-offset:270-offset] = second
    return image


def detections(offset: int = 0) -> list[dict]:
    """Ground-truth normalized detection rectangles for the synthetic frame."""
    return [{'label': 'person', 'confidence': .9, 'box': [(30+offset)/320, 40/180, (90+offset)/320, 100/180]},
            {'label': 'person', 'confidence': .8, 'box': [(220-offset)/320, 80/180, (270-offset)/320, 140/180]}]


class MultiTrackingTest(unittest.TestCase):
    def test_motion_and_ids(self) -> None:
        tracker = MultiTracker()
        tracker.advance(scene(), 1, 1., 2.)
        tracker.reconcile(gray_frame(scene()), 1, detections(), 1.)
        ids = [item['track_id'] for item in tracker.packet()]
        self.assertEqual(len(set(ids)), 2)
        for i in range(1, 6):
            tracker.advance(scene(i*3), i+1, 1+i*.03, 2.)
        for item, truth in zip(tracker.packet(), detections(15)):
            self.assertAlmostEqual(item['box'][0], truth['box'][0], delta=.015)
        tracker.reconcile(gray_frame(scene(15)), 6, list(reversed(detections(15))), 1.2)
        self.assertEqual([item['track_id'] for item in tracker.packet()], ids)
        tracker.reconcile(gray_frame(scene(15)), 6, [], 1.3)
        self.assertEqual(len(tracker.packet()), 2)
        tracker.reconcile(gray_frame(scene(15)), 6, [], 1.4)
        self.assertEqual(tracker.packet(), [])
        tracker.reconcile(gray_frame(scene(15)), 6, detections(15), 1.5)
        self.assertTrue(set(ids).isdisjoint(item['track_id'] for item in tracker.packet()))

    def test_delayed_detection_is_aligned(self) -> None:
        tracker = MultiTracker()
        tracker.advance(scene(9), 4, 1., 2.)
        tracker.reconcile(gray_frame(scene()), 1, detections(), 1.)
        self.assertEqual(len(tracker.packet()), 2)
        for item, truth in zip(tracker.packet(), detections(9)):
            self.assertAlmostEqual(item['box'][0], truth['box'][0], delta=.015)
        tracker.advance(scene(9), 5, 4., 2.)
        self.assertEqual(tracker.packet(), [])
        tracker.reset()
        tracker.reconcile(gray_frame(scene()), 1, detections(), 4.)
        self.assertEqual(tracker.packet(), [])

    def test_atomic_packet_and_stop(self) -> None:
        lab = Lab()
        lab.frame = cv2.imencode('.jpg', scene())[1].tobytes()
        lab.detector_auto = DetectorSchedule(request=DetectionRequest(classes=['person']), interval=.1)
        lab.frame_sequence = 1
        lab.live_revision = 7
        lab.multi_tracker.advance(scene(), 1, 1., 2.)
        lab.multi_tracker.reconcile(gray_frame(scene()), 1, detections(), 1.)
        with patch('backend.app.lab', lab):
            client = TestClient(app)
            self.addCleanup(client.close)
            response = client.get('/api/detect/live')
            self.assertEqual(response.status_code, 200)
            length = int.from_bytes(response.content[:4], 'big')
            packet = json.loads(response.content[4:4+length])
            self.assertEqual(packet['counts'], {'person': 2})
            self.assertEqual(response.content[4+length:], lab.frame)
            self.assertEqual(client.get('/api/detect/live?after=7').status_code, 204)
            lab.frame_sequence += 1
            lab.live_revision += 1
            response = client.get('/api/detect/live?after=7')
            length = int.from_bytes(response.content[:4], 'big')
            self.assertEqual(json.loads(response.content[4:4+length])['detections'], [])
            self.assertEqual(client.post('/api/detect/auto/stop').status_code, 200)
            self.assertEqual(client.get('/api/detect/live').status_code, 204)
            self.assertEqual(lab.multi_tracker.packet(), [])

    def test_video_advances_while_detector_waits(self) -> None:
        """A slow detector must not block decoding or publish a pre-seek result."""
        import threading
        import time
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import MagicMock
        from backend.video import VideoCommand, VideoPlayback

        lab = Lab()
        lab.settings.save_observations = False
        entered, release = threading.Event(), threading.Event()
        response = MagicMock()
        response.json.return_value = {'detections': detections(), 'device': 'mock'}

        def slow_detector(*args, **kwargs):
            entered.set()
            if not release.wait(3):
                raise RuntimeError('Test detector timeout')
            return response

        def wait_for(predicate) -> None:
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                with lab.lock:
                    if predicate():
                        return
                time.sleep(.01)
            self.fail('Playback/detector condition timed out')

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'moving.mp4'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (320, 180))
            if not writer.isOpened():
                self.skipTest('OpenCV MP4 encoder unavailable')
            try:
                for i in range(30):
                    writer.write(scene(i))
            finally:
                writer.release()
            playback = VideoPlayback(path, 'moving.mp4')
            with patch.object(lab, 'detector_ready', return_value=True), \
                    patch('backend.app.requests.post', side_effect=slow_detector), \
                    patch('backend.app.lab', lab):
                client = TestClient(app)
                worker = threading.Thread(target=lab.loop, daemon=True)
                try:
                    lab.load_video(playback)
                    self.assertEqual(client.post('/api/detect/auto', json={
                        'request': {'classes': ['person']}, 'interval': 1.0}).status_code, 200)
                    lab.video_control('play', VideoCommand())
                    worker.start()
                    self.assertTrue(entered.wait(2))
                    with lab.lock:
                        first = playback.index
                    wait_for(lambda: playback.index >= first+3)
                    self.assertTrue(lab.detector_busy)
                    packet = client.get('/api/detect/live')
                    self.assertEqual(packet.status_code, 200)
                    length = int.from_bytes(packet.content[:4], 'big')
                    metadata = json.loads(packet.content[4:4+length])
                    self.assertGreaterEqual(metadata['video_frame'], first+3)
                    self.assertEqual(metadata['detections'], [])
                    lab.video_control('seek', VideoCommand(frame=10))
                    release.set()
                    wait_for(lambda: not lab.detector_busy)
                    self.assertIsNone(lab.detection)
                    self.assertEqual(lab.multi_tracker.packet(), [])
                    self.assertEqual(client.get('/api/detect/live').status_code, 204)
                    self.assertEqual(playback.index, 10)
                finally:
                    release.set()
                    lab.shutdown.set()
                    if worker.is_alive():
                        worker.join(3)
                    with lab.lock:
                        lab.close_video()
                    client.close()
