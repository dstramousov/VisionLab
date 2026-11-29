"""Exercise MP4 playback and source lifecycles with actual decoded frames."""
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app import Lab, app
from backend.detection import DetectionRequest


class VideoTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.lab = Lab()
        self.lab.settings.save_observations = False
        for target, value in (('backend.app.DATA', self.root), ('backend.app.lab', self.lab)):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.addCleanup(self.lab.shutdown.set)
        self.addCleanup(self.close_video)
        # Distinct luminances allow verification of seek accuracy after JPEG encoding.
        path = self.root / 'original.mp4'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (96, 64))
        if not writer.isOpened():
            self.skipTest('OpenCV MP4 encoder unavailable')
        try:
            for n in range(12):
                writer.write(np.full((64, 96, 3), 15 + n * 18, dtype=np.uint8))
        finally:
            writer.release()
        self.original = path
        self.content = path.read_bytes()

    def close_video(self) -> None:
        with self.lab.lock:
            self.lab.close_video()

    def load(self) -> dict:
        self.assertEqual(self.client.post('/api/video?name=sample.mp4', content=self.content).status_code, 200)
        return self.state()

    def state(self) -> dict:
        return self.client.get('/api/video/state').json()

    def command(self, action: str, **value: float) -> None:
        self.assertEqual(self.client.post(f'/api/video/control/{action}', json=value).status_code, 200)

    def assert_frame(self, index: int) -> None:
        state = self.state()
        self.assertEqual(state['frame'], index)
        response = self.client.get('/api/video/frame', params={'id': state['id'], 'frame': index})
        self.assertEqual(response.status_code, 200)
        image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
        self.assertAlmostEqual(float(image.mean()), 15 + index * 18, delta=8)
        self.assertEqual(response.content, self.lab.frame)

    def wait_for(self, predicate, timeout: float = 3.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate(self.state()):
                return
            time.sleep(0.025)
        self.fail(f'Playback condition not met: {self.state()}')

    def test_load_seek_step_stop(self) -> None:
        state = self.load()
        self.assertFalse(state['playing'])
        self.assertEqual(state['frames'], 12)
        self.assertEqual(state['size'], [96, 64])
        self.assertAlmostEqual(state['duration'], 1.2)
        self.assert_frame(0)
        self.command('seek', frame=7)
        self.assert_frame(7)
        self.assertEqual(self.client.get('/api/video/frame', params={'id': state['id'], 'frame': 0}).status_code, 404)
        self.command('previous')
        self.assert_frame(6)
        self.command('next')
        self.assert_frame(7)
        self.command('seek', frame=999)
        self.assert_frame(11)
        self.command('stop')
        self.assert_frame(0)
        self.assertEqual(self.client.get('/api/image').status_code, 404)
        status = self.client.get('/api/status').json()
        self.assertFalse(status['camera_active'])
        self.assertFalse(status['camera'])
        self.assertTrue(status['source_ready'])

    def test_play_pause_eof_and_restart(self) -> None:
        self.load()
        self.command('rate', rate=2)
        self.command('play')
        self.wait_for(lambda s: s['frame'] >= 2)
        self.command('pause')
        position = self.state()['frame']
        time.sleep(0.15)
        self.assert_frame(position)
        self.command('play')
        self.wait_for(lambda s: not s['playing'] and s['frame'] == 11)
        self.assert_frame(11)
        self.command('play')
        self.wait_for(lambda s: s['playing'] and s['frame'] < 11)
        self.command('stop')
        self.assert_frame(0)

    def test_seek_invalidates_detection_and_focus(self) -> None:
        self.load()
        self.lab.detection = {'revision': self.lab.detection_revision}
        self.lab.detection_frame = self.lab.frame
        self.lab.focus = {'target': 'person'}
        self.lab.tracking = True
        self.lab.previous_frame = self.lab.frame
        old_revision = self.lab.detection_revision
        old_frame = self.lab.frame
        self.command('seek', frame=3)
        self.assertFalse(self.lab.tracking)
        self.assertIsNone(self.lab.focus)
        self.assertIsNone(self.lab.previous_frame)
        self.assertIsNone(self.lab.detection)
        response = MagicMock()
        response.json.return_value = {'detections': [], 'device': 'cpu'}
        with patch('backend.app.requests.post', return_value=response):
            self.lab.detect(DetectionRequest(classes=['person']), old_frame, 'old', old_revision,
                            self.lab.settings)
        self.assertIsNone(self.lab.detection)
        self.assert_frame(3)

    def test_manual_detection_uses_exact_media_frame(self) -> None:
        self.load()
        self.command('seek', frame=4)
        frame = self.lab.frame
        response = MagicMock()
        response.json.return_value = {'detections': [], 'device': 'cpu'}
        with patch.object(self.lab, 'detector_ready', return_value=True), \
                patch('backend.app.requests.post', return_value=response):
            self.lab.submit_detection(DetectionRequest(classes=['person']))
            deadline = time.monotonic() + 2
            while self.lab.detector_busy and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertIsNotNone(self.lab.detection)
        self.assertEqual(self.lab.detection['video_frame'], 4)
        self.assertAlmostEqual(self.lab.detection['video_position'], 0.4)
        self.assertEqual(self.client.get('/api/detect/frame').content, frame)

    def test_reject_bad_upload_preserve_source_and_remove_temp(self) -> None:
        state = self.load()
        self.assertEqual(self.client.post('/api/video?name=bad.mp4', content=b'not mp4').status_code, 415)
        self.assertEqual(self.state()['id'], state['id'])
        self.assertEqual(len(list(self.root.glob('video-*.mp4'))), 1)
        with patch('backend.app.MAX_VIDEO_BYTES', 16):
            self.assertEqual(self.client.post('/api/video?name=big.mp4', content=self.content).status_code, 413)
        self.assertEqual(len(list(self.root.glob('video-*.mp4'))), 1)
        self.assertEqual(self.client.post('/api/video?name=bad.mp4', content=b'\x00\x00\x00\x18ftyp' + b'\x00' * 16).status_code, 422)
        self.assertEqual(len(list(self.root.glob('video-*.mp4'))), 1)
        self.assertTrue(self.original.is_file())
        self.assertEqual(self.client.post('/api/video/clear').status_code, 200)
        self.assertIsNone(self.state())
        self.assertFalse(list(self.root.glob('video-*.mp4')))
        self.assertTrue(self.original.is_file())

    def test_replace_video_with_photo_and_preserve_engines(self) -> None:
        self.load()
        model, detector = MagicMock(), MagicMock()
        self.lab.process, self.lab.detector_process = model, detector
        jpeg = cv2.imencode('.jpg', np.zeros((32, 32, 3), dtype=np.uint8))[1].tobytes()
        self.assertEqual(self.client.post('/api/image', content=jpeg).status_code, 200)
        self.assertTrue(self.lab.static_image)
        self.assertIsNone(self.state())
        self.assertFalse(list(self.root.glob('video-*.mp4')))
        self.assertIs(self.lab.process, model)
        self.assertIs(self.lab.detector_process, detector)
        self.load()
        self.assertFalse(self.lab.static_image)
        self.assertIs(self.lab.process, model)
        self.assertIs(self.lab.detector_process, detector)

    def test_auto_detection_only_while_playing(self) -> None:
        import threading
        self.load()
        schedule = {'request': {'classes': ['person']}, 'interval': 0.5}
        with patch.object(self.lab, 'detector_ready', return_value=True), \
                patch.object(self.lab, 'submit_detection') as submit:
            self.assertEqual(self.client.post('/api/detect/auto', json=schedule).status_code, 200)
            worker = threading.Thread(target=self.lab.loop, daemon=True)
            worker.start()
            try:
                time.sleep(0.3)
                submit.assert_not_called()
                self.command('play')
                self.wait_for(lambda s: submit.called)
                self.command('pause')
                with self.lab.lock:
                    calls = submit.call_count
                time.sleep(0.35)
                self.assertEqual(submit.call_count, calls)
            finally:
                self.lab.shutdown.set()
                worker.join(2)

    def test_question_and_stream_use_current_video_frame(self) -> None:
        import asyncio
        from backend.app import stream

        state = self.load()
        self.command('seek', frame=5)
        expected = self.lab.frame
        with patch.object(self.lab, 'ready', return_value=True), patch('backend.app.threading.Thread') as thread:
            self.lab.submit('What is visible?', 'question')
            self.assertEqual(thread.call_args.kwargs['args'][2], expected)
        self.lab.busy = False

        async def first_frame() -> bytes:
            iterator = stream(state['id']).body_iterator
            try:
                return await anext(iterator)
            finally:
                await iterator.aclose()

        chunk = asyncio.run(first_frame())
        self.assertEqual(chunk, b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + expected + b'\r\n')
