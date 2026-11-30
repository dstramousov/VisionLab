"""Check coordinate conversion and tracker invalidation."""
import unittest
import threading
import time
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
from backend.tracking import pixel_box
from backend.app import Lab


class TrackingTest(unittest.TestCase):
    def test_full_frame(self) -> None:
        self.assertEqual(pixel_box([0, 0, 1000, 1000], 640, 480), (0, 0, 640, 480))

    def test_subregion(self) -> None:
        self.assertEqual(pixel_box([250, 500, 750, 1000], 640, 480), (160, 240, 320, 240))

    def test_reset(self) -> None:
        lab = Lab()
        lab.tracking = True
        lab.track_job = object()
        epoch = lab.track_epoch
        lab.reset_tracking()
        self.assertFalse(lab.tracking)
        self.assertIsNone(lab.track_job)
        self.assertEqual(lab.track_epoch, epoch + 1)

    def test_slow_focus_worker_does_not_hold_state_lock(self) -> None:
        lab = Lab()
        lab.settings.save_observations = False
        image = np.zeros((100, 200, 3), np.uint8)
        jpeg = cv2.imencode('.jpg', image)[1].tobytes()
        lab.focus = {'target': 'cup', 'state': 'initializing', 'directed': True}
        lab.tracking = True
        lab.track_job = (jpeg, [0, 0, 500, 500], time.monotonic())
        lab.focus_input = (lab.track_epoch, image, jpeg, 'stamp', time.monotonic())
        entered, release = threading.Event(), threading.Event()
        tracker = MagicMock()
        def slow_update(frame: np.ndarray) -> tuple:
            entered.set()
            release.wait(2)
            return True, (5, 6, 20, 30)
        tracker.update.side_effect = slow_update
        stop, wakeup = lab.focus_worker_stop, lab.focus_wakeup
        worker = threading.Thread(target=lab.focus_worker_loop, args=(stop, wakeup), daemon=True)
        with patch('backend.app.create_tracker', return_value=tracker):
            worker.start()
            wakeup.set()
            try:
                self.assertTrue(entered.wait(1))
                acquired = lab.lock.acquire(timeout=.2)
                self.assertTrue(acquired)
                if acquired:
                    try:
                        lab.reset_tracking()
                    finally:
                        lab.lock.release()
            finally:
                stop.set()
                release.set()
                wakeup.set()
                worker.join(2)
        self.assertIsNone(lab.live_sample)
        self.assertFalse(lab.tracking)

    def test_focus_overlay_uses_recent_sample_only(self) -> None:
        lab = Lab()
        lab.tracking = True
        lab.focus = {'target': 'cup', 'state': 'tracking'}
        lab.live_sample = (b'jpeg', 'stamp', (10, 20, 30, 40), 100, 100)
        lab.focus_sample_at = time.monotonic()
        self.assertEqual(lab.focus_overlay()['box'], [.1, .2, .4, .6])
        lab.focus_sample_at -= 1
        self.assertIsNone(lab.focus_overlay())
