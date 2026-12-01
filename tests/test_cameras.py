"""Exercise V4L2 discovery and capture selection without USB hardware."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
import unittest

import cv2

from backend.app import Lab, Settings
from backend.cameras import discover, find_camera, parse_modes, select_format
from backend.dialog import parse_command
from backend.dispatcher import EventType

SONY = """ioctl: VIDIOC_ENUM_FMT
    Type: Video Capture
    [0]: 'GRBG' (8-bit Bayer)
        Size: Discrete 640x480
            Interval: Discrete 0.017s (60.000 fps)
    [1]: 'YUYV' (YUYV 4:2:2)
        Size: Discrete 640x480
            Interval: Discrete 0.017s (60.000 fps)
            Interval: Discrete 0.033s (30.000 fps)
        Size: Discrete 320x240
            Interval: Discrete 0.005s (187.000 fps)
"""
GENERAL = """ioctl: VIDIOC_ENUM_FMT
    Type: Video Capture
    [0]: 'MJPG' (Motion-JPEG)
        Size: Discrete 1920x1080
            Interval: Discrete 0.033s (30.000 fps)
            Interval: Discrete 0.033s (30.000 fps)
        Size: Discrete 1280x720
            Interval: Discrete 0.033s (30.000 fps)
        Size: Discrete 640x480
            Interval: Discrete 0.033s (30.000 fps)
    [1]: 'YUYV' (YUYV 4:2:2)
        Size: Discrete 640x480
            Interval: Discrete 0.033s (30.000 fps)
"""


class CameraTest(unittest.TestCase):
    def test_modes(self) -> None:
        """Deduplicate modes and select the preferred advertised format."""
        sony = {'modes': parse_modes(SONY)}
        general = {'modes': parse_modes(GENERAL)}
        self.assertEqual(len(general['modes']), 3)
        self.assertEqual(select_format(sony, 640, 480, 60), 'YUYV')
        self.assertEqual(select_format(sony, 320, 240, 187), 'YUYV')
        self.assertEqual(select_format(general, 1920, 1080, 30), 'MJPG')
        self.assertEqual(select_format(general, 640, 480, 30), 'MJPG')
        with self.assertRaises(RuntimeError):
            select_format(general, 1920, 1080, 60)
        self.assertEqual(parse_modes('Type: Metadata Capture'), [])

    def test_discover_and_replug(self) -> None:
        """Keep an alias stable across renumbering and exclude metadata nodes."""
        with TemporaryDirectory() as tmp:
            dev = Path(tmp) / 'dev'
            aliases = dev / 'v4l/by-id'
            aliases.mkdir(parents=True)
            sysfs = Path(tmp) / 'sys'
            sysfs.mkdir()
            for i in range(3):
                (dev / f'video{i}').touch()
            sony = aliases / 'sony-video-index0'
            general = aliases / 'general-video-index0'
            sony.symlink_to(dev / 'video0')
            general.symlink_to(dev / 'video1')
            (aliases / 'general-video-index1').symlink_to(dev / 'video2')

            def query(args: list[str]) -> tuple[str, str]:
                node = Path(args[-1] if args[0] == 'udevadm' else args[-2])
                if node == sony.resolve():
                    return ('ID_MODEL_FROM_DATABASE=Sony PlayStation Eye\nID_V4L_CAPABILITIES=:capture:', '') if args[0] == 'udevadm' else (SONY, '')
                if node == general.resolve():
                    return ('ID_V4L_PRODUCT=GENERAL WEBCAM: GENERAL WEBCAM\nID_V4L_CAPABILITIES=:capture:', '') if args[0] == 'udevadm' else (GENERAL, '')
                return ('ID_V4L_CAPABILITIES=:metadata:', '') if args[0] == 'udevadm' else ('Type: Metadata Capture', '')

            with patch('backend.cameras.command_output', side_effect=query):
                devices = discover(dev, sysfs)
                self.assertEqual({c['name'] for c in devices}, {'Sony PlayStation Eye', 'GENERAL WEBCAM'})
                self.assertEqual(find_camera(devices, str(dev / 'video1'))['id'], str(general))
                (dev / 'video1').rename(dev / 'video5')
                general.unlink()
                general.symlink_to(dev / 'video5')
                devices = discover(dev, sysfs)
                self.assertEqual(find_camera(devices, str(general))['device'], str(dev / 'video5'))
                (dev / 'video5').unlink()
                self.assertIsNone(find_camera(discover(dev, sysfs), str(general)))

    def test_permission_error(self) -> None:
        """Show a named inaccessible device rather than claim it is usable."""
        with TemporaryDirectory() as tmp:
            dev = Path(tmp)
            (dev / 'video0').touch()
            with patch('backend.cameras.command_output', side_effect=[
                ('ID_V4L_PRODUCT=USB Camera\nID_V4L_CAPABILITIES=:capture:', ''),
                ('', 'Permission denied'),
            ]):
                camera = discover(dev, dev)[0]
            self.assertEqual(camera['name'], 'USB Camera')
            with self.assertRaisesRegex(RuntimeError, 'Permission denied'):
                select_format(camera, 640, 480, 30)

    def test_capture_uses_mjpg(self) -> None:
        """Pass the persistent node and negotiated format to OpenCV."""
        lab = Lab()
        camera = {'id': '/dev/v4l/by-id/general-video-index0', 'device': '/dev/video1',
                  'name': 'GENERAL WEBCAM', 'modes': parse_modes(GENERAL), 'error': ''}
        settings = Settings(**{**lab.settings.model_dump(), 'camera': camera['id'],
                               'width': 1920, 'height': 1080, 'fps': 30})
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.side_effect = lambda key: {cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*'MJPG'),
                                           cv2.CAP_PROP_FRAME_WIDTH: 1920, cv2.CAP_PROP_FRAME_HEIGHT: 1080,
                                           cv2.CAP_PROP_FPS: 30}[key]
        lab.camera_stop.set()
        with patch.object(lab.cameras, 'list', return_value=[camera]), patch('backend.app.cv2.VideoCapture', return_value=cap) as open_camera:
            lab.capture(settings)
        open_camera.assert_called_once_with(camera['id'], cv2.CAP_V4L2)
        cap.set.assert_any_call(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.release.assert_called_once()
        self.assertIsNone(lab.camera_actual)

    def test_camera_event_source(self) -> None:
        """Attach source ID to current camera events, not stale ones or photos."""
        lab = Lab()
        lab.camera_actual = {'id': '/dev/v4l/by-id/sony-video-index0'}
        event = lab.publish_event(EventType.MOTION_START, {'captured': 'now'})
        self.assertEqual(event['camera_id'], lab.camera_actual['id'])
        event = lab.publish_event(EventType.ANALYSIS_COMPLETED, {'captured': 'old'}, -1)
        self.assertIsNone(event['camera_id'])
        lab.static_image = True
        event = lab.publish_event(EventType.ANALYSIS_COMPLETED, {'captured': 'photo'})
        self.assertNotIn('camera_id', event)

    def test_clarification_default(self) -> None:
        """Recover the exact router failure without accepting other extra fields."""
        self.assertTrue(parse_command('{"action":"clarify"}').message)
        with self.assertRaises(ValueError):
            parse_command('{"action":"clarify","message":7}')
        with self.assertRaises(ValueError):
            parse_command('{"action":"clarify","target":"bad"}')
