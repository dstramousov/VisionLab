"""Verify semantic subsystem routing without CUDA or physical cameras."""
import json
import unittest
from unittest.mock import Mock, patch

from backend.app import Lab
from backend.commands import parse_local
from backend.detection import DetectionRequest, DetectorSchedule
from backend.dialog import Command, guard_subsystem, parse_command, router_prompt


class SystemRoutingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lab = Lab()
        self.lab.settings.save_observations = False
        self.lab.process = Mock()
        self.lab.process.poll.return_value = None
        self.lab.detector_process = Mock()
        self.lab.detector_process.poll.return_value = None
        self.lab.frame = b'frame'
        self.lab.detector_config = DetectorSchedule(request=DetectionRequest(classes=['person', 'bottle']))

    def route(self, text: str, action: str) -> dict:
        """Exercise the real router with an intentionally controlled model result."""
        lab = self.lab
        with patch.object(lab, 'ready', return_value=True), patch('backend.app.threading.Thread') as thread:
            lab.submit_dialog(text)
            args = thread.call_args.kwargs['args']
            target = thread.call_args.kwargs['target']
        with patch.object(lab, 'ready', return_value=True), patch('backend.app.requests.post') as post:
            post.return_value.json.return_value = {'choices': [{'finish_reason': 'stop', 'message': {
                'content': json.dumps({'action': action})}}]}
            target(*args)
            return post.call_args.kwargs['json']

    def test_reported_motion_misroutes_are_recovered(self) -> None:
        for text, wrong, expected in (
            ('Включи только автодетекцию движения в кадре', 'detection_on', 'motion_only'),
            ('включи только Motion движения в кадре', 'auto_on', 'motion_only'),
            ('Следи за движением, обнаруживай изменения в кадре', 'auto_on', 'motion_on'),
            ('Включи детектор движения OpenCV.', 'detection_on', 'motion_on'),
            ('Увімкни детектор руху', 'detection_on', 'motion_on'),
            ('Detect motion', 'detection_on', 'motion_on'),
        ):
            with self.subTest(text=text):
                self.lab.motion.enabled = False
                self.assertIsNone(parse_local(text))
                self.route(text, wrong)
                self.assertTrue(self.lab.motion.enabled)
                self.assertIsNone(self.lab.detector_auto)
                self.assertFalse(self.lab.auto)
                self.assertEqual(self.lab.last_command_route['selected'], expected)
                self.assertEqual(self.lab.last_command_route['proposed'], wrong)
                self.assertFalse(self.lab.busy)

    def test_motion_only_preserves_engines_and_classes(self) -> None:
        lab = self.lab
        model, detector, frame = lab.process, lab.detector_process, lab.frame
        schedule = lab.configured_detection()
        lab.detector_auto = schedule
        lab.auto = True
        lab.tracking = True
        lab.motion.settings.threshold = 42
        lab.rule.arm(schedule, lab.orientation_epoch, 5.0, True)
        lab.scene_rule_enabled = True
        self.route('Включи только Motion', 'motion_on')
        self.assertTrue(lab.motion.enabled)
        self.assertEqual(lab.motion.settings.threshold, 42)
        self.assertFalse(lab.auto)
        self.assertFalse(lab.tracking)
        self.assertFalse(lab.multi_tracking_enabled)
        self.assertIsNone(lab.detector_auto)
        self.assertIsNone(lab.rule.schedule)
        self.assertFalse(lab.scene_rule_enabled)
        self.assertIs(lab.process, model)
        self.assertIs(lab.detector_process, detector)
        self.assertIs(lab.frame, frame)
        self.assertEqual(lab.configured_detection(), schedule)

    def test_plain_motion_does_not_stop_other_analyzers(self) -> None:
        lab = self.lab
        lab.detector_auto = lab.configured_detection()
        lab.auto = True
        self.route('Включи детектор движения OpenCV', 'motion_on')
        self.assertTrue(lab.motion.enabled)
        self.assertTrue(lab.auto)
        self.assertIsNotNone(lab.detector_auto)
        self.route('Выключи Motion', 'motion_off')
        self.assertFalse(lab.motion.enabled)
        self.assertTrue(lab.auto)
        self.assertIsNotNone(lab.detector_auto)

    def test_missing_frame_fails_before_exclusive_mutation(self) -> None:
        lab = self.lab
        lab.frame = None
        lab.auto = True
        lab.detector_auto = lab.configured_detection()
        self.route('Включи только Motion', 'motion_only')
        self.assertTrue(lab.auto)
        self.assertIsNotNone(lab.detector_auto)
        self.assertFalse(lab.motion.enabled)
        self.assertEqual(lab.last_command_route['outcome'], 'rejected')

    def test_bare_toggle_and_prohibition_do_not_mutate(self) -> None:
        lab = self.lab
        lab.motion.enabled = True
        for text in ('выключи', 'не выключай Motion'):
            self.route(text, 'motion_off')
            self.assertTrue(lab.motion.enabled)
            self.assertIn('Уточните', lab.events[-1]['answer'])

    def test_state_comes_from_backend(self) -> None:
        lab = self.lab
        lab.motion.enabled = True
        payload = self.route('Какие объекты ты сейчас ищешь?', 'dialogue')
        state = json.loads(payload['messages'][-1]['content'])['state']
        self.assertTrue(state['motion_enabled'])
        self.assertFalse(state['detector_running'])
        self.assertEqual(state['detector_classes'], ['person', 'bottle'])
        self.assertIn('Motion (OpenCV): вкл.', lab.events[-1]['answer'])
        self.assertIn('детекция выключена', lab.events[-1]['answer'])
        self.assertIn('person, bottle', lab.events[-1]['answer'])
        self.assertIn('motion_only', payload['messages'][0]['content'])
        self.route('Привет! Что ты умеешь?', 'dialogue')
        self.assertIn('мультимодальная', lab.events[-1]['answer'])

    def test_event_rule_and_tracking_controls(self) -> None:
        lab = self.lab
        with patch.object(lab, 'detector_ready', return_value=True):
            with self.assertRaises(RuntimeError):
                lab.execute_dialog(Command(action='rule_on'), 'enable event rule')
            lab.execute_dialog(Command(action='motion_on'), 'enable motion')
            lab.execute_dialog(Command(action='rule_on'), 'enable event rule')
            self.assertIsNotNone(lab.rule.schedule)
            self.assertFalse(lab.scene_rule_enabled)
            lab.execute_dialog(Command(action='rule_off'), 'stop event rule')
            self.assertIsNone(lab.rule.schedule)
            self.assertTrue(lab.motion.enabled)
        lab.detector_auto = lab.configured_detection()
        lab.tracking = True
        lab.execute_dialog(Command(action='tracking_off'), 'disable tracking')
        self.assertFalse(lab.tracking)
        self.assertFalse(lab.multi_tracking_enabled)
        self.assertIsNotNone(lab.detector_auto)
        lab.execute_dialog(Command(action='tracking_on'), 'enable tracking')
        self.assertTrue(lab.multi_tracking_enabled)

    def test_observation_stop_leaves_camera_and_engines(self) -> None:
        lab = self.lab
        lab.detector_auto = lab.configured_detection()
        lab.motion.enabled = True
        lab.auto = True
        model, detector = lab.process, lab.detector_process
        lab.execute_dialog(Command(action='observation_stop'), 'Останови всё наблюдение')
        self.assertFalse(lab.motion.enabled)
        self.assertFalse(lab.auto)
        self.assertIsNone(lab.detector_auto)
        self.assertIsNotNone(lab.frame)
        self.assertIs(lab.process, model)
        self.assertIs(lab.detector_process, detector)

    def test_camera_stop_does_not_join_under_router_lock(self) -> None:
        lab = self.lab
        lab.camera_thread = Mock()
        lab.execute_dialog(Command(action='camera_off'), 'выключи камеру')
        lab.camera_thread.join.assert_not_called()
        self.assertIsNone(lab.frame)
        self.assertTrue(lab.camera_stop.is_set())
        self.assertIsNotNone(lab.process)

    def test_new_actions_strict_and_catalog_present(self) -> None:
        for action in ('motion_on', 'motion_off', 'motion_only', 'system_status', 'capabilities',
                       'camera_on', 'camera_off', 'tracking_on', 'tracking_off', 'rule_on',
                       'rule_off', 'observation_stop'):
            with self.subTest(action=action):
                self.assertEqual(parse_command(json.dumps({'action': action})).action, action)
                with self.assertRaises(ValueError):
                    parse_command(json.dumps({'action': action, 'add': []}))
        self.assertIn('OpenCV', router_prompt())
        self.assertEqual(guard_subsystem(Command(action='motion_only'), 'Включи сенсор').action, 'clarify')
        self.assertEqual(guard_subsystem(Command(action='motion_only'), 'Ищи только бутылки').action, 'clarify')
        self.assertEqual(guard_subsystem(Command(action='observation_stop'), 'Останови анализ').action, 'clarify')
        self.assertEqual(guard_subsystem(Command(action='detection_on'), 'Пожалуйста, включи обнаружение движения на видео').action, 'clarify')
