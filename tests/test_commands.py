"""Exercise the unified input without physical sensors or loaded models."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import app as service
from backend.commands import LocalCommand, parse_local
from backend.detection import DetectionRequest, DetectorSchedule


class UnifiedCommandTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.lab = service.Lab()
        self.lab.settings.save_observations = False
        stack = patch.multiple(service, lab=self.lab, DATA=self.path)
        stack.start()
        self.addCleanup(stack.stop)
        self.client = TestClient(service.app)
        self.addCleanup(self.client.close)
        self.schedule = DetectorSchedule(request=DetectionRequest(classes=['person'], confidence=.4))
        self.lab.detector_config = self.schedule

    def test_local_languages_and_questions(self) -> None:
        self.assertEqual(parse_local('Ищи людей, очки и руки.'),
                         LocalCommand('search', ('person', 'eyeglasses', 'hand')))
        self.assertEqual(parse_local('Додай до пошуку окуляри та пляшки'),
                         LocalCommand('add', ('eyeglasses', 'bottle')))
        self.assertEqual(parse_local('Detect computer monitor, keyboard'),
                         LocalCommand('search', ('monitor', 'keyboard')))
        self.assertIsNone(parse_local('Что ты видишь?'))
        self.assertIsNone(parse_local('Найди красную кружку'))
        with self.assertRaises(ValueError):
            parse_local('Ищи людей, а потом выключи камеру')

    def test_live_update_and_stale_result(self) -> None:
        self.lab.detector_auto = self.schedule
        self.lab.detector_busy = True
        old_revision = self.lab.detection_revision
        with patch.object(self.lab, 'ready', side_effect=AssertionError('Qwen must not be called')):
            self.assertEqual(self.client.post('/api/question', json={'text': 'Добавь к поиску очки'}).status_code, 200)
        self.assertEqual(self.lab.detector_auto.request.classes, ['person', 'eyeglasses'])
        self.assertTrue(self.lab.detector_busy)
        self.assertGreater(self.lab.detection_revision, old_revision)
        with patch('backend.app.requests.post') as post:
            post.return_value.json.return_value = {'detections': []}
            self.lab.detect(self.schedule.request, b'old', 'old', old_revision, self.lab.settings,
                            automatic=True)
        self.assertIsNone(self.lab.detection)
        self.assertFalse(self.lab.detector_busy)
        self.assertEqual(self.lab.detector_auto.request.classes, ['person', 'eyeglasses'])
        self.assertEqual(self.lab.events[-1]['executor'], 'local')

    def test_rule_config_restarts_cycle_not_rule(self) -> None:
        self.lab.rule.arm(self.schedule, self.lab.orientation_epoch, 5.0, True)
        self.lab.rule.begin_cycle()
        self.lab.rule.record_submission(8)
        self.lab.detector_auto = self.schedule
        self.lab.detector_busy = True
        self.lab.rule_job = True
        response = self.client.post('/api/detect/config', json={'confidence': .2, 'interval': .5})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.lab.rule.running)
        self.assertTrue(self.lab.rule.moving)
        self.assertTrue(self.lab.detector_busy)
        self.assertEqual(self.lab.rule.cycle.number, 2)
        self.assertEqual(self.lab.rule.cycle.submitted, 0)
        self.assertEqual(self.lab.rule.schedule, self.lab.detector_auto)
        self.assertEqual(self.lab.rule.schedule.request.confidence, .2)
        self.assertEqual(self.lab.rule.schedule.interval, .5)
        self.assertEqual(self.lab.rule.schedule.request.classes, ['person'])

    def test_local_busy_and_last_class_guard(self) -> None:
        self.lab.busy = True
        self.lab.pending = {'kind': 'question', 'pending': True}
        self.lab.duration = 2.3
        self.lab.submit_dialog('добавь к поиску кружки')
        self.assertEqual(self.lab.configured_detection().request.classes, ['person', 'cup'])
        self.assertTrue(self.lab.busy)
        self.assertTrue(self.lab.pending['pending'])
        self.assertEqual(self.lab.duration, 2.3)
        self.lab.submit_dialog('убери из поиска людей и кружки')
        self.assertEqual(self.lab.configured_detection().request.classes, ['person', 'cup'])
        self.assertIn('Нельзя удалить последний класс', self.lab.events[-1]['answer'])
        saved = DetectorSchedule.model_validate_json((self.path / 'detector-config.json').read_text())
        self.assertEqual(saved, self.lab.configured_detection())

    def test_search_start_stop_and_photo(self) -> None:
        self.lab.frame = b'frame'
        with patch.object(self.lab, 'detector_ready', return_value=True):
            self.lab.submit_dialog('ищи людей')
            self.assertIsNotNone(self.lab.detector_auto)
            self.lab.submit_dialog('останови автодетекцию')
            self.assertIsNone(self.lab.detector_auto)
            self.lab.static_image = True
            self.lab.submit_dialog('ищи очки')
            self.assertEqual(self.lab.manual_detection[0].classes, ['eyeglasses'])
            self.assertIsNone(self.lab.detector_auto)

    def test_unknown_list_is_non_destructive(self) -> None:
        with patch.object(self.lab, 'ready', side_effect=AssertionError('unexpected model')):
            self.lab.submit_dialog('ищи красную кружку')
        self.assertEqual(self.lab.configured_detection(), self.schedule)
        self.assertIn('Не удалось разобрать', self.lab.events[-1]['answer'])
