"""Regression tests for resident-model routing and the user task queue."""
import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from backend import app as service
from backend.detection import DetectionRequest, DetectorSchedule
from backend.dialog import Command, parse_command
from backend.llm_manager import DialogueJob, LLMManager


class ManagerTest(unittest.TestCase):
    def test_bounded_fifo_and_cancel(self) -> None:
        manager = LLMManager('http://localhost', capacity=2)
        jobs = [DialogueJob(str(i), 0, 0, 0, 'stamp') for i in range(3)]
        manager.enqueue(jobs[0])
        manager.enqueue(jobs[1])
        with self.assertRaises(RuntimeError):
            manager.enqueue(jobs[2])
        self.assertEqual(manager.pop(), jobs[0])
        manager.enqueue(jobs[2])
        self.assertEqual(manager.cancel(), jobs[1:])
        self.assertIsNone(manager.pop())

    def test_stream_holds_slot_until_closed(self) -> None:
        manager = LLMManager('http://localhost')
        attempted = threading.Event()
        finished = threading.Event()

        def complete() -> None:
            attempted.set()
            manager.complete('command', {'messages': []})
            finished.set()

        with patch('backend.llm_manager.requests.post') as post:
            with manager.stream('visual', {'messages': []}):
                worker = threading.Thread(target=complete)
                worker.start()
                self.assertTrue(attempted.wait(1))
                self.assertFalse(finished.wait(.05))
                self.assertEqual(manager.packet()['role'], 'visual')
                self.assertEqual(post.call_count, 1)
            worker.join(2)
            self.assertTrue(finished.is_set())
            self.assertEqual(post.call_count, 2)
        self.assertIsNone(manager.packet()['role'])

    def test_failure_releases_transport(self) -> None:
        manager = LLMManager('http://localhost')
        with patch('backend.llm_manager.requests.post', side_effect=RuntimeError('failed')):
            with self.assertRaises(RuntimeError):
                manager.complete('command', {})
        self.assertIsNone(manager.packet()['role'])
        with patch('backend.llm_manager.requests.post'):
            manager.complete('dialogue', {})


class SemanticCommandTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.lab = service.Lab()
        self.lab.settings.save_observations = False
        self.lab.detector_config = DetectorSchedule(
            request=DetectionRequest(classes=['person', 'mobile phone', 'bottle'], confidence=.4), interval=.5)
        self.lab.process = Mock()
        self.lab.process.poll.return_value = None
        self.stack = patch.multiple(service, lab=self.lab, DATA=Path(self.directory.name))
        self.stack.start()
        self.addCleanup(self.stack.stop)
        ready = patch.object(self.lab, 'ready', return_value=True)
        ready.start()
        self.addCleanup(ready.stop)

    def route(self, text: str, answer: dict) -> dict:
        """Drive the real submission and routing path with deterministic fake inference."""
        with patch('backend.app.threading.Thread') as thread:
            self.lab.submit_dialog(text)
            thread.return_value.start.assert_called_once()
            target = thread.call_args.kwargs['target']
            args = thread.call_args.kwargs['args']
        with patch('backend.app.requests.post') as post:
            post.return_value.json.return_value = {'choices': [{'finish_reason': 'stop',
                'message': {'content': json.dumps(answer)}}]}
            target(*args)
            return post.call_args.kwargs['json']

    def test_unknown_class_compound_update_without_frame(self) -> None:
        self.assertIsNone(self.lab.frame)
        self.lab.detector_auto = self.lab.configured_detection()
        payload = self.route('Добавь к поиску шариковые ручки, убери телефоны', {
            'action': 'update_detection', 'add': ['ballpoint pens'], 'remove': ['phones']})
        self.assertEqual(self.lab.detector_auto.request.classes, ['person', 'bottle', 'ballpoint pen'])
        self.assertEqual(self.lab.detector_auto.request.confidence, .4)
        self.assertEqual(self.lab.detector_auto.interval, .5)
        self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': False})
        self.assertNotIn('image_url', json.dumps(payload))
        self.assertFalse(self.lab.busy)
        self.assertIn('ballpoint pen', self.lab.events[-1]['answer'])
        saved = DetectorSchedule.model_validate_json((Path(self.directory.name) / 'detector-config.json').read_text())
        self.assertEqual(saved, self.lab.detector_auto)

    def test_add_does_not_start_detector(self) -> None:
        self.route('Добавь к поиску паяльники', {
            'action': 'update_detection', 'add': ['soldering iron'], 'remove': []})
        self.assertIsNone(self.lab.detector_auto)
        self.assertIsNone(self.lab.rule.schedule)
        self.assertIn('soldering iron', self.lab.configured_detection().request.classes)

    def test_negation_rejected_without_mutation(self) -> None:
        original = self.lab.configured_detection()
        self.route('Не добавляй бутылки, добавь ключи', {
            'action': 'update_detection', 'add': ['key'], 'remove': ['bottle']})
        self.assertEqual(self.lab.configured_detection(), original)
        self.assertIn('Уточните', self.lab.events[-1]['answer'])
        self.route('Не добавляй бутылки, добавь ключи', {
            'action': 'update_detection', 'add': ['key'], 'remove': []})
        self.assertEqual(self.lab.configured_detection().request.classes, ['person', 'mobile phone', 'bottle', 'key'])

    def test_bad_detector_arguments(self) -> None:
        for content in (
            '{"action":"update_detection","add":["pen"]}',
            '{"action":"update_detection","add":[],"remove":[],"remove":["person"]}',
            '{"action":"update_detection","add":["ручка"],"remove":[]}',
            '{"action":"update_detection","add":["pen"],"remove":["pen"]}',
            '{"action":"ask","add":[]}',
            '{"action":"set_detection","add":[]}',
        ):
            with self.subTest(content=content), self.assertRaises(ValueError):
                parse_command(content)

    def test_alias_conflict_and_empty_list_are_atomic(self) -> None:
        original = self.lab.configured_detection()
        for command in (
            Command(action='update_detection', add=['phone'], remove=['mobile phone']),
            Command(action='update_detection', add=[], remove=['person', 'phone', 'bottle']),
        ):
            with self.assertRaises(ValueError):
                self.lab.execute_detection_command(command)
            self.assertEqual(self.lab.configured_detection(), original)

    def test_queued_dialogue_uses_latest_state_and_stale_jobs_rejected(self) -> None:
        self.lab.busy = True
        self.lab.submit_dialog('Добавь отвёртки')
        self.lab.submit_dialog('Добавь к поиску кружки')
        self.assertEqual(self.lab.llm.packet()['queued'], 2)
        self.lab.busy = False
        with patch('backend.app.threading.Thread') as thread:
            self.lab.service_dialog_queue()
            self.assertEqual(thread.call_args.kwargs['args'][0], 'Добавь отвёртки')
        self.assertTrue(self.lab.busy)
        self.lab.busy = False
        self.lab.orientation_epoch += 1
        self.lab.service_dialog_queue()
        self.assertEqual(self.lab.llm.packet()['queued'], 0)
        self.assertIn('Состояние изменилось', self.lab.events[-1]['answer'])
        self.assertNotIn('cup', self.lab.configured_detection().request.classes)

    def test_text_dialogue_needs_no_frame(self) -> None:
        self.lab.busy = True
        with patch('backend.app.requests.post') as post:
            post.return_value.json.return_value = {'choices': [{'finish_reason': 'stop',
                'message': {'content': 'Привет!'}}], 'timings': {'predicted_per_second': 72.5}}
            self.lab.infer_dialogue('Привет', [], self.lab.model_revision)
            payload = post.call_args.kwargs['json']
        self.assertNotIn('image_url', json.dumps(payload))
        self.assertEqual(self.lab.events[-1]['answer'], 'Привет!')
        self.assertEqual(self.lab.events[-1]['model_id'], 'qwen')
        self.assertEqual(self.lab.events[-1]['tokens_per_second'], 72.5)
        self.assertFalse(self.lab.busy)

    def test_model_off_cancels_pending_jobs(self) -> None:
        self.lab.busy = True
        self.lab.submit_dialog('Добавь отвёртки')
        self.lab.model_off()
        self.assertEqual(self.lab.llm.packet()['queued'], 0)
        self.assertIn('отменена', self.lab.events[-1]['answer'])
        self.assertIsNone(self.lab.process)

    def test_stale_router_does_not_execute(self) -> None:
        self.lab.busy = True
        with patch('backend.app.requests.post') as post:
            post.return_value.json.return_value = {'choices': [{'finish_reason': 'stop',
                'message': {'content': '{"action":"update_detection","add":["pen"],"remove":[]}'}}]}
            self.lab.route_dialog('Добавь ручки', 'stamp', [],
                                  (self.lab.orientation_epoch, self.lab.track_epoch), self.lab.model_revision - 1)
        self.assertNotIn('pen', self.lab.configured_detection().request.classes)
        self.assertIn('Состояние изменилось', self.lab.events[-1]['answer'])

    def test_command_profile_is_idle_and_resident(self) -> None:
        self.lab.settings.model_id = 'smol500'
        profile = service.resolve_profile('command')
        self.assertEqual(profile.settings.model_id, 'qwen')
        self.assertTrue(profile.options.language)
        self.assertEqual(profile.options.detector, 'ready')
        self.assertFalse(profile.options.motion)
        self.assertFalse(profile.options.periodic)
        self.assertFalse(profile.options.analyze_changes)
        self.assertFalse(profile.settings.thinking)
        self.assertEqual(profile.options.schedule, self.lab.configured_detection())
