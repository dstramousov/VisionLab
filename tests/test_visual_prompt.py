"""Exercise directed search without a camera or inference server."""
import base64
import time
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from backend.app import Lab
from backend.dialog import Command, parse_command, preserve_follow_intent
from backend.visual_prompt import parse_selection, normalized_box


class VisualPromptTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lab = Lab()
        self.lab.settings.save_observations = False
        self.lab.frame = cv2.imencode('.jpg', np.zeros((100, 200, 3), np.uint8))[1].tobytes()
        self.lab.frame_time = 'stamp'
        self.lab.frame_sequence = 7
        self.items = [{'label': 'person', 'confidence': .8, 'box': [.1, .2, .3, .8]},
                      {'label': 'person', 'confidence': .9, 'box': [.6, .2, .9, .8]}]

    def search(self, state: str = 'selected', candidate: int | None = 2,
               track: bool = False, cancel: bool = False) -> MagicMock:
        """Run the reserved worker synchronously with simulated replies."""
        lab = self.lab
        command = Command(action='select_track' if track else 'select_find',
                          target='человек справа', object_class='person')
        with patch.object(lab, 'ready', return_value=True), \
                patch.object(lab, 'detector_ready', return_value=True), \
                patch('backend.app.create_tracker'), patch('backend.app.threading.Thread') as thread:
            self.assertIsNone(lab.execute_dialog(command, 'найди человека справа'))
            args = thread.call_args.kwargs['args']
            thread.return_value.start.assert_called_once()
        self.assertTrue(lab.detector_busy)
        self.assertTrue(lab.busy)
        detect, select = MagicMock(), MagicMock()
        detect.json.return_value = {'detections': self.items}
        select.json.return_value = {'choices': [{'finish_reason': 'stop', 'message': {
            'content': __import__('json').dumps({'state': state, 'candidate': candidate})}}]}
        if cancel:
            def invalidate() -> dict:
                lab.reset_source_history()
                return {'detections': self.items}
            detect.json.side_effect = invalidate
        with patch('backend.app.requests.post', side_effect=[detect, select]) as post:
            lab.visual_prompt_infer(*args)
        self.assertFalse(lab.busy)
        self.assertFalse(lab.detector_busy)
        return post

    def test_contract(self) -> None:
        self.assertEqual(parse_command('{"action":"select_find","target":"red cup","object_class":"cup"}').object_class, 'cup')
        for raw in ('{"action":"select_track","target":"x"}',
                    '{"action":"follow_focus","object_class":"cup"}',
                    '{"action":"select_find","target":"x","object_class":"человек"}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_command(raw)
        for raw in ('{"state":"selected","candidate":3}', '{"state":"missing","candidate":1}',
                    '{"state":"selected","candidate":true}', '{"state":"selected","candidate":null}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_selection(raw, 2)

    def test_selected_box_is_detector_box(self) -> None:
        original = self.lab.frame
        post = self.search()
        self.assertEqual(base64.b64decode(post.call_args_list[0].kwargs['json']['image']), original)
        self.assertEqual(self.lab.focus['box'], normalized_box(self.items[1]))
        self.assertEqual(self.lab.focus_frame, original)
        self.assertEqual(self.lab.frame, original)
        self.assertEqual(self.lab.focus['state'], 'found')
        self.assertIsNone(self.lab.detection)
        self.assertFalse(self.lab.tracking)
        self.assertEqual(self.lab.focus['candidate_count'], 2)
        self.assertEqual(post.call_args_list[1].kwargs['json']['chat_template_kwargs'], {'enable_thinking': False})

    def test_ambiguous_and_missing_do_not_track(self) -> None:
        self.search('ambiguous', None, track=True)
        self.assertEqual(self.lab.focus['state'], 'ambiguous')
        self.assertFalse(self.lab.tracking)
        self.items = []
        post = self.search(track=True)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(self.lab.focus['state'], 'missing')
        self.assertFalse(self.lab.tracking)

    def test_invalid_selection_does_not_track(self) -> None:
        self.search(candidate=3, track=True)
        self.assertEqual(self.lab.focus['state'], 'error')
        self.assertFalse(self.lab.tracking)

    def test_follow_and_loss(self) -> None:
        self.search()
        with patch('backend.app.create_tracker'):
            self.lab.execute_dialog(Command(action='follow_focus'), 'следи')
        self.assertTrue(self.lab.tracking)
        self.assertEqual(self.lab.track_job[:2], (self.lab.frame, normalized_box(self.items[1])))
        self.lab.execute_dialog(Command(action='notify_loss'), 'сообщи')
        self.lab.directed_tracking_lost()
        self.assertFalse(self.lab.tracking)
        self.assertIsNone(self.lab.track_job)
        self.assertEqual(self.lab.focus['state'], 'lost')
        self.assertIn('Уведомление', self.lab.events[-1]['answer'])
        self.lab.execute_dialog(Command(action='clear'), 'стоп')
        self.assertIsNone(self.lab.focus)

    def test_stale_follow_is_rejected(self) -> None:
        self.search()
        self.lab.focus['submitted'] = time.monotonic() - 15
        with patch('backend.app.create_tracker'), self.assertRaises(RuntimeError):
            self.lab.execute_dialog(Command(action='follow_focus'), 'следи')
        self.assertFalse(self.lab.tracking)

    def test_source_change_discards_result(self) -> None:
        post = self.search(cancel=True)
        self.assertEqual(post.call_count, 1)
        self.assertIsNone(self.lab.focus)
        self.assertFalse(self.lab.tracking)

    def test_direct_track_initializes_original_box(self) -> None:
        self.search(track=True)
        self.assertTrue(self.lab.tracking)
        self.assertEqual(self.lab.focus['state'], 'initializing')
        self.assertEqual(self.lab.track_job[:2], (self.lab.frame, normalized_box(self.items[1])))

    def test_explicit_follow_intent(self) -> None:
        command = Command(action='select_find', target='red cup', object_class='cup')
        for text in ('Найди красную кружку и следи за ней', 'Find a cup and follow it'):
            self.assertEqual(preserve_follow_intent(command, text).action, 'select_track')
        for text in ('Найди кружку', 'Найди кружку и не следи за ней'):
            self.assertEqual(preserve_follow_intent(command, text).action, 'select_find')
