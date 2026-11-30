"""Regression tests for explicit attention scope and detector arbitration."""
import time
import unittest
from unittest.mock import patch

from backend.app import Lab
from backend.detection import DetectionRequest, DetectorSchedule
from backend.dialog import Command, guard_scope, parse_command, scope_command


class AttentionModeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lab = Lab()
        self.lab.settings.save_observations = False
        self.lab.frame = b'frame'
        self.lab.frame_time = 'stamp'
        self.lab.detector_auto = DetectorSchedule(request=DetectionRequest(classes=['person']))

    def test_explicit_scope_replaces_history(self) -> None:
        command = scope_command('Следи за всеми кроме человека с бородой')
        self.assertEqual(command.action, 'track_except')
        self.assertEqual(command.object_class, 'person')
        self.assertEqual(guard_scope(Command(action='clear'), 'Следи за всеми кроме человека с бородой'), command)
        self.assertEqual(scope_command('Следи за всеми').action, 'track_all')
        self.assertEqual(scope_command('Прекрати сопровождение').action, 'track_none')
        self.assertIsNone(scope_command('Сколько людей?'))

    def test_clear_message_is_inert(self) -> None:
        command = parse_command('{"action":"clear","message":"unused"}')
        self.lab.focus = {'target': 'old'}
        self.assertNotIn('unused', self.lab.execute_dialog(command, 'clear'))
        self.assertIsNone(self.lab.focus)
        with self.assertRaises(ValueError):
            parse_command('{"action":"clear","target":"unexpected"}')

    def test_directed_job_waits_for_detector_and_uses_fresh_frame(self) -> None:
        lab = self.lab
        command = Command(action='select_find', target='чашка', object_class='cup')
        lab.detector_busy = True
        with patch.object(lab, 'ready', return_value=True), \
                patch.object(lab, 'detector_ready', return_value=True), \
                patch('backend.app.threading.Thread') as worker, \
                patch.object(lab, 'submit_detection') as background:
            lab.submit_visual_prompt(command, 'найди чашку')
            self.assertTrue(lab.busy)
            self.assertIsNotNone(lab.visual_pending)
            worker.assert_not_called()
            lab.schedule_detector()
            background.assert_not_called()
            lab.detector_busy = False
            lab.frame = b'fresh'
            lab.frame_sequence = 12
            lab.schedule_detector()
            self.assertIsNone(lab.visual_pending)
            self.assertTrue(lab.detector_busy)
            self.assertEqual(lab.focus_frame, b'fresh')
            self.assertEqual(lab.focus['frame_sequence'], 12)
            background.assert_not_called()
            worker.return_value.start.assert_called_once()

    def test_queue_cancels_on_epoch_change_or_timeout(self) -> None:
        for expire in (False, True):
            with self.subTest(expire=expire):
                lab = self.lab = Lab()
                lab.settings.save_observations = False
                lab.frame = b'frame'
                lab.detector_busy = True
                command = Command(action='select_find', target='cup', object_class='cup')
                with patch.object(lab, 'ready', return_value=True), patch.object(lab, 'detector_ready', return_value=True):
                    lab.submit_visual_prompt(command, 'find cup')
                if expire:
                    lab.visual_pending = (*lab.visual_pending[:-1], time.monotonic()-16)
                else:
                    lab.reset_source_history()
                lab.schedule_detector()
                self.assertIsNone(lab.visual_pending)
                self.assertFalse(lab.busy)
                self.assertTrue(lab.detector_busy)
                self.assertIn('Ожидание отменено', lab.events[-1]['answer'])

    def test_exclusion_abstains_on_loss_and_ambiguity(self) -> None:
        lab = self.lab
        lab.attention_mode = 'EXCLUDE'
        lab.focus = {'object_class': 'person'}
        tracks = [{'label': 'person', 'box': [.1, .1, .3, .3]},
                  {'label': 'person', 'box': [.6, .6, .9, .9]}]
        with patch.object(lab, 'focus_overlay', return_value={'box': tracks[0]['box']}):
            self.assertEqual(lab.attention_tracks(tracks), tracks[1:])
            self.assertEqual(lab.attention_tracks(tracks + [tracks[0]]), [])
        self.assertEqual(lab.attention_tracks(tracks), [])
        self.assertEqual(len(tracks), 2)

    def test_scope_stop_and_restore(self) -> None:
        lab = self.lab
        lab.tracking = True
        lab.focus = {'target': 'old'}
        schedule = lab.detector_auto
        lab.execute_dialog(Command(action='track_none'), 'stop tracking')
        self.assertEqual(lab.attention_mode, 'NONE')
        self.assertFalse(lab.tracking)
        self.assertEqual(lab.attention_tracks([{}]), [])
        self.assertIs(lab.detector_auto, schedule)
        with patch.object(lab, 'detector_ready', return_value=True):
            lab.execute_dialog(Command(action='track_all'), 'track all')
        self.assertEqual(lab.attention_mode, 'ALL')
        self.assertEqual(lab.attention_tracks([{}]), [{}])

    def test_explicit_exclusion_does_not_use_router_history(self) -> None:
        lab = self.lab
        lab.focus = {'target': 'человек с бородой', 'directed': True, 'object_class': 'person'}
        with patch.object(lab, 'ready', return_value=True), \
                patch.object(lab, 'detector_ready', return_value=True), \
                patch('backend.app.create_tracker'), patch('backend.app.threading.Thread') as worker:
            lab.submit_dialog('следи за всеми кроме человека с бородой')
            self.assertEqual(lab.attention_mode, 'EXCLUDE')
            self.assertEqual(worker.call_args.kwargs['target'], lab.visual_prompt_infer)
            self.assertEqual(lab.focus['target'], 'человека с бородой')

    def test_ambiguous_followup_does_not_clear_focus(self) -> None:
        lab = self.lab
        lab.focus = {'target': 'cup', 'directed': True, 'object_class': 'cup'}
        with patch.object(lab, 'ready', return_value=True):
            lab.submit_dialog('за другими')
        self.assertEqual(lab.focus['target'], 'cup')
        self.assertIn('Уточните', lab.events[-1]['answer'])

    def test_photo_search_preserves_still_view_contract(self) -> None:
        lab = self.lab
        lab.static_image = True
        revision = lab.view_revision
        with patch.object(lab, 'ready', return_value=True), \
                patch.object(lab, 'detector_ready', return_value=True), \
                patch('backend.app.threading.Thread'):
            lab.submit_visual_prompt(Command(action='select_find', target='cup', object_class='cup'), 'find cup')
        self.assertEqual(lab.view_revision, revision)
