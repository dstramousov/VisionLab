"""Verify no-change filtering without dropping meaningful or requested reports."""
import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backend.app import Lab, events
from backend.event_filter import PeriodicReport, unchanged_report


class EventFilterTest(unittest.TestCase):
    def test_no_change_language(self) -> None:
        for answer in (
            'Визуальных изменений между предыдущим и текущим кадрами не обнаружено. Кадр идентичен.',
            'Изменений между предыдущим и текущим кадрами не видно. Кадр практически идентичен.',
            'Сцена осталась без изменений.',
            'Изменений не обнаружено.',
            'Візуальних змін не виявлено. Кадр ідентичний.',
            'No visible changes detected. The frame is identical.',
        ):
            with self.subTest(answer=answer):
                self.assertTrue(unchanged_report(answer))

    def test_keep_mixed_or_uncertain_reports(self) -> None:
        for answer in (
            '', 'Кадр практически идентичен.', 'Существенных изменений не обнаружено.',
            'Изменений не обнаружено, кроме движения руки.',
            'Изменений не видно. Человек слегка повернул голову.',
            'Изменения незначительны.', 'На столе появилась ручка.',
            'Не удалось определить изменения.', 'Изменений не обнаружено? Возможно.',
            'Изменений не обнаружено?',
        ):
            with self.subTest(answer=answer):
                self.assertFalse(unchanged_report(answer))

    def test_periodic_filter_preserves_archive_and_dialogue(self) -> None:
        lab = Lab()
        answer = 'Изменений не обнаружено.'
        lab.previous_frame = b'previous'
        unchanged = '{"changed":false,"description":""}'
        changed = '{"changed":true,"description":"Человек повернул голову."}'
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), \
                patch('backend.app.requests.post') as post:
            path = Path(directory) / 'observations.sqlite3'
            with sqlite3.connect(path) as db:
                db.execute('CREATE TABLE events (id INTEGER PRIMARY KEY, captured TEXT, kind TEXT, '
                           'question TEXT, answer TEXT, seconds REAL, settings TEXT, frame BLOB)')
            response = post.return_value.__enter__.return_value
            settings = lab.settings.model_copy(update={'save_observations': True, 'save_frames': False})
            for kind, text, finish in (
                ('auto', unchanged, 'stop'),
                ('question', answer, 'stop'),
                ('auto', changed, 'stop'),
                ('auto', unchanged, 'length'),
            ):
                packet = {'choices': [{'delta': {'content': text}, 'finish_reason': finish}]}
                response.iter_lines.return_value = [b'data: ' + json.dumps(packet).encode(), b'data: [DONE]']
                lab.infer('Describe', kind, b'frame', 'stamp', settings, 0, 0, 0,
                          chat_text='Что изменилось?' if kind == 'question' else None)
                self.assertFalse(lab.error)
                payload = post.call_args.kwargs['json']
                if kind == 'auto':
                    self.assertEqual(payload['response_format']['schema'], PeriodicReport.model_json_schema())
                    self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': False})
                else:
                    self.assertNotIn('response_format', payload)
            self.assertEqual(lab.unchanged_suppressed, 1)
            self.assertEqual([e['kind'] for e in lab.events], ['question', 'auto', 'auto'])
            self.assertEqual(lab.events[0]['answer'], answer)
            self.assertEqual(lab.events[1]['answer'], 'Человек повернул голову.')
            self.assertIn('Некорректный', lab.events[2]['answer'])
            self.assertEqual(lab.periodic_stats.invalid, 1)
            self.assertEqual(lab.periodic_stats.suppressed, 1)
            self.assertEqual(lab.previous_frame, b'frame')
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM events').fetchone()[0], 4)
                self.assertEqual(db.execute('SELECT answer FROM events ORDER BY id').fetchone()[0], unchanged)

    def test_pending_periodic_hidden_until_completed(self) -> None:
        lab = Lab()
        with patch('backend.app.lab', lab):
            lab.pending = {'kind': 'auto', 'answer': 'Изменений', 'pending': True}
            self.assertEqual(events(), [])
            lab.pending = {'kind': 'question', 'answer': 'Изменений', 'pending': True}
            self.assertEqual(events(), [lab.pending])

    def test_report_contract(self) -> None:
        for raw in (
            '{"changed":"false","description":""}',
            '{"changed":false,"description":"Moved hand"}',
            '{"changed":true,"description":" "}',
            '{"changed":false}',
            '{"changed":false,"description":"","extra":1}',
            'No changes',
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                PeriodicReport.model_validate_json(raw)
        self.assertFalse(PeriodicReport.model_validate_json(
            '{"changed":false,"description":""}').changed)

    def test_gate_preserves_reference_and_can_be_disabled(self) -> None:
        import cv2
        import numpy as np
        lab = Lab()
        lab.frame = cv2.imencode('.jpg', np.zeros((60, 80), dtype=np.uint8))[1].tobytes()
        with patch.object(lab, 'submit') as submit:
            self.assertTrue(lab.periodic_tick())  # Initial baseline.
            lab.previous_frame = lab.frame
            self.assertFalse(lab.periodic_tick())
            self.assertEqual(submit.call_count, 1)
            self.assertEqual(lab.periodic_stats.packet()['saved_percent'], 50)
            original = lab.previous_frame
            lab.frame = cv2.imencode('.jpg', np.full((60, 80), 20, dtype=np.uint8))[1].tobytes()
            self.assertTrue(lab.periodic_tick())
            self.assertEqual(lab.previous_frame, original)
            lab.frame = original
            lab.settings = lab.settings.model_copy(update={'changes_only': False})
            self.assertTrue(lab.periodic_tick())
            self.assertEqual(lab.periodic_stats.submitted, 3)

    def test_bad_frame_comparison_does_not_suppress_inference(self) -> None:
        lab = Lab()
        lab.frame, lab.previous_frame = b'invalid', b'previous'
        with patch.object(lab, 'submit') as submit:
            self.assertTrue(lab.periodic_tick())
            submit.assert_called_once()
        self.assertEqual(lab.periodic_stats.comparison_errors, 1)
        self.assertEqual(lab.periodic_stats.skipped, 0)

    def test_baseline_and_optional_full_feed(self) -> None:
        lab = Lab()
        settings = lab.settings.model_copy(update={'save_observations': False, 'show_unchanged': True})
        with patch('backend.app.requests.post') as post:
            response = post.return_value.__enter__.return_value
            for text in ('{"changed":true,"description":"Комната."}',
                         '{"changed":false,"description":""}'):
                packet = {'choices': [{'delta': {'content': text}, 'finish_reason': 'stop'}]}
                response.iter_lines.return_value = [b'data: ' + json.dumps(packet).encode(), b'data: [DONE]']
                lab.infer('Describe', 'auto', b'frame', 'stamp', settings, 0, 0, 0)
            self.assertEqual([e['answer'] for e in lab.events], ['Комната.', 'Видимых изменений нет.'])
            self.assertEqual(lab.unchanged_suppressed, 0)
            self.assertEqual(lab.periodic_stats.published, 2)
