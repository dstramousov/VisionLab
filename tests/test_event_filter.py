"""Verify no-change filtering without dropping meaningful or requested reports."""
import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backend.app import Lab, events
from backend.event_filter import unchanged_report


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
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), \
                patch('backend.app.requests.post') as post:
            path = Path(directory) / 'observations.sqlite3'
            with sqlite3.connect(path) as db:
                db.execute('CREATE TABLE events (id INTEGER PRIMARY KEY, captured TEXT, kind TEXT, '
                           'question TEXT, answer TEXT, seconds REAL, settings TEXT, frame BLOB)')
            response = post.return_value.__enter__.return_value
            settings = lab.settings.model_copy(update={'save_observations': True, 'save_frames': False})
            for kind, text, finish in (
                ('auto', answer, 'stop'),
                ('question', answer, 'stop'),
                ('auto', answer + ' Человек повернул голову.', 'stop'),
                ('auto', answer, 'length'),
            ):
                packet = {'choices': [{'delta': {'content': text}, 'finish_reason': finish}]}
                response.iter_lines.return_value = [b'data: ' + json.dumps(packet).encode(), b'data: [DONE]']
                lab.infer('Describe', kind, b'frame', 'stamp', settings, 0, 0, 0,
                          chat_text='Что изменилось?' if kind == 'question' else None)
                self.assertFalse(lab.error)
            self.assertEqual(lab.unchanged_suppressed, 1)
            self.assertEqual([e['kind'] for e in lab.events], ['question', 'auto', 'auto'])
            self.assertEqual(lab.events[0]['answer'], answer)
            self.assertEqual(lab.previous_frame, b'frame')
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM events').fetchone()[0], 4)

    def test_pending_periodic_hidden_until_completed(self) -> None:
        lab = Lab()
        with patch('backend.app.lab', lab):
            lab.pending = {'kind': 'auto', 'answer': 'Изменений', 'pending': True}
            self.assertEqual(events(), [])
            lab.pending = {'kind': 'question', 'answer': 'Изменений', 'pending': True}
            self.assertEqual(events(), [lab.pending])
