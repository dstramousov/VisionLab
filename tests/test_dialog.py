"""Exercise command validation and dispatch without a camera or model."""
import unittest
from unittest.mock import patch

from backend.app import Lab
from backend.dialog import Command, context_messages, direct_question, parse_command, question_fallback


class DialogTest(unittest.TestCase):
    def test_valid_commands(self) -> None:
        self.assertEqual(parse_command('```json\n{"action":"find","target":"часы"}\n```').target, 'часы')
        self.assertEqual(parse_command('{"action":"track","target":"часы","verify_interval":15}').verify_interval, 15)

    def test_invalid_commands(self) -> None:
        for text in ('{"action":"shell"}', '{"action":"track"}', '{"action":"clear","target":"x"}',
                     '{"action":"options","verify_interval":-1}', '{"action":"options","trajectory":"true"}',
                     '{"action":"ask","extra":1}', '{"action":"options"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_command(text)

    def test_dispatch(self) -> None:
        lab = Lab()
        with patch.object(lab, 'submit') as submit:
            self.assertIsNone(lab.execute_dialog(Command(action='find', target='часы'), 'найди часы'))
            submit.assert_called_once_with('часы', 'focus', 'найди часы')
        lab.execute_dialog(Command(action='options', trajectory=False, verify_interval=15), 'options')
        self.assertFalse(lab.attention.trajectory)
        self.assertEqual(lab.attention.verify_interval, 15)
        lab.tracking = True
        lab.execute_dialog(Command(action='clear'), 'stop')
        self.assertFalse(lab.tracking)

    def test_context_is_bounded(self) -> None:
        events = [{'kind': 'question', 'question': str(i), 'answer': 'x'} for i in range(8)]
        events.append({'kind': 'tracking', 'answer': 'ignored'})
        messages = context_messages(events)
        self.assertEqual(len(messages), 8)
        self.assertEqual(messages[0]['content'], '4')

    def test_refine_without_focus(self) -> None:
        with self.assertRaises(RuntimeError):
            Lab().execute_dialog(Command(action='refine'), 'уточни')

    def test_router_requests_non_thinking_json(self) -> None:
        lab = Lab()
        lab.frame = b'frame'
        lab.busy = True
        with patch('backend.app.requests.post') as post, patch.object(lab, 'ready', return_value=True), patch.object(lab, 'submit') as submit:
            post.return_value.json.return_value = {'choices': [{'finish_reason': 'stop', 'message': {'content': '{"action":"ask"}'}}]}
            lab.route_dialog('Что ты видишь?', 'stamp', [], (lab.orientation_epoch, lab.track_epoch))
            payload = post.call_args.kwargs['json']
            self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': False})
            self.assertEqual(payload['response_format'], {'type': 'json_object'})
            submit.assert_called_once_with('Что ты видишь?', 'question', 'Что ты видишь?')

    def test_router_limit_does_not_execute(self) -> None:
        lab = Lab()
        lab.busy = True
        with patch('backend.app.requests.post') as post, patch.object(lab, 'execute_dialog') as execute, patch.object(lab, 'dialog_event') as event:
            post.return_value.json.return_value = {'choices': [{'finish_reason': 'length', 'message': {'content': '', 'reasoning_content': 'thinking'}}]}
            lab.route_dialog('найди часы', 'stamp', [], (lab.orientation_epoch, lab.track_epoch))
            execute.assert_not_called()
            self.assertFalse(lab.busy)
            self.assertIn('лимит генерации', event.call_args.args[2])

    def test_common_descriptions_bypass_router(self) -> None:
        lab = Lab()
        for text in ('Опиши подробно что на фото', 'Опиши подробно, что на фото.',
                     'Опиши, что изображено на фотографии', 'Опиши изображение подробно',
                     'Describe this image in detail.', 'опиши что видишь',
                     'Опиши, что видишь', 'describe what you see'):
            with self.subTest(text=text), patch.object(lab, 'submit') as submit, \
                    patch('backend.app.requests.post') as post:
                self.assertTrue(direct_question(text))
                lab.submit_dialog(text)
                submit.assert_called_once_with(text, 'question', text)
                post.assert_not_called()

    def test_read_only_fallback_on_invalid_router_output(self) -> None:
        for finish, content in (
            ('stop', '{"action":"ask","message":"Подробное описание."}'),
            ('stop', '{"action":"shell"}'),
            ('stop', 'invalid JSON'),
            ('length', '{"action":"clear"}'),
        ):
            with self.subTest(finish=finish, content=content):
                lab = Lab()
                lab.frame = b'original-jpeg'
                lab.frame_time = 'image-stamp'
                lab.static_image = True
                lab.busy = True
                lab.focus = {'target': 'window'}
                text = 'Сколько окон видно?'
                with patch('backend.app.requests.post') as post, \
                        patch.object(lab, 'ready', return_value=True), \
                        patch('backend.app.threading.Thread') as thread:
                    post.return_value.json.return_value = {'choices': [{
                        'finish_reason': finish, 'message': {'content': content}}]}
                    lab.route_dialog(text, 'stamp', [], (lab.orientation_epoch, lab.track_epoch))
                    args = thread.call_args.kwargs['args']
                    self.assertEqual(thread.call_args.kwargs['target'], lab.infer)
                    self.assertEqual(args[:4], (text, 'question', b'original-jpeg', 'image-stamp'))
                    self.assertEqual(args[-1], text)
                    thread.return_value.start.assert_called_once()
                self.assertTrue(lab.busy)
                self.assertEqual(lab.pending['question'], text)
                self.assertEqual(lab.focus, {'target': 'window'})
                self.assertFalse(lab.auto)
                self.assertFalse(lab.tracking)

    def test_invalid_control_does_not_fall_back(self) -> None:
        for text in ('Найди часы', 'Что ты видишь? Следи за человеком',
                     'Можешь найти часы?', 'Track the person', 'Прекрати наблюдение'):
            with self.subTest(text=text):
                self.assertFalse(direct_question(text))
                self.assertFalse(question_fallback(text))
                lab = Lab()
                lab.busy = True
                with patch('backend.app.requests.post') as post, \
                        patch.object(lab, 'execute_dialog') as execute, \
                        patch.object(lab, 'dialog_event') as event:
                    post.return_value.json.return_value = {'choices': [{
                        'finish_reason': 'stop', 'message': {
                            'content': '{"action":"ask","message":"unexpected"}'}}]}
                    lab.route_dialog(text, 'stamp', [], (lab.orientation_epoch, lab.track_epoch))
                    execute.assert_not_called()
                    self.assertIn('Команда не выполнена', event.call_args.args[2])
                self.assertFalse(lab.busy)
                self.assertIsNone(lab.pending)

    def test_fallback_does_not_use_stale_source(self) -> None:
        lab = Lab()
        lab.frame = b'new-frame'
        lab.busy = True
        with patch('backend.app.requests.post') as post, \
                patch.object(lab, 'execute_dialog') as execute, \
                patch.object(lab, 'dialog_event') as event:
            post.return_value.json.return_value = {'choices': [{
                'finish_reason': 'stop', 'message': {'content': 'invalid'}}]}
            lab.route_dialog('Сколько окон?', 'stamp', [], (-1, -1))
            execute.assert_not_called()
            self.assertIn('Состояние изменилось', event.call_args.args[2])
        self.assertFalse(lab.busy)

    def test_strict_parser_still_rejects_message_for_ask(self) -> None:
        with self.assertRaisesRegex(ValueError, 'Unexpected message'):
            parse_command('{"action":"ask","message":"not allowed"}')
