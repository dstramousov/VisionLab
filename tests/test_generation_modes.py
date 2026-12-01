"""Check model defaults, migration, and the exact llama.cpp request contract."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import Lab, app
from backend.generation import default_profile, migrate_generation_defaults


class GenerationModeTest(unittest.TestCase):
    def test_defaults(self) -> None:
        expected = {'qwen': (512, 0.4, 1.0), 'smol500': (128, 0.2, 1.1),
                    'smol22': (256, 0.2, 1.1)}
        for model_id, values in expected.items():
            with self.subTest(model=model_id):
                profile = default_profile(model_id)
                self.assertEqual((profile.max_tokens, profile.temperature,
                                  profile.repeat_penalty), values)
                self.assertFalse(profile.thinking)
        lab = Lab()
        self.assertEqual(lab.settings.max_tokens, 512)
        self.assertFalse(lab.settings.thinking)

    def test_migration(self) -> None:
        lab = Lab()
        raw = lab.settings.model_dump(exclude={'thinking'})
        raw.update(max_tokens=2048, generation_profiles={
            'smol500': default_profile('smol500').model_dump(exclude={'thinking'}),
            'smol22': default_profile('smol22').model_dump(exclude={'thinking'}),
        })
        raw['generation_profiles']['smol500']['max_tokens'] = 256
        raw['generation_profiles']['smol22']['max_tokens'] = 333
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), \
                patch('backend.app.threading.Thread'):
            (Path(directory) / 'settings.json').write_text(json.dumps(raw))
            lab.setup()
            self.assertEqual(lab.settings.max_tokens, 512)
            self.assertFalse(lab.settings.thinking)
            self.assertEqual(lab.settings.generation_profiles['smol500'].max_tokens, 128)
            self.assertEqual(lab.settings.generation_profiles['smol22'].max_tokens, 333)
        self.assertEqual(migrate_generation_defaults('qwen', dict(raw, temperature=0.5))['max_tokens'], 2048)
        self.assertEqual(migrate_generation_defaults('qwen', dict(raw, thinking=True))['max_tokens'], 2048)

    def test_profile_switch_and_persistence(self) -> None:
        lab = Lab()
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), \
                patch('backend.app.lab', lab), TestClient(app) as client:
            values = lab.settings.model_dump()
            values.update(thinking=True, max_tokens=3072)
            self.assertEqual(client.post('/api/settings', json=values).status_code, 200)
            values = lab.settings.model_dump()
            values['model_id'] = 'smol500'
            self.assertEqual(client.post('/api/settings', json=values).status_code, 200)
            self.assertFalse(lab.settings.thinking)
            self.assertEqual(lab.settings.max_tokens, 128)
            values = lab.settings.model_dump()
            values['model_id'] = 'qwen'
            self.assertEqual(client.post('/api/settings', json=values).status_code, 200)
            self.assertTrue(lab.settings.thinking)
            self.assertEqual(lab.settings.max_tokens, 3072)
            persisted = json.loads((Path(directory) / 'settings.json').read_text())
            self.assertTrue(persisted['thinking'])
            self.assertFalse(persisted['generation_profiles']['smol500']['thinking'])

    def test_inference_thinking_contract(self) -> None:
        for model_id, kind, enabled, expected in (
            ('qwen', 'question', False, False),
            ('qwen', 'question', True, True),
            ('qwen', 'manual', False, False),
            ('qwen', 'auto', False, False),
            ('qwen', 'focus', True, False),
            ('qwen', 'track', True, False),
            ('qwen', 'refine', True, False),
            ('qwen', 'verify', True, False),
            ('smol500', 'question', False, None),
            ('smol22', 'question', False, None),
        ):
            with self.subTest(model=model_id, kind=kind, enabled=enabled):
                lab = Lab()
                profile = default_profile(model_id).model_dump()
                settings = lab.settings.model_copy(update={**profile, 'model_id': model_id,
                    'thinking': enabled, 'save_observations': False})
                content = '{"box":null}' if kind in ('focus', 'track', 'refine', 'verify') else 'A room.'
                if kind == 'auto' and model_id == 'qwen':
                    content = '{"changed":true,"description":"A room."}'
                packet = {'choices': [{'delta': {'content': content}, 'finish_reason': 'stop'}]}
                with patch('backend.app.requests.post') as post:
                    response = post.return_value.__enter__.return_value
                    response.iter_lines.return_value = [b'data: ' + json.dumps(packet).encode(), b'data: [DONE]']
                    lab.infer('Describe', kind, b'frame', 'stamp', settings,
                              lab.orientation_epoch, lab.track_epoch, lab.started)
                    payload = post.call_args.kwargs['json']
                    if expected is None:
                        self.assertNotIn('chat_template_kwargs', payload)
                    else:
                        self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': expected})
                    self.assertEqual(payload['max_tokens'], profile['max_tokens'])
                    self.assertFalse(lab.error)
