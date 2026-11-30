"""Regression tests for dialogue reset, profiles and the direct vision contract."""
import base64
import json
from importlib.util import find_spec
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.app import Lab, app
from backend.dialog import context_messages
from backend.generation import repeated_suffix
from backend.native_worker import load_image


class DialogueToolsTest(unittest.TestCase):
    def test_clear_keeps_observations_and_persisted_data(self) -> None:
        lab = Lab()
        lab.events = [{'kind': 'question', 'question': 'old', 'answer': 'old answer'},
                      {'kind': 'auto', 'answer': 'observation'}]
        with TemporaryDirectory() as directory, patch('backend.app.lab', lab), patch('backend.app.DATA', Path(directory)):
            db = Path(directory) / 'observations.sqlite3'
            db.write_bytes(b'unchanged')
            client = TestClient(app)
            lab.busy = True
            lab.pending = {'kind': 'question'}
            self.assertEqual(client.post('/api/dialog/clear').status_code, 409)
            self.assertEqual(len(lab.events), 2)
            lab.pending = {'kind': 'auto'}
            self.assertEqual(client.post('/api/dialog/clear').status_code, 200)
            self.assertEqual(lab.events, [{'kind': 'auto', 'answer': 'observation'}])
            self.assertEqual(context_messages(lab.events), [])
            self.assertEqual(lab.pending, {'kind': 'auto'})
            self.assertEqual(db.read_bytes(), b'unchanged')

    def test_switch_restores_profile(self) -> None:
        lab = Lab()
        with TemporaryDirectory() as directory, patch('backend.app.lab', lab), patch('backend.app.DATA', Path(directory)):
            client = TestClient(app)
            values = lab.settings.model_dump()
            values.update(model_id='smol500', max_tokens=768)
            self.assertEqual(client.post('/api/settings', json=values).status_code, 200)
            self.assertEqual(lab.settings.max_tokens, 256)
            self.assertEqual(lab.settings.repeat_penalty, 1.1)
            values = lab.settings.model_dump()
            values.update(model_id='qwen', max_tokens=384)
            self.assertEqual(client.post('/api/settings', json=values).status_code, 200)
            self.assertEqual(lab.settings.max_tokens, 768)
            values = lab.settings.model_dump()
            values['model_id'] = 'smol500'
            self.assertEqual(client.post('/api/settings', json=values).status_code, 200)
            self.assertEqual(lab.settings.max_tokens, 384)
            self.assertEqual(json.loads((Path(directory) / 'settings.json').read_text())['max_tokens'], 384)

    def test_smol_request_has_current_image(self) -> None:
        lab = Lab()
        from backend.generation import model_prompt
        settings = lab.settings.model_copy(update={'model_id': 'smol500', 'save_observations': False,
                                                  'prompt': model_prompt('smol500')})
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_lines.return_value = [b'data: {"choices":[{"delta":{"content":"Three people"},"finish_reason":"stop"}]}', b'data: [DONE]']
        lab.events = [{'kind': 'question', 'question': 'old', 'answer': 'old'}]
        with patch('backend.app.requests.post', return_value=response) as request:
            lab.infer('How many people?', 'question', b'actual-jpeg', 'stamp', settings, 0, 0, 0, chat_text='How many people?')
        payload = request.call_args.kwargs['json']
        self.assertEqual(len(payload['messages']), 1)
        parts = payload['messages'][0]['content']
        self.assertEqual(base64.b64decode(parts[0]['image_url']['url'].split(',')[1]), b'actual-jpeg')
        self.assertEqual(parts[1]['text'], model_prompt('smol500') + '\nHow many people?')
        self.assertEqual(lab.events[-1]['answer'], 'Three people')

    def test_repetition_detector(self) -> None:
        self.assertFalse(repeated_suffix('one, two, one, two, three'))
        self.assertTrue(repeated_suffix('normal text ' + 'БЕСЛОСТИЙТИКАЛИЗОРОЕ ' * 12))
        self.assertTrue(repeated_suffix('snowman, ' * 20))

    @unittest.skipUnless(find_spec('PIL'), 'Optional Pillow unavailable')
    def test_native_image_payload(self) -> None:
        import cv2
        import numpy as np
        from backend.app import image_part
        image = cv2.imencode('.jpg', np.zeros((20, 30, 3), dtype=np.uint8))[1].tobytes()
        result = load_image({'image': base64.b64encode(image).decode()})
        self.assertEqual(result.size, (30, 20))
