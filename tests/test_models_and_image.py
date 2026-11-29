"""Exercise model selection and still-image source without hardware."""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app import Lab, app
from backend.dialog import direct_question
from backend.models import MODELS, catalog


class ModelImageTest(unittest.TestCase):
    def test_registry(self) -> None:
        self.assertEqual(len(MODELS), 4)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for path in MODELS['smol500'].paths(root):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            entries = {m['id']: m for m in catalog(root)}
            self.assertTrue(entries['smol500']['installed'])
            self.assertTrue(entries['yoloe']['supported'])
            self.assertFalse(entries['yoloe']['installed'])
            self.assertEqual(sum(m['supported'] for m in entries.values()), 4)

    def test_direct_question(self) -> None:
        self.assertTrue(direct_question('Что ты сейчас видишь?'))
        self.assertFalse(direct_question('Найди часы'))
        lab = Lab()
        with patch.object(lab, 'submit') as submit:
            lab.submit_dialog('Что ты сейчас видишь?')
            submit.assert_called_once_with('Что ты сейчас видишь?', 'question', 'Что ты сейчас видишь?')

    def test_upload(self) -> None:
        lab = Lab()
        image = cv2.imencode('.png', np.zeros((30, 40, 3), dtype=np.uint8))[1].tobytes()
        with patch('backend.app.lab', lab):
            client = TestClient(app)
            self.assertEqual(client.post('/api/image', content=image).status_code, 200)
            self.assertTrue(lab.static_image)
            self.assertEqual(client.get('/api/image').status_code, 200)
            self.assertEqual(client.post('/api/image', content=b'bad').status_code, 415)
            with self.assertRaises(RuntimeError):
                lab.submit('cup', 'track')
            lab.busy = True
            self.assertEqual(client.post('/api/image', content=image).status_code, 409)

    def test_smol_grounding_disabled(self) -> None:
        lab = Lab()
        lab.settings.model_id = 'smol500'
        with self.assertRaisesRegex(RuntimeError, 'Локализация'):
            lab.submit('cup', 'focus')

    def test_smol_questions_bypass_router(self) -> None:
        lab = Lab()
        for model_id in ('smol500', 'smol22'):
            lab.settings.model_id = model_id
            with patch.object(lab, 'submit') as submit:
                text = 'Что ты видишь на изображении?'
                lab.submit_dialog(text)
                submit.assert_called_once_with(text, 'question', text)
