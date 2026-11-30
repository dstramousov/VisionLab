"""Test file-owned scene instructions and legacy settings compatibility."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import Lab, app
from backend.generation import model_prompt


class PromptConfigTest(unittest.TestCase):
    def test_file_mapping_and_validation(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'qwen.txt').write_text('Describe Qwen facts.', encoding='utf-8')
            (root / 'smolvlm.txt').write_text('Describe Smol facts.', encoding='utf-8')
            with patch('backend.generation.PROMPT_DIR', root):
                self.assertEqual(model_prompt('qwen'), 'Describe Qwen facts.')
                for model in ('smol500', 'smol22'):
                    self.assertEqual(model_prompt(model), 'Describe Smol facts.')
                (root / 'qwen.txt').write_text(' ', encoding='utf-8')
                with self.assertRaises(ValueError):
                    model_prompt('qwen')
                (root / 'qwen.txt').unlink()
                with self.assertRaises(ValueError):
                    model_prompt('qwen')

    def test_settings_do_not_require_or_override_prompt(self) -> None:
        lab = Lab()
        values = lab.settings.model_dump()
        values.pop('prompt')
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), \
                patch('backend.app.lab', lab), TestClient(app) as client:
            self.assertEqual(client.post('/api/settings', json=values).status_code, 200)
            values['prompt'] = 'Legacy UI override'
            values['model_id'] = 'smol22'
            self.assertEqual(client.post('/api/settings', json=values).status_code, 200)
            self.assertEqual(lab.settings.prompt, model_prompt('smol22'))
            self.assertEqual(lab.settings.max_tokens, 256)
            self.assertEqual(lab.settings.generation_profiles['qwen'].max_tokens, 2048)

    def test_legacy_instructions_are_backed_up(self) -> None:
        lab = Lab()
        raw = lab.settings.model_dump()
        raw.update(prompt='My old instruction', max_tokens=777)
        with TemporaryDirectory() as directory, patch('backend.app.DATA', Path(directory)), \
                patch('backend.app.threading.Thread'):
            root = Path(directory)
            (root / 'settings.json').write_text(json.dumps(raw), encoding='utf-8')
            lab.setup()
            self.assertEqual(lab.settings.max_tokens, 777)
            self.assertEqual(lab.settings.prompt, model_prompt('qwen'))
            self.assertEqual(json.loads((root / 'legacy-prompts.json').read_text())['qwen'],
                             'My old instruction')

    def test_submission_reads_file_and_does_not_strand_busy(self) -> None:
        lab = Lab()
        lab.frame = b'frame'
        with TemporaryDirectory() as directory, \
                patch('backend.generation.PROMPT_DIR', Path(directory)), \
                patch.object(lab, 'ready', return_value=True), \
                patch('backend.app.threading.Thread') as thread:
            with self.assertRaises(RuntimeError):
                lab.submit('What is visible?', 'question')
            self.assertFalse(lab.busy)
            file = Path(directory) / 'qwen.txt'
            file.write_text('New instruction.', encoding='utf-8')
            lab.submit('What is visible?', 'question')
            self.assertEqual(thread.call_args.kwargs['args'][4].prompt, 'New instruction.')

    def test_smol_instruction_reaches_inference(self) -> None:
        lab = Lab()
        lab.settings.model_id = 'smol500'
        lab.settings.save_observations = False
        lab.settings.prompt = 'Only visible facts.'
        with patch('backend.app.requests.post') as post:
            post.return_value.__enter__.return_value.iter_lines.return_value = [
                b'data: {"choices":[{"delta":{"content":"A room"},"finish_reason":"stop"}]}',
                b'data: [DONE]',
            ]
            lab.infer('Describe', 'question', b'frame', 'stamp', lab.settings,
                      lab.orientation_epoch, lab.track_epoch, lab.started)
            content = post.call_args.kwargs['json']['messages'][0]['content']
            self.assertEqual(content[-1]['text'], 'Only visible facts.\nDescribe')
