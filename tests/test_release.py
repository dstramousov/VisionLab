"""Check that all release metadata and approval headings agree."""
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from backend.app import app, lab

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTest(unittest.TestCase):
    def test_backend_health(self) -> None:
        """Heartbeat responds without initializing either inference engine."""
        client = TestClient(app)
        self.addCleanup(client.close)
        response = client.get('/api/health')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {'ok': True})

    def test_debug_status_and_frame_guard(self) -> None:
        """Diagnostic telemetry is read-only and stale frame requests fail closed."""
        with TestClient(app) as client:
            status = client.get('/api/status').json()
            self.assertTrue(0 <= status['cpu_percent'] <= 100)
            self.assertIn('state', status['tracking_diagnostics'])
            with lab.lock:
                old_frame, old_stamp = lab.last, lab.last_time
                lab.last, lab.last_time = b'test-frame', 'test-stamp'
            try:
                self.assertEqual(client.get('/api/last?captured=test-stamp').content, b'test-frame')
                self.assertEqual(client.get('/api/last?captured=other-stamp').status_code, 404)
                self.assertEqual(client.get('/api/last').content, b'test-frame')
            finally:
                with lab.lock:
                    lab.last, lab.last_time = old_frame, old_stamp

    def test_version_metadata(self) -> None:
        version = (ROOT / 'VERSION').read_text().strip()
        headings = re.findall(r'^## (.+)$', (ROOT / 'versions.md').read_text(), re.M)
        previous = '0.0.0'
        for heading in headings:
            match = re.fullmatch(r'v(\d+\.\d+\.\d+) -> v(\d+\.\d+\.\d+)', heading)
            self.assertIsNotNone(match, heading)
            self.assertEqual(match.group(1), previous)
            previous = match.group(2)
        self.assertEqual(previous, version)
        changelog = re.findall(r'^## v?(\d+\.\d+\.\d+)$', (ROOT / 'CHANGELOG.md').read_text(), re.M)
        self.assertEqual(changelog[-1], version)
        self.assertIn(f'v{version} · LLMLab Research', (ROOT / 'frontend/index.html').read_text())
        html = (ROOT / 'frontend/index.html').read_text()
        self.assertIn(f'href="style.css?v={version}"', html)
        self.assertIn(f'src="app.js?v={version}"', html)
        self.assertEqual(app.version, version)

    def test_approval_rejects_malformed_last_heading(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(['git', 'init', '-q', directory], check=True)
            for name in ('appr', 'VERSION', 'versions.md'):
                shutil.copy2(ROOT / name, root / name)
            command = ['bash', str(root / 'appr')]
            result = subprocess.run(command, input='n\n', text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('Cancelled.', result.stdout)
            version_file = root / 'versions.md'
            with version_file.open('a') as stream:
                stream.write('\n## v0.0.11\n\nMalformed next release.\n')
            result = subprocess.run(command, input='n\n', text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('invalid latest heading', result.stderr)
