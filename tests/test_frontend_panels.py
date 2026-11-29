"""Optional browser regression tests with a mocked local API.

Requires Playwright and a Chromium executable; no camera or model is used.
"""
import json
import shutil
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

FRONTEND = Path(__file__).resolve().parents[1] / 'frontend'
CHROMIUM = shutil.which('chromium') or shutil.which('chromium-browser')


@unittest.skipUnless(sync_playwright and CHROMIUM, 'Optional Chromium/Playwright unavailable')
class PanelTest(unittest.TestCase):
    def test_panel_switch_and_unread(self) -> None:
        status = TestClient(app).get('/api/status').json()
        status.update(model=True, source_ready=True, auto=False)
        events = [
            {'captured': '1', 'kind': 'question', 'question': 'First?', 'answer': 'First answer', 'seconds': 1},
            {'captured': '2', 'kind': 'question', 'question': 'Second?', 'answer': 'Second answer', 'seconds': 1},
            {'captured': '3', 'kind': 'auto', 'answer': 'First observation', 'seconds': 1},
        ]
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=CHROMIUM, args=['--no-sandbox'])
            page = browser.new_page(viewport={'width': 1440, 'height': 900})

            # Inline the real frontend and provide an isolated API/storage fixture.
            html = (FRONTEND / 'index.html').read_text()
            css = (FRONTEND / 'style.css').read_text()
            js = (FRONTEND / 'app.js').read_text()
            fixture = f"""
                const testStorage = new Map();
                Object.defineProperty(window, 'localStorage', {{value: {{
                    getItem: key => testStorage.get(key) ?? null,
                    setItem: (key, value) => testStorage.set(key, value),
                }}}});
                const testStatus = {json.dumps(status)};
                const testEvents = {json.dumps(events)};
                window.fetch = async path => ({{ok: true, json: async () =>
                    path === '/api/status' ? testStatus : testEvents}});
                window.setInterval = () => 0;
            """
            html = html.replace('<link rel="stylesheet" href="style.css">', f'<style>{css}</style>')
            html = html.replace('<script src="app.js"></script>', f'<script>{fixture}</script><script>{js}</script>')
            page.set_content(html)
            page.locator('#chat .entry').last.wait_for()
            self.assertFalse(page.locator('#events').is_visible())
            self.assertEqual(page.locator('#chat .entry:visible').count(), 2)
            self.assertTrue(page.locator('#text').is_visible())
            self.assertIsNone(page.locator('#text').get_attribute('placeholder'))
            self.assertFalse(page.locator('#observations-unread').is_visible())
            page.locator('#text').fill('Draft')
            page.click('#events-toggle')
            self.assertTrue(page.locator('#events').is_visible())
            self.assertEqual(page.locator('#chat .entry:visible').count(), 1)
            self.assertIn('Second answer', page.locator('#chat .entry:visible').inner_text())
            self.assertEqual(page.locator('#text').input_value(), 'Draft')
            self.assertGreater(page.locator('#observations-panel').bounding_box()['height'], page.locator('#dialog-panel').bounding_box()['height'])
            page.click('#chat-toggle')
            self.assertEqual(page.locator('#chat .entry:visible').count(), 2)
            # Streaming changes must not increment the completed-event badge.
            events.append({'captured': '4', 'kind': 'auto', 'answer': 'Partial', 'seconds': 1, 'pending': True})
            page.evaluate('renderEvents(' + json.dumps(events) + ')')
            self.assertFalse(page.locator('#observations-unread').is_visible())
            events[-1].update(answer='Final observation', pending=False)
            page.evaluate('renderEvents(' + json.dumps(events) + ')')
            self.assertEqual(page.locator('#observations-unread').inner_text(), '1')
            self.assertFalse(page.locator('#events').is_visible())
            page.click('#events-toggle')
            self.assertFalse(page.locator('#observations-unread').is_visible())
            self.assertEqual(page.evaluate("localStorage.getItem('visionlab.right-panel')"), 'events')
            page.evaluate("selectPanel('chat', false); initializePanels()")
            self.assertEqual(page.locator('#right-panels').get_attribute('data-expanded'), 'events')
            self.assertEqual(page.locator('#chat .entry:visible').count(), 1)
            page.set_viewport_size({'width': 650, 'height': 800})
            self.assertTrue(page.locator('#text').is_visible())
            page.click('#chat-toggle')
            self.assertEqual(page.locator('#chat .entry:visible').count(), 2)
            browser.close()
