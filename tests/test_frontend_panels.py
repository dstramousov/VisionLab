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
            {'captured': '2', 'kind': 'question', 'question': 'Second?', 'answer': 'Second answer', 'seconds': 1, 'reasoning': 'Hidden thought',
             'model_id': 'smol22', 'tokens_per_second': 140.5},
            {'captured': '3', 'kind': 'auto', 'answer': 'First observation', 'seconds': 1},
        ]
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=CHROMIUM, args=['--no-sandbox'])
            page = browser.new_page(viewport={'width': 1440, 'height': 900})

            # Inline the real frontend and provide an isolated API/storage fixture.
            version = (FRONTEND.parent / 'VERSION').read_text().strip()
            client = TestClient(app)
            self.addCleanup(client.close)
            html = client.get('/').text
            css_response = client.get(f'/style.css?v={version}')
            js_response = client.get(f'/app.js?v={version}')
            self.assertEqual(css_response.status_code, 200)
            self.assertEqual(js_response.status_code, 200)
            css, js = css_response.text, js_response.text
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
                window.copiedText = null;
                window.rejectClipboard = false;
                Object.defineProperty(navigator, 'clipboard', {{value: {{
                    writeText: async text => {{
                        if (window.rejectClipboard) throw Error('Denied');
                        window.copiedText = text;
                    }},
                }}}});
            """
            html = html.replace(f'<link rel="stylesheet" href="style.css?v={version}">', f'<style>{css}</style>')
            html = html.replace(f'<script src="app.js?v={version}"></script>', f'<script>{fixture}</script><script>{js}</script>')
            page.set_content(html)
            page.locator('#chat .entry').last.wait_for()
            # Settings are mutually exclusive; values survive collapse and restore.
            self.assertTrue(page.locator('#settings-source').is_visible())
            self.assertEqual(page.locator('.settings-content:visible').count(), 1)
            page.click('#settings-analysis-toggle')
            page.fill('#interval', '17')
            page.click('#settings-model-toggle')
            self.assertFalse(page.locator('#settings-analysis').is_visible())
            self.assertTrue(page.locator('#settings-model').is_visible())
            self.assertTrue(page.locator('#save').is_visible())
            page.click('#settings-analysis-toggle')
            self.assertEqual(page.locator('#interval').input_value(), '17')
            self.assertEqual(page.locator('.settings-content:visible').count(), 1)
            self.assertEqual(page.evaluate("localStorage.getItem('visionlab.settings-panel')"), 'analysis')
            page.evaluate("selectSettingsPanel('source', false); initializeSettingsPanels()")
            self.assertTrue(page.locator('#settings-analysis').is_visible())
            self.assertEqual(page.locator('#settings-analysis-toggle').get_attribute('aria-expanded'), 'true')
            page.evaluate("localStorage.setItem('visionlab.settings-panel', 'invalid'); initializeSettingsPanels()")
            self.assertTrue(page.locator('#settings-source').is_visible())
            # Each bubble copies only its own literal text, without metadata or reasoning.
            latest = page.locator('#chat .entry').last
            user = latest.locator('.message-user')
            model = latest.locator('.message-model')
            self.assertGreater(user.bounding_box()['x'], model.bounding_box()['x'])
            user.locator('.message-copy').click()
            self.assertEqual(page.evaluate('window.copiedText'), 'Second?')
            self.assertEqual(user.locator('.copy-feedback').inner_text(), 'Скопировано')
            model.locator('.message-copy').click()
            self.assertEqual(page.evaluate('window.copiedText'), 'Second answer')
            self.assertIn('smol22', model.locator('small').inner_text())
            self.assertIn('140.5', model.locator('small').inner_text())
            self.assertFalse(model.locator('details').evaluate('(el) => el.open'))
            page.evaluate('window.rejectClipboard = true')
            model.locator('.message-copy').click()
            self.assertEqual(model.locator('.copy-feedback').inner_text(), 'Не удалось скопировать')
            page.evaluate('window.rejectClipboard = false')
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
            # Measure actual rendered heights and verify the composer stays inside the column.
            for width, height in ((1728, 880), (1440, 900), (1024, 768), (900, 700)):
                with self.subTest(width=width, height=height):
                    page.set_viewport_size({'width': width, 'height': height})
                    page.click('#chat-toggle')
                    column = page.locator('#right-panels').bounding_box()
                    observations = page.locator('#observations-panel').bounding_box()
                    dialogue = page.locator('#dialog-panel').bounding_box()
                    self.assertLess(observations['height'], 65)
                    self.assertGreater(dialogue['height'], column['height'] * 0.85)
                    self.assertEqual(page.locator('#chat .entry:visible').count(), 2)
                    page.click('#events-toggle')
                    observations = page.locator('#observations-panel').bounding_box()
                    dialogue = page.locator('#dialog-panel').bounding_box()
                    composer = page.locator('#question').bounding_box()
                    self.assertGreater(observations['height'], column['height'] * 0.5)
                    self.assertGreater(observations['height'], dialogue['height'])
                    self.assertLessEqual(composer['y'] + composer['height'], column['y'] + column['height'])
                    self.assertEqual(page.locator('#chat .entry:visible').count(), 1)
                    self.assertEqual(page.locator('#text').input_value(), 'Draft')
                    self.assertEqual(page.locator('#events-toggle').get_attribute('aria-expanded'), 'true')
            page.set_viewport_size({'width': 650, 'height': 800})
            self.assertTrue(page.locator('#text').is_visible())
            page.click('#chat-toggle')
            self.assertEqual(page.locator('#chat .entry:visible').count(), 2)
            # A pending answer cannot copy the placeholder; literal markup stays text.
            events.append({'captured': '5', 'kind': 'question', 'question': '<b>Literal</b>',
                           'answer': '', 'pending': True, 'seconds': 0})
            page.evaluate('renderEvents(' + json.dumps(events) + ')')
            latest = page.locator('#chat .entry').last
            self.assertTrue(latest.locator('.message-model .message-copy').is_disabled())
            self.assertEqual(latest.locator('.message-user .message-text').inner_text(), '<b>Literal</b>')
            self.assertEqual(latest.locator('b').count(), 0)
            browser.close()
