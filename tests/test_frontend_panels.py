"""Optional browser regression tests with a mocked local API.

Requires Playwright and a Chromium executable; no camera or model is used.
"""
import base64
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
            page.set_default_timeout(5000)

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
                window.healthMode = 'online';
                window.cameraSequence = 0;
                window.cameraPayload = '';
                const testEvents = {json.dumps(events)};
                window.fetch = async (path, options) => {{
                    if (path === '/api/health') {{
                        if (window.healthMode === 'offline') throw Error('Connection refused');
                        if (window.healthMode === 'timeout') return new Promise((resolve, reject) => {{
                            options.signal.addEventListener('abort', () => reject(Error('Timeout')), {{once:true}});
                        }});
                        return {{ok: true, json: async () => ({{ok: true}})}};
                    }}
                    if (path.startsWith('/api/camera/frame?')) {{
                        const params = new URL(path, 'http://vision.test').searchParams;
                        if (!testStatus.camera || !cameraPayload || Number(params.get('after')) === cameraSequence || Number(params.get('epoch')) !== testStatus.source_epoch)
                            return new Response(null, {{status:204}});
                        return new Response(Uint8Array.from(atob(cameraPayload), c => c.charCodeAt(0)), {{headers:{{'X-Frame-Sequence':String(cameraSequence),'Content-Type':'image/jpeg'}}}});
                    }}
                    if (path === '/api/motion') {{
                        const command=JSON.parse(options.body);
                        testStatus.motion={{enabled:command.enabled,active:false,boxes:[],intensity:0}};
                    }}
                    if (path === '/api/rules/motion-yolo') {{
                        const command=JSON.parse(options.body);
                        window.lastRuleCommand=command;
                        testStatus.event_rule={{enabled:command.enabled,running:false,queued:0,completed:0,last_confirmed:{{}}}};
                    }}
                    if (path.startsWith('/api/track/multi/')) {{
                        testStatus.multi_tracking_enabled=path.endsWith('/true');
                    }}
                    if (path === '/api/dialog/clear') {{
                        for (let i = testEvents.length - 1; i >= 0; i--) {{
                            if (testEvents[i].kind === 'question') testEvents.splice(i, 1);
                        }}
                    }}
                    if (path === '/api/detect/config') {{
                        const command=JSON.parse(options.body);
                        window.lastTuning=command;
                        testStatus.detector_config.request.confidence=command.confidence;
                        testStatus.detector_config.interval=command.interval;
                        return {{ok:true,json:async()=>testStatus.detector_config}};
                    }}
                    if (path === '/api/settings') {{
                        Object.assign(testStatus.settings, JSON.parse(options.body));
                    }}
                    if (path === '/api/control/auto-on' || path === '/api/control/auto-off') {{
                        testStatus.auto=path.endsWith('/auto-on');
                    }}
                    if (path === '/api/control/camera-on') {{
                        testStatus.camera = testStatus.camera_active = testStatus.source_ready = true;
                        testStatus.source_epoch++;
                    }}
                    if (path === '/api/image' && options?.method === 'POST') {{
                        testStatus.static_image = testStatus.source_ready = true;
                        testStatus.video_file = null;
                        testStatus.photo_size = [400, 200];
                    }}
                    if (path.startsWith('/api/video?name=') && options?.method === 'POST') {{
                        testStatus.static_image = false;
                        testStatus.source_ready = true;
                        testStatus.video_file = {{id:'movie',name:'test.mp4',frames:100,frame:0,
                            fps:10,position:0,duration:10,playing:false,rate:1,size:[400,200],working_size:[400,200]}};
                    }}
                    if (path === '/api/video/clear') {{
                        testStatus.video_file = null;
                        testStatus.source_ready = false;
                        testStatus.detection = null;
                    }}
                    if (path.startsWith('/api/video/control/')) {{
                        const action = path.split('/').at(-1), value = JSON.parse(options.body);
                        const media = testStatus.video_file;
                        if(action==='play')media.playing=true;
                        if(action==='pause')media.playing=false;
                        if(action==='rate')media.rate=value.rate;
                        if(['seek','next','previous','stop'].includes(action)){{
                            media.playing=false;
                            media.frame=action==='seek'?value.frame:action==='next'?media.frame+1:action==='previous'?media.frame-1:0;
                            media.position=media.frame/media.fps;
                            testStatus.detection=null;
                        }}
                    }}
                    if (path === '/api/control/camera-off') {{
                        testStatus.camera = testStatus.camera_active = testStatus.source_ready = false;
                        testStatus.source_epoch++;
                    }}
                    if (path === '/api/image/clear') {{
                        testStatus.static_image = testStatus.source_ready = false;
                        testStatus.detection = null;
                    }}
                    if (path === '/api/question') {{
                        const {{text}} = JSON.parse(options.body);
                        testEvents.push({{captured: 'new', kind: 'question', question: text,
                            answer: '', pending: true, seconds: 0}});
                    }}
                    return {{ok: true, json: async () =>
                        path === '/api/status' ? testStatus : testEvents}};
                }};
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
            import cv2
            import numpy as np
            jpg = cv2.imencode('.jpg', np.zeros((200, 400, 3), dtype=np.uint8))[1].tobytes()
            page.route('http://vision.test/api/**', lambda route: route.fulfill(status=200, content_type='image/jpeg', body=jpg))
            html = html.replace('<head>', '<head><base href="http://vision.test/">')
            page.set_content(html)
            page.locator('#chat .entry').last.wait_for()
            # Default proportions match the wide visual workspace; titles show readiness.
            widths = page.evaluate("[...document.querySelectorAll('main > aside, main > .center')].map(el=>el.getBoundingClientRect().width)")
            for width, fraction in zip(widths, (.21, .57, .22)):
                self.assertAlmostEqual(width / sum(widths), fraction, delta=.002)
            self.assertIn('События', page.locator('#events-toggle').inner_text())
            title = page.locator('#chat-title')
            self.assertEqual(title.get_attribute('data-state'), 'ready')
            self.assertEqual(title.evaluate('el=>getComputedStyle(el).color'), 'rgb(23, 98, 59)')
            page.evaluate("async()=>{testStatus.model=false;testStatus.model_active=true;await refresh()}")
            self.assertEqual(title.get_attribute('data-state'), 'off')
            self.assertEqual(title.evaluate('el=>getComputedStyle(el).color'), 'rgb(81, 72, 58)')
            self.assertEqual(title.get_attribute('title'), 'Модель загружается')
            page.evaluate("async()=>{testStatus.model=false;testStatus.model_active=false;await refresh()}")
            self.assertEqual(title.get_attribute('data-state'), 'off')
            page.evaluate("async()=>{testStatus.model=true;await refresh()}")
            self.assertEqual(title.get_attribute('data-state'), 'ready')
            # Device labels remain friendly and mode options follow the selected camera.
            page.evaluate("""async()=>{
                window.savedCameraSettings={...testStatus.settings};
                testStatus.camera_devices=[
                    {id:'/dev/v4l/by-id/sony',device:'/dev/video0',name:'Sony PlayStation Eye',modes:[{width:640,height:480,fps:30,format:'YUYV'}]},
                    {id:'/dev/v4l/by-id/general',device:'/dev/video1',name:'GENERAL WEBCAM',modes:[{width:640,height:480,fps:30,format:'MJPG'},{width:1920,height:1080,fps:30,format:'MJPG'}]}
                ];await refresh();
            }""")
            self.assertEqual(page.locator('#camera option').all_text_contents(), ['Sony PlayStation Eye', 'GENERAL WEBCAM'])
            page.select_option('#camera', '/dev/v4l/by-id/general')
            page.wait_for_function("!cameraEditing && testStatus.settings.camera==='/dev/v4l/by-id/general'")
            page.select_option('#resolution', '1920x1080')
            page.wait_for_function("!cameraEditing && testStatus.settings.width===1920")
            self.assertEqual(page.locator('#fps option').all_text_contents(), ['30'])
            page.evaluate("async()=>{testStatus.camera_devices.pop();await refresh()}")
            self.assertEqual(page.locator('#camera option').all_text_contents(), ['Выбранная камера недоступна', 'Sony PlayStation Eye'])
            page.evaluate("async()=>{testStatus.camera_devices=[];testStatus.settings=window.savedCameraSettings;await refresh()}")
            # Settings are independent; values survive collapse and restore.
            self.assertTrue(page.locator('#settings-source').is_visible())
            self.assertEqual(page.locator('.settings-content:visible').count(), 1)
            page.click('#settings-model-toggle')
            self.assertTrue(page.locator('#model').is_visible())
            self.assertFalse(page.locator('#max_tokens').is_visible())
            self.assertFalse(page.locator('#thinking-control').is_visible())
            page.click('#model-advanced > summary')
            self.assertTrue(page.locator('#thinking-control').is_visible())
            self.assertFalse(page.locator('#thinking').is_checked())
            page.evaluate("loadSettings({...testStatus,settings:{...testStatus.settings,model_id:'smol500',thinking:false}})")
            self.assertFalse(page.locator('#thinking-control').is_visible())
            page.evaluate("loadSettings({...testStatus,settings:{...testStatus.settings,thinking:true}})")
            self.assertTrue(page.locator('#thinking').is_checked())
            page.evaluate("loadSettings(testStatus)")
            page.fill('#max_tokens', '777')
            page.click('#settings-storage-toggle')
            self.assertTrue(page.locator('#settings-source').is_visible())
            self.assertTrue(page.locator('#settings-model').is_visible())
            self.assertTrue(page.locator('#settings-storage').is_visible())
            self.assertTrue(page.locator('#save').is_visible())
            page.click('#settings-model-toggle')
            self.assertFalse(page.locator('#settings-model').is_visible())
            self.assertEqual(page.locator('.settings-content:visible').count(), 2)
            page.click('#settings-model-toggle')
            self.assertEqual(page.locator('#max_tokens').input_value(), '777')
            self.assertEqual(page.locator('.settings-content:visible').count(), 3)
            page.click('#settings-tracking-toggle')
            self.assertEqual(page.locator('.settings-content:visible').count(), 4)
            saved = page.evaluate("JSON.parse(localStorage.getItem('visionlab.settings-panels'))")
            self.assertCountEqual(saved, ['source', 'model', 'storage', 'tracking'])
            page.evaluate("setSettingsPanels([], false); initializeSettingsPanels()")
            self.assertEqual(page.locator('.settings-content:visible').count(), 4)
            self.assertEqual(page.locator('#settings-model-toggle').get_attribute('aria-expanded'), 'true')
            for panel in ('source', 'model', 'storage', 'tracking'):
                page.click(f'#settings-{panel}-toggle')
            self.assertEqual(page.locator('.settings-content:visible').count(), 0)
            page.evaluate("initializeSettingsPanels()")
            self.assertEqual(page.locator('.settings-content:visible').count(), 0)
            page.evaluate("localStorage.setItem('visionlab.settings-panels', '[\"analysis\",\"engineering\"]'); initializeSettingsPanels()")
            for panel in ('model', 'storage', 'tracking'):
                self.assertTrue(page.locator(f'#settings-{panel}').is_visible())
            page.evaluate("localStorage.setItem('visionlab.settings-panels', 'invalid'); initializeSettingsPanels()")
            self.assertTrue(page.locator('#settings-source').is_visible())
            self.assertEqual(page.locator('.settings-content:visible').count(), 1)
            for removed in ('settings-analysis', 'settings-instruction', 'settings-engineering', 'prompt', 'auto', 'emergency-clear'):
                self.assertEqual(page.locator(f'#{removed}').count(), 0)
            for control in ('save_observations', 'save_frames', 'save_motion_frames'):
                self.assertEqual(page.locator(f'#settings-storage #{control}').count(), 1)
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
            self.assertEqual(page.locator('#text').get_attribute('placeholder'), 'Ищи людей и очки…')
            self.assertEqual(page.locator('#detect-classes').get_attribute('readonly'), '')
            self.assertEqual(page.locator('#target').count(), 0)
            page.evaluate("async()=>{testStatus.model=false;testStatus.source_ready=false;await refresh()}")
            self.assertTrue(page.locator('#question button').is_enabled())
            page.evaluate("async()=>{testStatus.model=true;testStatus.source_ready=true;await refresh()}")
            self.assertEqual(page.locator('#observations-unread').get_attribute('data-state'), 'read')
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
            self.assertEqual(page.locator('#observations-unread').get_attribute('data-state'), 'read')
            events[-1].update(answer='Final observation', pending=False)
            page.evaluate('renderEvents(' + json.dumps(events) + ')')
            self.assertEqual(page.locator('#observations-unread').get_attribute('data-state'), 'unread')
            self.assertFalse(page.locator('#events').is_visible())
            page.click('#events-toggle')
            self.assertEqual(page.locator('#observations-unread').get_attribute('data-state'), 'read')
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
            # Completed model messages use safe Markdown, short stamps and literal HTML.
            page.evaluate("""() => {
                renderEvents([{kind:'question', captured:'2026-12-01T14:19:53.525+02:00',
                    question:'Formatting', answer:'**Bold** <img src=x onerror=alert(1)>\\n- item',
                    model_id:'qwen', seconds:1.2}]);
            }""")
            self.assertEqual(page.locator('#chat .message-model strong').inner_text(), 'Bold')
            self.assertEqual(page.locator('#chat .message-model img').count(), 0)
            self.assertEqual(page.locator('#chat .message-model li').inner_text(), 'item')
            self.assertIn('14:19:53', page.locator('#chat .message-model small').inner_text())
            self.assertEqual(page.locator('#chat .message-model small').get_attribute('title'),
                             '2026-12-01T14:19:53.525+02:00')
            # A new submission resumes follow even while reading an older exchange.
            page.set_viewport_size({'width': 1440, 'height': 900})
            page.evaluate("""() => {
                testEvents.splice(0, testEvents.length);
                for (let i = 0; i < 20; i++) testEvents.push({captured: String(i),
                    kind: 'question', question: 'Question ' + i,
                    answer: 'Long answer '.repeat(60), seconds: 1});
                renderEvents(testEvents);
                document.getElementById('chat').scrollTop = 0;
            }""")
            distance = "el => el.scrollHeight - el.clientHeight - el.scrollTop"
            chat = page.locator('#chat')
            self.assertGreater(chat.evaluate(distance), 500)
            page.fill('#text', 'New question from Enter')
            page.press('#text', 'Enter')
            page.wait_for_function("testEvents.at(-1).question === 'New question from Enter'")
            page.locator('#chat .entry').last.get_by_text('New question from Enter').wait_for()
            self.assertLess(chat.evaluate(distance), 4)
            # Simulate incremental generation and completion.
            page.evaluate("testEvents.at(-1).answer = 'Streaming answer '.repeat(200); renderEvents(testEvents)")
            self.assertLess(chat.evaluate(distance), 4)
            chat.evaluate('el => el.scrollTop = 100')
            page.evaluate("testEvents.at(-1).answer += 'More text '.repeat(200); renderEvents(testEvents)")
            self.assertAlmostEqual(chat.evaluate('el => el.scrollTop'), 100, delta=2)
            page.evaluate("testEvents.at(-1).pending = false; renderEvents(testEvents)")
            self.assertAlmostEqual(chat.evaluate('el => el.scrollTop'), 100, delta=2)
            page.fill('#text', 'New question from button')
            page.click('#question button')
            page.locator('#chat .entry').last.get_by_text('New question from button').wait_for()
            self.assertLess(chat.evaluate(distance), 4)
            page.evaluate("testEvents.at(-1).answer = 'Final answer '.repeat(100); testEvents.at(-1).pending = false; renderEvents(testEvents)")
            self.assertLess(chat.evaluate(distance), 4)
            # Submission from observation mode does not change the selected panel.
            chat.evaluate('el => el.scrollTop = 0')
            page.click('#events-toggle')
            page.fill('#text', 'Question while observing')
            page.press('#text', 'Enter')
            page.locator('#chat .entry').last.get_by_text('Question while observing').wait_for()
            self.assertEqual(page.locator('#right-panels').get_attribute('data-expanded'), 'events')
            page.click('#chat-toggle')
            self.assertLess(chat.evaluate(distance), 4)
            # Copy all exchanges, not the observation feed or hidden reasoning.
            page.evaluate("testEvents.at(-1).pending = false; testEvents.at(-1).answer = 'Last response'; testEvents.at(-1).model_id = 'smol22'; testEvents.push({kind:'auto', captured:'last', answer:'Unrelated observation', seconds:1}); renderEvents(testEvents)")
            page.click('#chat-copy')
            copied = page.evaluate('window.copiedText')
            self.assertIn('Question 0', copied)
            self.assertIn('Last response', copied)
            self.assertIn('smol22', copied)
            self.assertNotIn('Unrelated observation', copied)
            chat.evaluate('el => el.scrollTop = 0')
            page.click('#chat-bottom')
            self.assertLess(chat.evaluate(distance), 4)
            page.click('#chat-clear')
            page.wait_for_function("document.querySelectorAll('#chat .entry').length === 0")
            self.assertEqual(page.locator('#right-panels').get_attribute('data-expanded'), 'chat')
            self.assertTrue(page.locator('#chat-copy').is_disabled())
            page.click('#events-toggle')
            self.assertIn('Unrelated observation', page.locator('#events').inner_text())
            # Detector and language model can be ready at the same time.
            page.evaluate("""async () => {
                testStatus.detector_ready = true;
                testStatus.detector_active = true;
                testStatus.static_image = true;
                testStatus.detection = {revision: 7, counts: {person: 2, dog: 1}, seconds: 0.3, device: 'cuda:0', detections:[
                    {label:'person',confidence:.9,box:[.1,.1,.3,.9]},
                    {label:'person',confidence:.8,box:[.4,.1,.6,.9]},
                    {label:'dog',confidence:.7,box:[.7,.4,.9,.9]}]};
                await refresh();
            }""")
            page.locator('#detection-overlay rect').first.wait_for()
            self.assertTrue(page.locator('#detect-run').is_enabled())
            self.assertTrue(page.locator('#question button').is_enabled())
            self.assertTrue(page.locator('#detection-image').is_visible())
            self.assertFalse(page.locator('#cam').is_visible())
            self.assertEqual(page.locator('main .bottom').count(), 0)
            self.assertTrue(page.locator('#quick-motion').is_disabled())
            self.assertTrue(page.locator('#quick-analyze').is_disabled())
            self.assertEqual(page.locator('#workspace > *').count(), 3)
            self.assertTrue(page.locator('#photo-pick').is_visible())
            self.assertIn('person: 2', page.locator('#detect-result').inner_text())
            rects=page.locator('#detection-overlay rect')
            self.assertEqual(rects.count(),3)
            self.assertEqual(rects.nth(0).get_attribute('stroke'),rects.nth(1).get_attribute('stroke'))
            self.assertNotEqual(rects.nth(0).get_attribute('stroke'),rects.nth(2).get_attribute('stroke'))
            self.assertEqual(page.locator('#detection-overlay text').count(),0)
            rects.first.focus()
            self.assertIn('90.0%',page.locator('#detection-tooltip').inner_text())
            self.assertIn('80 × 160 px',page.locator('#detection-tooltip').inner_text())
            bounds=rects.first.bounding_box()
            page.mouse.move(bounds['x']+bounds['width']/2,bounds['y']+1)
            self.assertTrue(page.locator('#detection-tooltip').is_visible())
            page.mouse.click(bounds['x']+bounds['width']/2,bounds['y']+1)
            self.assertIn('selected',rects.first.get_attribute('class'))
            # Verify the overlay uses the letterboxed image dimensions, not the viewport.
            overlay = page.locator('#detection-overlay')
            box = overlay.bounding_box()
            self.assertAlmostEqual(box['width']/box['height'],2,delta=.02)
            viewport=page.locator('#viewport').bounding_box()
            self.assertAlmostEqual(box['x']+box['width']/2,viewport['x']+viewport['width']/2,delta=2)
            old_center=viewport['width']
            right_width=page.locator('#right-panels').bounding_box()['width']
            bar=page.locator('#split-right').bounding_box()
            page.mouse.move(bar['x']+bar['width']/2,bar['y']+100)
            page.mouse.down()
            page.mouse.move(bar['x']+bar['width']/2+100,bar['y']+100,steps=5)
            page.mouse.up()
            self.assertAlmostEqual(page.locator('#viewport').bounding_box()['width'],old_center+min(100,right_width-240),delta=3)
            self.assertIsNotNone(page.evaluate("JSON.parse(localStorage.getItem('visionlab.split-widths'))"))
            page.locator('#split-right').dblclick()
            self.assertAlmostEqual(page.locator('#viewport').bounding_box()['width'],old_center,delta=2)
            left=page.locator('#split-left').bounding_box()
            page.mouse.move(left['x']+left['width']/2,left['y']+100)
            page.mouse.down()
            page.mouse.move(left['x']+left['width']/2-60,left['y']+100,steps=4)
            page.mouse.up()
            self.assertGreater(page.locator('#viewport').bounding_box()['width'],old_center+40)
            page.locator('#split-left').dblclick()
            page.click('#settings-detector-toggle')
            self.assertTrue(page.locator('#detect-confidence').is_visible())
            self.assertFalse(page.locator('#show-boxes').is_visible())
            page.click('#detector-visualization > summary')
            page.uncheck('#show-boxes')
            self.assertFalse(overlay.is_visible())
            page.check('#show-boxes')
            self.assertTrue(overlay.is_visible())
            # One-shot search displays its own frozen JPEG and never replaces background counts.
            page.evaluate("""async () => {
                testStatus.search_result = {revision: 17, captured: 'search', snapshot_search: true,
                    counts: {'potted plant':2}, seconds: 0.2, device: 'cuda:0', detections:[
                    {label:'potted plant',confidence:.44,box:[.1,.1,.3,.4]},
                    {label:'potted plant',confidence:.4,box:[.4,.1,.6,.5]}]};
                testStatus.requested_view = 'snapshot'; testStatus.view_revision++;
                await refresh();
            }""")
            page.wait_for_function("visibleDetection?.snapshot_search === true")
            self.assertEqual(page.locator('#detection-overlay rect').count(), 2)
            self.assertIn('/api/search/frame?r=17', page.locator('#detection-image').get_attribute('src'))
            self.assertEqual(page.locator('#live').inner_text(), 'КАДР ПОИСКА')
            self.assertIn('person: 2', page.locator('#detect-result').inner_text())
            page.click('#snapshot-view')
            page.wait_for_function("visibleDetection?.revision === 7")
            self.assertEqual(page.locator('#detection-overlay rect').count(), 3)
            page.click('#snapshot-view')
            page.wait_for_function("visibleDetection?.revision === 17")
            page.evaluate("async()=>{testStatus.search_result=null;await refresh();}")
            self.assertFalse(page.locator('#snapshot-view').is_visible())
            page.evaluate("async () => {testStatus.detection = null; await refresh();}")
            self.assertFalse(page.locator('#detection-image').is_visible())
            self.assertTrue(page.locator('#detect-clear').is_disabled())
            self.assertEqual(page.locator('#detect-clear').inner_text(), 'Стоп и сброс')
            self.assertIn('Motion → YOLOE', page.locator('#detect-clear').get_attribute('title'))
            page.evaluate("async () => {testStatus.event_rule.enabled=true; await refresh();}")
            self.assertTrue(page.locator('#detect-clear').is_enabled())
            page.evaluate("async () => {testStatus.event_rule.enabled=false; await refresh();}")
            page.evaluate("async () => {testStatus.static_image=false; testStatus.camera=true;testStatus.camera_active=true; await refresh();}")
            self.assertTrue(page.locator('#cam').is_visible())
            self.assertEqual(page.locator('main .bottom').count(), 0)
            self.assertEqual(page.locator('#settings-diagnostics-toggle').count(), 0)
            page.click('#debug-open')
            self.assertTrue(page.locator('#debug-panel-system').is_visible())
            self.assertEqual(page.locator('#debug-tabs [role=tab]').count(), 5)
            page.click('#debug-tab-testing')
            self.assertTrue(page.locator('#debug-dialog #compare-frame').is_visible())
            self.assertEqual(page.locator('#debug-dialog #quick-analyze').count(), 0)
            self.assertEqual(page.locator('#quick-analyze').count(), 1)
            self.assertEqual(page.locator('#snapshot, #prompt-file, #settings-model #compare-frame').count(), 0)
            self.assertEqual(page.locator('#settings-dispatcher #interval').count(), 0)
            self.assertEqual(page.locator('#debug-panel-testing #interval').count(), 1)
            self.assertFalse(page.locator('#rule-scene-analysis').is_checked())
            page.click('#debug-close')
            self.assertFalse(page.locator('#debug-dialog').is_visible())
            # Periodic analysis is independent of the event dispatcher and Motion.
            analyze = page.locator('#quick-analyze')
            analyze_label = page.locator('label:has(#quick-analyze)')
            dispatcher_label = page.locator('label:has(#quick-auto)')
            self.assertTrue(analyze.is_visible())
            self.assertIn('Qwen Auto', analyze_label.inner_text())
            self.assertIn('Dispatcher', dispatcher_label.inner_text())
            self.assertIn('Tracking', page.locator('label:has(#quick-track)').inner_text())
            self.assertEqual(analyze_label.get_attribute('data-state'), 'off')
            page.check('#quick-analyze')
            page.wait_for_function('testStatus.auto && !quickBusy')
            self.assertEqual(analyze_label.get_attribute('data-state'), 'active')
            self.assertFalse(page.locator('#quick-motion').is_checked())
            self.assertFalse(page.locator('#quick-auto').is_checked())
            page.evaluate("async()=>{testStatus.llm.role='auto';await refresh();}")
            self.assertEqual(analyze_label.get_attribute('data-state'), 'busy')
            page.evaluate("async()=>{testStatus.llm.role=null;await refresh();}")
            page.uncheck('#quick-analyze')
            page.wait_for_function('!testStatus.auto && !quickBusy')
            self.assertEqual(analyze_label.get_attribute('data-state'), 'off')
            # A semantic command changes backend state without a browser click.
            page.evaluate("async()=>{testStatus.auto=true;await refresh();}")
            self.assertTrue(analyze.is_checked())
            page.evaluate("async()=>{testStatus.auto=false;await refresh();}")
            self.assertFalse(analyze.is_checked())
            self.assertEqual(page.locator('label:has(#quick-yolo)').get_attribute('data-state'), 'idle')
            page.evaluate("async()=>{testStatus.detector_error='Test error';await refresh();}")
            self.assertEqual(page.locator('label:has(#quick-yolo)').get_attribute('data-state'), 'error')
            page.evaluate("async()=>{testStatus.detector_error='';await refresh();}")
            self.assertFalse(page.locator('#photo-pick').is_visible())
            page.click('#mode-photo')
            page.wait_for_function("document.getElementById('mode-photo').getAttribute('aria-pressed')==='true'")
            self.assertFalse(page.locator('#cam').is_visible())
            self.assertFalse(page.evaluate('testStatus.camera_active'))
            self.assertTrue(page.locator('#photo-pick').is_visible())
            page.evaluate("async () => {testStatus.static_image=true;testStatus.source_ready=true; await refresh();}")
            page.click('#mode-video')
            page.wait_for_function("document.getElementById('mode-video').getAttribute('aria-pressed')==='true'")
            self.assertFalse(page.evaluate('testStatus.static_image'))
            self.assertTrue(page.locator('#cam').is_visible())
            # Source controls exist exactly once, in the left section only.
            for control in ('photo', 'photo-pick', 'photo-clear', 'photo-name', 'cam'):
                self.assertEqual(page.locator(f'#{control}').count(), 1)
                self.assertEqual(page.locator(f'#settings-source #{control}').count(), 1)
                self.assertEqual(page.locator(f'#workspace #{control}').count(), 0)
            self.assertFalse(page.locator('#focus-clear').is_visible())
            page.click('#settings-tracking-toggle')
            self.assertTrue(page.locator('#focus-clear').is_visible())
            page.click('#settings-tracking-toggle')
            self.assertEqual(page.locator('#source-indicator').inner_text(), 'Выкл.')
            page.evaluate("payload => {window.cameraPayload=payload;window.cameraSequence=1;}", base64.b64encode(jpg).decode())
            page.click('#cam')
            page.wait_for_function("document.getElementById('source-indicator').textContent === 'LIVE'")
            page.wait_for_function("cameraPreview?.url && document.getElementById('video').naturalWidth === 400")
            first_url = page.locator('#video').get_attribute('src')
            white = cv2.imencode('.jpg', np.full((100, 200, 3), 255, np.uint8))[1].tobytes()
            page.evaluate("payload => {window.cameraPayload=payload;window.cameraSequence=2;}", base64.b64encode(white).decode())
            page.wait_for_function("document.getElementById('video').naturalWidth === 200")
            self.assertNotEqual(page.locator('#video').get_attribute('src'), first_url)
            page.wait_for_function("cameraPreview?.stalled && document.getElementById('live').textContent === 'НЕТ КАДРОВ'")
            self.assertIsNone(page.locator('#video').get_attribute('src'))
            page.evaluate("payload => {window.cameraPayload=payload;window.cameraSequence=3;}", base64.b64encode(jpg).decode())
            page.wait_for_function("cameraPreview?.url && !cameraPreview.stalled && document.getElementById('video').naturalWidth === 400")
            page.click('#cam')
            page.wait_for_function("testStatus.camera_active === false")
            page.wait_for_function("document.getElementById('source-indicator').dataset.state === 'off'")
            self.assertIsNone(page.locator('#video').get_attribute('src'))
            self.assertIsNone(page.evaluate("cameraPreview"))
            page.click('#cam')
            page.wait_for_function("document.getElementById('source-indicator').textContent === 'LIVE'")
            page.click('#mode-photo')
            page.wait_for_function("document.getElementById('source-indicator').textContent === 'Нет файла'")
            with page.expect_file_chooser() as chooser:
                page.click('#photo-pick')
            chooser.value.set_files({'name': 'test-source.jpg', 'mimeType': 'image/jpeg', 'buffer': jpg})
            page.wait_for_function("document.getElementById('photo-name').textContent.includes('test-source.jpg')")
            self.assertEqual(page.locator('#source-indicator').get_attribute('data-state'), 'ready')
            self.assertTrue(page.locator('#detect-run').is_enabled())
            self.assertTrue(page.locator('#question button').is_enabled())
            self.assertFalse(page.locator('#cam').is_visible())
            page.click('#photo-clear')
            page.wait_for_function("document.getElementById('source-indicator').textContent === 'Нет файла'")
            self.assertTrue(page.locator('#photo-clear').is_disabled())
            # The same file picker selects MP4. Transport controls never appear for a photo or camera.
            self.assertFalse(page.locator('#file-player').is_visible())
            self.assertEqual(page.locator('#mode-photo').inner_text(), 'Фото / Видео')
            self.assertEqual(page.locator('#mode-video').inner_text(), 'Live Cam')
            with page.expect_file_chooser() as chooser:
                page.click('#photo-pick')
            chooser.value.set_files({'name': 'test.mp4', 'mimeType': 'video/mp4', 'buffer': b'test'})
            page.wait_for_function("document.getElementById('photo-name').textContent.includes('test.mp4')")
            self.assertTrue(page.locator('#file-player').is_visible())
            self.assertFalse(page.locator('#cam').is_visible())
            self.assertTrue(page.locator('#question button').is_enabled())
            self.assertIn('00:00.0 / 00:10', page.locator('#video-time').inner_text())
            self.assertIn('/api/video/frame?id=movie&frame=0', page.locator('#video').get_attribute('src'))
            page.click('#video-play')
            page.wait_for_function("document.getElementById('video-play').title==='Пауза'")
            self.assertIn('/api/stream?file=movie', page.locator('#video').get_attribute('src'))
            # Feed paired JPEG/track packets through the actual browser live-view code.
            page.evaluate("""jpeg => {
                window.liveTestRevision=1;
                const bytes=Uint8Array.from(atob(jpeg), c=>c.charCodeAt(0));
                const originalFetch=window.fetch;
                window.fetch=async (path,options)=>{
                    if(!path.startsWith('/api/detect/live?'))return originalFetch(path,options);
                    const revision=window.liveTestRevision;
                    if(Number(path.split('=').at(-1))===revision)return new Response(null,{status:204});
                    const metadata={revision,epoch:testStatus.source_epoch,source:'movie',video_frame:revision,
                        motion:testStatus.motion?.enabled?{enabled:true,active:true,boxes:[[.2,.2,.3,.4]],intensity:3}:null,
                        counts:{person:1},detections:[{track_id:42,label:'person',confidence:.9,tracked:true,
                        box:[.1+revision*.03,.1,.4+revision*.03,.8]}]};
                    const header=new TextEncoder().encode(JSON.stringify(metadata));
                    const packet=new Uint8Array(4+header.length+bytes.length);
                    new DataView(packet.buffer).setUint32(0,header.length);
                    packet.set(header,4);packet.set(bytes,4+header.length);
                    return new Response(packet,{status:200});
                };
                testStatus.detector_auto=true;testStatus.detector_ready=true;
                return refresh();
            }""", base64.b64encode(jpg).decode())
            page.wait_for_function("liveReady && visibleDetection?.revision===1")
            self.assertTrue(page.locator('#detection-image').is_visible())
            self.assertFalse(page.locator('#video').is_visible())
            self.assertIn('ТРЕКИНГ', page.locator('#live').inner_text())
            page.check('#quick-motion')
            page.wait_for_function('testStatus.motion.enabled && !quickBusy')
            page.evaluate('window.liveTestRevision=10')
            page.locator('#motion-overlay rect').first.wait_for()
            page.uncheck('#quick-track')
            page.wait_for_function('!testStatus.multi_tracking_enabled && !quickBusy')
            page.check('#quick-track')
            page.wait_for_function('testStatus.multi_tracking_enabled && !quickBusy')
            page.uncheck('#quick-motion')
            page.wait_for_function('!testStatus.motion.enabled && !quickBusy')
            page.evaluate('window.liveTestRevision=1')
            page.wait_for_function('visibleDetection?.revision===1')
            self.assertFalse(page.locator('#motion-overlay').is_visible())
            rect=page.locator('#detection-overlay rect')
            self.assertEqual(rect.get_attribute('data-key'),'42')
            first_x=float(rect.get_attribute('x'))
            page.evaluate("window.firstRect=document.querySelector('#detection-overlay rect');window.liveTestRevision=2")
            page.wait_for_function("visibleDetection?.revision===2")
            self.assertGreater(float(rect.get_attribute('x')),first_x)
            self.assertTrue(page.evaluate("window.firstRect===document.querySelector('#detection-overlay rect')"))
            rect.focus()
            self.assertIn('Трек #42',page.locator('#detection-tooltip').inner_text())
            page.click('#detect-view')
            page.wait_for_function("!liveKey && document.getElementById('video').getAttribute('src')==='/api/stream?file=movie'")
            page.click('#detect-view')
            page.wait_for_function("liveReady && visibleDetection?.revision===2")
            page.click('#video-play')
            page.wait_for_function("document.getElementById('video-play').title==='Воспроизведение'")
            self.assertFalse(page.locator('#detection-overlay').is_visible())
            self.assertFalse(page.evaluate('!!liveKey'))
            page.evaluate("testStatus.detector_auto=false;refresh()")
            page.check('#quick-motion')
            page.wait_for_function('testStatus.motion.enabled && !quickBusy')
            page.check('#quick-auto')
            page.wait_for_function('testStatus.event_rule.enabled && !quickBusy')
            self.assertTrue(page.locator('#quick-yolo').is_disabled())
            self.assertEqual(page.locator('label:has(#quick-auto)').get_attribute('data-state'), 'idle')
            self.assertFalse(page.locator('#quick-analyze').is_checked())
            self.assertFalse(page.locator('#detect-interval').is_disabled())
            self.assertEqual(page.evaluate('lastRuleCommand.schedule.interval'), .2)
            self.assertEqual(page.evaluate('lastRuleCommand.quiet_seconds'), 5)
            page.evaluate("async()=>{document.getElementById('detect-interval').value='0.5';await applyDetectorTuning()}")
            self.assertEqual(page.evaluate('lastTuning.interval'), .5)
            self.assertTrue(page.evaluate('testStatus.event_rule.enabled'))
            page.evaluate("Object.assign(testStatus.event_rule,{submitted:4,completed:3,failed:0,last_measurement:{counts:{person:0},age_seconds:2.5},last_confirmed:{person:2},cycle:{number:1,submitted:4,completed:3,last:{counts:{person:0}}}});refresh()")
            page.wait_for_function("document.getElementById('rule-summary').textContent.includes('person: 0')")
            page.click('#debug-open')
            page.click('#debug-tab-dispatcher')
            self.assertIn('2.5',page.locator('#debug-dispatcher-cards').inner_text())
            self.assertIn('person: 2',page.locator('#debug-dispatcher-cards').inner_text())
            page.click('#debug-freeze')
            page.click('#debug-json')
            frozen = json.loads(page.locator('#debug-raw').inner_text())
            self.assertEqual(frozen['data']['completed'], 3)
            self.assertEqual(frozen['data']['submitted'], 4)
            self.assertTrue(frozen['frozen'])
            page.evaluate("testStatus.event_rule.cycle={number:2,submitted:0,completed:0,last:null};testStatus.event_rule.completed=4;refresh()")
            page.wait_for_function('debugLatest.dispatcher.completed===4')
            self.assertEqual(json.loads(page.locator('#debug-raw').inner_text())['data']['completed'], 3)
            self.assertEqual(page.evaluate('testStatus.event_rule.enabled'), True)
            page.click('#debug-copy')
            self.assertEqual(json.loads(page.evaluate('window.copiedText'))['data']['completed'], 3)
            with page.expect_download() as download:
                page.click('#debug-export')
            self.assertEqual(json.loads(Path(download.value.path()).read_text())['data']['completed'], 3)
            page.click('#debug-tab-memory')
            self.assertEqual(json.loads(page.locator('#debug-raw').inner_text())['sampled_at'], frozen['sampled_at'])
            page.click('#debug-tab-dispatcher')
            page.click('#debug-freeze')
            self.assertEqual(json.loads(page.locator('#debug-raw').inner_text())['data']['completed'], 4)
            page.click('#debug-json')
            self.assertIn('Нет успешных измерений',page.locator('#debug-dispatcher-cards').inner_text())
            page.click('#debug-close')
            page.uncheck('#quick-auto')
            page.wait_for_function('!testStatus.event_rule.enabled && !quickBusy')
            self.assertFalse(page.locator('#detect-interval').is_disabled())
            page.uncheck('#quick-motion')
            page.wait_for_function('!testStatus.motion.enabled && !quickBusy')
            page.click('#video-next')
            page.wait_for_function("document.getElementById('video-seek').value==='1'")
            self.assertIn('frame=1', page.locator('#video').get_attribute('src'))
            page.evaluate("const slider=document.getElementById('video-seek'); slider.value=40; slider.dispatchEvent(new Event('input')); slider.dispatchEvent(new Event('change'));")
            page.wait_for_function("testStatus.video_file.frame===40 && !playerChanging")
            self.assertIn('frame=40', page.locator('#video').get_attribute('src'))
            page.click('#video-stop')
            page.wait_for_function("document.getElementById('video-seek').value==='0' && !playerChanging")
            page.click('#mode-video')
            page.wait_for_function("testStatus.video_file===null && document.getElementById('mode-video').getAttribute('aria-pressed')==='true'")
            self.assertFalse(page.locator('#file-player').is_visible())
            self.assertTrue(page.locator('#cam').is_visible())
            # Header status is visible even while its section is collapsed.
            page.evaluate("setSettingsPanels([], false)")
            page.evaluate("""async () => {
                testStatus.settings.model_id = 'smol22';
                testStatus.model = false; testStatus.model_active = true;
                testStatus.detector_ready = false; testStatus.detector_active = true;
                await refresh();
            }""")
            for name in ('model', 'detector'):
                self.assertTrue(page.locator(f'#{name}-indicator').is_visible())
                self.assertEqual(page.locator(f'#{name}-indicator').get_attribute('data-state'), 'loading')
            page.evaluate("""async () => {
                testStatus.model = true; testStatus.detector_ready = true;
                await refresh();
            }""")
            self.assertEqual(page.locator('#model-indicator').inner_text(), 'IDLE')
            self.assertIn('SmolVLM2', page.locator('#model-panel-title').inner_text())
            page.evaluate("async () => {testStatus.llm.state='busy';await refresh();}")
            self.assertEqual(page.locator('#model-indicator').inner_text(), 'BUSY')
            self.assertEqual(page.locator('#model-indicator').get_attribute('data-state'), 'busy')
            page.evaluate("async () => {testStatus.llm.state='idle';await refresh();}")
            self.assertEqual(page.locator('#model-indicator').inner_text(), 'IDLE')
            page.evaluate("async () => {testStatus.model=false;testStatus.model_active=false;testStatus.llm.state='off';await refresh();}")
            self.assertEqual(page.locator('#model-indicator').inner_text(), 'OFF')
            page.evaluate("async () => {testStatus.model=true;testStatus.model_active=true;testStatus.llm.state='idle';await refresh();}")
            self.assertEqual(page.locator('#detector-indicator').inner_text(), 'YOLOE')
            self.assertEqual(page.locator('#model-indicator').get_attribute('data-state'), 'ready')
            self.assertEqual(page.locator('#detector-indicator').get_attribute('data-state'), 'ready')
            page.evaluate("async () => {testStatus.detector_error='Test failure'; await refresh();}")
            self.assertEqual(page.locator('#detector-indicator').get_attribute('data-state'), 'error')
            self.assertEqual(page.locator('#detector-indicator').get_attribute('title'), 'Test failure')
            self.assertEqual(page.locator('#model_id option').count(), 3)
            # Header telemetry preserves measurements and frees the former footer.
            page.evaluate("""async () => {
                Object.assign(testStatus, {ram:29.1,gpu:'939, 8192',fps:29.8,
                    detector_auto:true,detector_duration:0.08,detector_fps:2,tracker_fps:29.7,
                    duration:1.23,tokens_per_second:140.5});
                await refresh();
            }""")
            self.assertEqual(page.locator('footer, #help, #manual').count(), 0)
            self.assertEqual(page.locator('header #metrics').count(), 1)
            self.assertEqual(page.locator('#metrics .metric-number').all_text_contents(),
                             ['29.8','29.1','939','8192','1.23','0.08','2','29.7','140.5'])
            self.assertEqual(page.locator('#metrics .metric-number').first.evaluate(
                'el=>getComputedStyle(el).color'), 'rgb(255, 171, 85)')
            self.assertNotEqual(page.locator('#metrics .metric').first.evaluate(
                'el=>getComputedStyle(el).color'), 'rgb(255, 171, 85)')
            for width, height in ((1745,864),(1440,900),(1024,768)):
                page.set_viewport_size({'width':width,'height':height})
                self.assertTrue(page.evaluate('document.documentElement.scrollWidth <= innerWidth'))
                self.assertAlmostEqual(page.locator('main').bounding_box()['y'] +
                                       page.locator('main').bounding_box()['height'], height, delta=1)
            # A failed heartbeat changes only the connectivity indicator, and recovers.
            indicator = page.locator('#backend-health')
            page.wait_for_function("document.getElementById('backend-health').dataset.state==='online'")
            self.assertEqual(indicator.evaluate('el=>getComputedStyle(el).backgroundColor'), 'rgb(41, 199, 116)')
            page.evaluate("async()=>{window.healthMode='offline';await checkBackend()}")
            self.assertEqual(indicator.get_attribute('data-state'), 'offline')
            self.assertEqual(page.locator('#chat-title').get_attribute('data-state'), 'off')
            self.assertEqual(page.locator('.quick-controls label[data-state=unknown]').count(), 5)
            self.assertEqual(page.locator('.quick-controls input:disabled').count(), 5)
            self.assertEqual(indicator.evaluate('el=>getComputedStyle(el).backgroundColor'), 'rgb(239, 83, 80)')
            page.evaluate("async()=>{window.healthMode='online';await checkBackend()}")
            self.assertEqual(indicator.get_attribute('data-state'), 'online')
            page.evaluate("async()=>{window.healthMode='timeout';await checkBackend()}")
            self.assertEqual(indicator.get_attribute('data-state'), 'offline')
            page.evaluate("async()=>{window.healthMode='online';await checkBackend()}")
            self.assertEqual(indicator.get_attribute('data-state'), 'online')
            # Journal tools, source labels, unread state and evidence viewer.
            page.set_viewport_size({'width': 1440, 'height': 900})
            page.evaluate("""() => {
                const original = window.fetch;
                const frame = {captured:'stamp', size:[400,200], boxes:[[.1,.2,.4,.6]], intensity:12};
                window.journalItem = {captured:'motion-last',kind:'motion',answer:'Motion: движение закончилось',
                    motion_duration:2.4, evidence_id:'demo', seconds:0};
                window.fetch = async (path, options) => {
                    if(path.startsWith('/api/events/archive?')) return {ok:true,json:async()=>({items:[journalItem],next_before:null})};
                    if(path==='/api/events/motion/demo') return {ok:true,json:async()=>({state:'complete',duration:2.4,frames:{start:frame,peak:frame,end:{...frame,boxes:[]}}})};
                    if(path==='/api/events/clear') {
                        for(let i=testEvents.length-1;i>=0;i--)if(testEvents[i].kind!=='question')testEvents.splice(i,1);
                        return {ok:true,json:async()=>({ok:true})};
                    }
                    return original(path,options);
                };
                selectPanel('chat');
                testEvents.push({captured:'keep-dialogue',kind:'question',question:'keep',answer:'keep answer',seconds:1});
                testEvents.push(...Array.from({length:25},(_,i)=>({captured:'motion-'+i,kind:'motion',answer:'Motion: движение',seconds:0})),journalItem);
                renderEvents(testEvents);
            }""")
            dot = page.locator('#observations-unread')
            self.assertEqual(dot.get_attribute('data-state'), 'unread')
            self.assertEqual(page.locator('#observations-live').count(), 0)
            page.click('#events-toggle')
            self.assertEqual(dot.get_attribute('data-state'), 'read')
            self.assertEqual(page.locator('#events .event-source').last.inner_text().strip(), 'Motion:')
            self.assertEqual(page.locator('#events .event-source').last.evaluate('el=>getComputedStyle(el).color'), 'rgb(240, 164, 77)')
            page.evaluate("""() => {
                $('events').scrollTop=0;
                testEvents.push({captured:'new-motion',kind:'motion',answer:'Motion: новое',seconds:0});
                renderEvents(testEvents);
            }""")
            self.assertEqual(page.locator('#events').evaluate('el=>el.scrollTop'), 0)
            self.assertIn('новое', page.locator('#events .entry').last.inner_text())
            self.assertEqual(dot.get_attribute('data-state'), 'unread')
            page.evaluate("$('events').scrollTop=$('events').scrollHeight")
            page.wait_for_function('eventsFollow')
            page.evaluate("""() => {
                testEvents.push({captured:'follow-motion',kind:'motion',answer:'Motion: follow',seconds:0});
                renderEvents(testEvents);
            }""")
            self.assertLess(page.locator('#events').evaluate('el=>el.scrollHeight-el.clientHeight-el.scrollTop'), 4)
            self.assertEqual(dot.get_attribute('data-state'), 'read')
            # Manual follow disable and the source filter do not change the backend.
            page.uncheck('#events-follow')
            page.evaluate("$('events').scrollTop=0")
            page.evaluate("testEvents.push({kind:'auto',model_id:'qwen',captured:'filter-test',answer:'Qwen report',seconds:1}); renderEvents(testEvents)")
            self.assertEqual(page.locator('#events').evaluate('el=>el.scrollTop'), 0)
            page.select_option('#event-filter', 'model')
            self.assertIn('Qwen report', page.locator('#events').inner_text())
            self.assertNotIn('Motion:', page.locator('#events').inner_text())
            page.select_option('#event-filter', 'all')
            page.check('#events-follow')
            page.click('#right-split-mode')
            self.assertEqual(page.locator('#right-panels').get_attribute('data-expanded'), 'both')
            self.assertTrue(page.locator('#right-divider').is_visible())
            before = page.locator('#observations-panel').bounding_box()['height']
            page.locator('#right-divider').press('ArrowDown')
            self.assertGreater(page.locator('#observations-panel').bounding_box()['height'], before)
            page.click('#events-toggle')
            page.click('#events-copy')
            self.assertIn('Motion: новое', page.evaluate('window.copiedText'))
            page.locator('#events .event-evidence-button').last.click()
            page.locator('#evidence-phases button').last.wait_for()
            self.assertEqual(page.locator('#evidence-phases button').count(), 3)
            self.assertEqual(page.locator('#evidence-overlay rect').count(), 1)
            page.locator('#evidence-phases [data-phase=end]').click()
            self.assertEqual(page.locator('#evidence-overlay rect').count(), 0)
            self.assertTrue(page.locator('#evidence-image').get_attribute('src').endswith('/end'))
            page.click('#evidence-close')
            page.click('#events-clear')
            page.wait_for_function("document.querySelectorAll('#events .entry').length===0")
            self.assertGreater(page.locator('#chat .entry').count(), 0)
            page.click('#events-archive')
            page.locator('#archive-items .event-evidence-button').wait_for()
            self.assertIn('Motion:', page.locator('#archive-items').inner_text())
            page.click('#archive-close')
            # Finding a target in a temporal source must not freeze its preview.
            self.assertTrue(page.evaluate("""() => {
                const s={...testStatus, camera:true, source_ready:true, tracking:false,
                    focus:{directed:true,target:'cup',state:'found',captured:'fresh-focus'},
                    detector_auto:true};
                renderFocus(s);
                return !showFocus && $('focus-image').hidden && realtimeWanted(s);
            }"""))
            # A selected focus must not be covered by an old detector snapshot.
            self.assertTrue(page.evaluate("""() => {
                stopLiveView();
                showDetection=true; showFocus=false;
                const s={...testStatus, tracking:true,
                    focus:{directed:true,target:'cup',state:'tracking',captured:'focus-test'},
                    detection:{revision:42}};
                renderFocus(s);renderDetection(s);
                return $('detection-image').hidden && !$('video').hidden;
            }"""))
            browser.close()
