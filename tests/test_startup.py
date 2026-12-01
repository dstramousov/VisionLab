"""Exercise backend launch ordering, rollback, persistence, and startup without UI."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import app as service
from backend.startup import LaunchController, LaunchOptions, ProfileStore, StartupPreference


class StartupTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.lab = service.Lab()
        self.path = Path(self.directory.name)
        self.calls = []
        self.addCleanup(self.lab.launch.finish)
        self.stack = patch.multiple(service, lab=self.lab, DATA=self.path)
        self.stack.start()
        self.addCleanup(self.stack.stop)
        self.client = TestClient(service.app)
        self.addCleanup(self.client.close)

    def wait_for(self, phase: str) -> None:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if self.lab.launch.packet()['phase'] == phase:
                thread = self.lab.launch.thread
                if thread:
                    thread.join(1)
                return
            time.sleep(0.01)
        self.fail(str(self.lab.launch.packet()))

    def fake_engines(self) -> None:
        def camera_on() -> None:
            self.calls.append('camera-on')
            self.lab.frame = b'frame'
        def camera_off() -> None:
            self.calls.append('camera-off')
            self.lab.frame = None
            self.lab.motion.enabled = False
            self.lab.disarm_rule()
            self.lab.detector_auto = None
        for name, callback in {
            'camera_on': camera_on, 'camera_off': camera_off,
            'model_on': lambda: self.calls.append('model-on'),
            'model_off': lambda: self.calls.append('model-off'),
            'detector_on': lambda: self.calls.append('detector-on'),
            'detector_off': lambda: self.calls.append('detector-off'),
            'ready': lambda: True, 'detector_ready': lambda: True,
        }.items():
            mock = patch.object(self.lab, name, side_effect=callback)
            mock.start()
            self.addCleanup(mock.stop)

    def test_autonomous_profile_and_stop(self) -> None:
        self.fake_engines()
        self.assertEqual(self.client.post('/api/profiles/start', json={'profile_id': 'autonomous'}).status_code, 200)
        self.wait_for('running')
        self.assertEqual(self.calls[-3:], ['camera-on', 'model-on', 'detector-on'])
        self.assertTrue(self.lab.motion.enabled)
        self.assertTrue(self.lab.scene_rule_enabled)
        self.assertEqual(self.lab.rule.schedule.interval, 0.2)
        self.assertTrue(self.lab.settings.sensor_fusion)
        self.assertFalse(self.lab.settings.thinking)
        self.assertEqual(self.lab.profiles.last, 'autonomous')
        self.client.post('/api/profiles/stop', json={})
        self.wait_for('idle')
        self.assertEqual(self.calls[-3:], ['camera-off', 'model-off', 'detector-off'])
        self.assertIsNone(self.lab.frame)
        self.assertIsNone(self.lab.rule.schedule)
        self.assertEqual(self.client.get('/api/health').status_code, 200)

    def test_command_profile_starts_engines_without_automatic_inference(self) -> None:
        """Keep both engines ready but do not arm any automatic work."""
        self.fake_engines()
        self.assertEqual(self.client.post('/api/profiles/start', json={'profile_id': 'command'}).status_code, 200)
        self.wait_for('running')
        self.assertEqual(self.calls[-3:], ['camera-on', 'model-on', 'detector-on'])
        self.assertFalse(self.lab.motion.enabled)
        self.assertFalse(self.lab.auto)
        self.assertFalse(self.lab.scene_rule_enabled)
        self.assertIsNone(self.lab.detector_auto)
        self.assertIsNone(self.lab.rule.schedule)
        self.assertFalse(self.lab.busy)
        self.assertEqual(self.lab.profiles.last, 'command')

    def test_failed_model_rolls_back(self) -> None:
        self.fake_engines()
        self.lab.model_on.side_effect = RuntimeError('missing weights')
        self.client.post('/api/profiles/start', json={'profile_id': 'autonomous'})
        self.wait_for('error')
        self.assertIn('missing weights', self.lab.launch.error)
        self.assertIsNone(self.lab.frame)
        self.assertIsNone(self.lab.profiles.last)
        self.assertEqual(self.calls[-3:], ['camera-off', 'model-off', 'detector-off'])

    def test_cancel_wait_and_reject_duplicate_start(self) -> None:
        self.fake_engines()
        self.lab.ready.side_effect = lambda: False
        self.client.post('/api/profiles/start', json={'profile_id': 'autonomous'})
        self.assertEqual(self.client.post('/api/profiles/start', json={'profile_id': 'camera'}).status_code, 409)
        self.assertEqual(self.client.post('/api/control/camera-on', json={}).status_code, 409)
        self.client.post('/api/profiles/stop', json={})
        self.wait_for('idle')
        self.assertIsNone(self.lab.frame)
        self.assertNotIn('detector-on', self.calls)

    def test_custom_persistence_and_preferences(self) -> None:
        body = {'name': 'Office', 'settings': self.lab.settings.model_dump(),
                'options': LaunchOptions(language=True, detector='continuous').model_dump()}
        result = self.client.post('/api/profiles/save', json=body)
        self.assertEqual(result.status_code, 200)
        key = result.json()['profile_id']
        self.assertIsNone(self.lab.profiles.startup_id())
        self.assertEqual(self.client.post('/api/profiles/preference', json={'mode': 'fixed', 'profile_id': key}).status_code, 200)
        store = ProfileStore()
        store.load(self.path / 'startup-profiles.json')
        self.assertEqual(store.startup_id(), key)
        self.assertEqual(store.profiles[key]['name'], 'Office')
        self.client.post('/api/profiles/delete', json={'profile_id': key})
        self.assertIsNone(self.lab.profiles.startup_id())
        self.assertEqual(self.client.post('/api/profiles/delete', json={'profile_id': 'camera'}).status_code, 404)

    def test_backend_autostart_without_request(self) -> None:
        self.fake_engines()
        store = ProfileStore(preference=StartupPreference(mode='fixed', profile_id='camera'))
        store.save(self.path / 'startup-profiles.json')
        with patch.object(self.lab, 'setup'):
            with TestClient(service.app):
                self.wait_for('running')
                self.assertEqual(self.calls[-1], 'camera-on')
                self.assertNotIn('model-on', self.calls)
        self.assertIsNone(self.lab.frame)

    def test_invalid_dependencies_do_not_start(self) -> None:
        body = {'name': 'bad', 'settings': self.lab.settings.model_dump(),
                'options': {'detector': 'event', 'motion': False}}
        self.assertEqual(self.client.post('/api/profiles/save', json=body).status_code, 422)
        self.assertEqual(self.lab.launch.phase, 'idle')


class StartupBrowserTest(unittest.TestCase):
    def test_profile_controls(self) -> None:
        """Exercise launch controls against a simulated backend transition."""
        import json
        import shutil
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest('Playwright unavailable')
        chromium = shutil.which('chromium') or shutil.which('chromium-browser')
        if not chromium:
            self.skipTest('Chromium unavailable')
        with TestClient(service.app) as client:
            status = client.get('/api/status').json()
        root = Path(__file__).resolve().parents[1] / 'frontend'
        html = (root / 'index.html').read_text()
        css = (root / 'style.css').read_text()
        js = (root / 'app.js').read_text()
        options = LaunchOptions(language=True, detector='event', motion=True,
                                analyze_changes=True).model_dump()
        fixture = f'''
          const store=new Map();
          Object.defineProperty(window,'localStorage',{{value:{{getItem:k=>store.get(k)??null,setItem:(k,v)=>store.set(k,v)}}}});
          const testStatus={json.dumps(status)};
          window.calls=[];
          window.fetch=async(path,init)=>{{
            const reply=value=>({{ok:true,json:async()=>value}});
            if(path==='/api/status')return reply(testStatus);
            if(path==='/api/events')return reply([]);
            if(path==='/api/health')return reply({{ok:true}});
            if(path.startsWith('/api/profiles/')){{
              const body=JSON.parse(init.body);calls.push([path,body]);
              if(path.endsWith('/start')){{
                testStatus.startup.phase='starting';testStatus.startup.step='Камера';
                setTimeout(()=>{{
                  testStatus.camera_active=true;testStatus.model_active=true;testStatus.detector_active=true;
                  testStatus.startup.phase='running';testStatus.startup.active=body.profile_id;
                  testStatus.startup.revision++;testStatus.startup.applied={json.dumps(options)};
                  testStatus.detector_config=testStatus.startup.applied.schedule;
                }},400);
              }}
              if(path.endsWith('/stop')){{testStatus.startup.phase='idle';testStatus.startup.active=null;testStatus.camera_active=testStatus.model_active=testStatus.detector_active=false;}}
              if(path.endsWith('/preference'))testStatus.startup.preference=body;
              return reply({{ok:true}});
            }}
            return reply({{ok:true}});
          }};
        '''
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=chromium, args=['--no-sandbox'])
            page = browser.new_page(viewport={'width': 1600, 'height': 900})
            errors = []
            page.on('pageerror', lambda exc: errors.append(str(exc)))
            import re
            html = re.sub(r'<link rel="stylesheet"[^>]*>', lambda _: '<style>'+css+'</style>', html)
            html = re.sub(r'<script src="app.js[^>]*></script>', lambda _: '<script>'+fixture+js+'</script>', html)
            page.set_content(html)
            page.wait_for_function("!document.getElementById('launch-start').disabled")
            page.select_option('#launch-profile', 'autonomous')
            # Compare geometry across actual profile transitions and synthetic telemetry extremes.
            geometry = """() => Object.fromEntries(
                ['header', '.brand', '#launch-profile', '#launch-start', '#launch-manage',
                 '#launch-status', '#debug-open', 'main'].map(selector => {
                    const r=document.querySelector(selector).getBoundingClientRect();
                    return [selector, [r.x,r.y,r.width,selector==='main'?0:r.height]];
                }))"""
            idle_geometry = page.evaluate(geometry)
            page.click('#launch-start')
            page.wait_for_function("document.getElementById('launch-start').textContent.includes('Стоп')")
            self.assertEqual(page.locator('#detect-confidence').input_value(), '0.4')
            self.assertEqual(page.locator('#detect-interval').input_value(), '0.2')
            self.assertEqual(page.evaluate(geometry), idle_geometry)
            page.click('#launch-start')
            page.wait_for_function("document.getElementById('launch-start').textContent.includes('Старт')")
            self.assertEqual(page.evaluate(geometry), idle_geometry)
            for width in (1745, 1440, 1024, 800, 360):
                with self.subTest(header_width=width):
                    page.set_viewport_size({'width': width, 'height': 900})
                    result = page.evaluate("""() => {
                        const geometry = () => Object.fromEntries(
                            ['header', '.brand', '#launch-profile', '#launch-start',
                             '#launch-manage', '#debug-open', 'main', ...Array.from(
                                 document.querySelectorAll('#metrics [data-key]'),
                                 el=>`#metrics [data-key="${el.dataset.key}"]`)]
                            .map(selector=>{
                                const r=document.querySelector(selector).getBoundingClientRect();
                                return [selector,[r.x,r.y,r.width,selector==='main'?0:r.height]];
                            }));
                        const base={...testStatus, fps:0,ram:9,gpu:'0, 8192',duration:0,
                            detector_auto:false,detector_busy:false,motion:{enabled:false},
                            tokens_per_second:null};
                        renderMetrics(base, false);
                        const before=geometry();
                        const status=$('launch-status'), stop=$('launch-stop');
                        const previous=status.textContent, hidden=stop.hidden;
                        status.textContent='Очень длинное сообщение об ошибке загрузки модели';
                        stop.hidden=false;
                        $('launch-start').textContent='■ Стоп';
                        renderMetrics({...base,fps:30.1,ram:123.45,gpu:'12345, 123456',
                            busy:true,elapsed:1234.56,detector_auto:true,detector_busy:true,
                            detector_fps:15.5,tracker_fps:120.1,motion:{enabled:true,intensity:99.99},
                            tokens_per_second:1234.56}, true);
                        const after=geometry();
                        const overflow=document.querySelector('header').scrollWidth>innerWidth;
                        const shown=[...document.querySelectorAll('#metrics [data-key]')]
                            .filter(el=>getComputedStyle(el).display!=='none').map(el=>el.dataset.key);
                        status.textContent=previous; stop.hidden=hidden;
                        $('launch-start').textContent='▶ Старт';
                        return {before,after,overflow,shown};
                    }""")
                    self.assertEqual(result['before'], result['after'])
                    self.assertEqual(result['after']['header'][3], 44)
                    self.assertFalse(result['overflow'])
                    if width == 1745:
                        self.assertEqual(len(result['shown']), 9)
                    if width == 360:
                        self.assertEqual(result['shown'], [])
            page.set_viewport_size({'width':1600,'height':900})
            page.click('#launch-manage')
            page.select_option('#launch-mode', 'fixed')
            page.select_option('#launch-fixed', 'detection')
            page.click('#launch-preference')
            page.wait_for_function("!document.getElementById('launch-dialog').open")
            calls = page.evaluate('calls')
            self.assertEqual(calls[-1], ['/api/profiles/preference', {'mode': 'fixed', 'profile_id': 'detection'}])
            self.assertFalse(errors, errors)
            browser.close()
