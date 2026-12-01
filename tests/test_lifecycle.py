"""Verify process ownership and real socket release during console shutdown."""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil
import pytest

from backend import lifecycle


@pytest.fixture
def isolated_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Use a private project directory and an ephemeral loopback port."""
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    monkeypatch.setattr(lifecycle, 'ROOT', tmp_path)
    monkeypatch.setattr(lifecycle, 'PORT', port)
    monkeypatch.setattr(lifecycle, 'GRACE_SECONDS', 0.5)
    monkeypatch.setattr(lifecycle, 'KILL_SECONDS', 0.5)
    monkeypatch.setattr(lifecycle, 'POLL_SECONDS', 0.02)
    return tmp_path, port


def _wait_ready(path: Path, process: subprocess.Popen) -> None:
    """Wait for a test process to finish binding and creating its marker."""
    deadline = time.monotonic() + 5
    while not path.exists():
        assert process.poll() is None
        assert time.monotonic() < deadline
        time.sleep(0.02)


def _cleanup(process: subprocess.Popen) -> None:
    """Reap a test process, even if an assertion failed."""
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)


@pytest.mark.parametrize(('ignore_term', 'marked'), [(False, False), (False, True), (True, True)])
def test_stop_backend_and_worker(isolated_project, ignore_term: bool, marked: bool, capsys) -> None:
    """Stop a real backend-shaped process and its worker, including escalation."""
    root, port = isolated_project
    # This local module deliberately substitutes a minimal listener for uvicorn.
    # No camera or model is required to exercise the OS lifecycle contract.
    script = root / 'uvicorn.py'
    script.write_text(
        'import os, signal, socket, subprocess, sys, time\n'
        'from pathlib import Path\n'
        f'if {ignore_term!r}: signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
        'sock = socket.socket()\n'
        'sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n'
        f'sock.bind(("127.0.0.1", {port})); sock.listen()\n'
        'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
        'Path("ready").write_text(str(child.pid))\n'
        'while True: time.sleep(1)\n'
    )
    env = {key: value for key, value in os.environ.items() if key != lifecycle.OWNER_ENV}
    if marked:
        env[lifecycle.OWNER_ENV] = str(root)
    parent = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'backend.app:app'], cwd=root, env=env)
    worker = None
    try:
        _wait_ready(root / 'ready', parent)
        worker = psutil.Process(int((root / 'ready').read_text()))
        assert not lifecycle.port_available()
        assert lifecycle.stop() == 0
        parent.wait(timeout=5)
        assert not lifecycle._live(worker)
        assert lifecycle.port_available()
        assert 'VisionLab stopped.' in capsys.readouterr().out
    finally:
        _cleanup(parent)
        if worker is not None and lifecycle._live(worker):
            worker.kill()


def test_unknown_listener_is_not_killed(isolated_project, capsys) -> None:
    """An unrelated socket owner must survive and cause a failed stop."""
    root, port = isolated_project
    env = {key: value for key, value in os.environ.items() if key != lifecycle.OWNER_ENV}
    code = ('import socket, time; from pathlib import Path; '
            f's = socket.socket(); s.bind(("127.0.0.1", {port})); s.listen(); '
            'Path("foreign-ready").touch(); time.sleep(60)')
    process = subprocess.Popen([sys.executable, '-c', code], cwd=root, env=env)
    try:
        _wait_ready(root / 'foreign-ready', process)
        assert lifecycle.stop() == 1
        assert process.poll() is None
        output = capsys.readouterr()
        assert 'VisionLab stopped.' not in output.out
        assert 'still unavailable' in output.err
    finally:
        _cleanup(process)


def test_already_stopped(isolated_project, capsys) -> None:
    """An idle checkout with an available port stops idempotently."""
    assert lifecycle.stop() == 0
    assert 'VisionLab stopped.' in capsys.readouterr().out


def test_legacy_backend_command() -> None:
    """Recognize the original launch form and interpreter flags."""
    assert lifecycle._server_command(['python', '-m', 'uvicorn', 'backend.app:app'])
    assert lifecycle._server_command(['python', '-u', '-m', 'uvicorn', 'backend.app:app'])
    assert lifecycle._server_command(['/some/bin/uvicorn', 'backend.app:app'])
    assert not lifecycle._server_command(['python', '-m', 'uvicorn', 'another.app:app'])


def test_legacy_model_worker_recognition(isolated_project) -> None:
    """Do not mistake a manually launched llama-cli or custom server for a worker."""
    root, _ = isolated_project
    args = ['/storage/llm-lab/llama-server', '-m', 'model.gguf', '--mmproj',
            'proj.gguf', '-ngl', '99', '-c', '8192', '-np', '1',
            '--host', '127.0.0.1', '--port', '8084']
    assert lifecycle._legacy_worker(args, root)
    assert not lifecycle._legacy_worker(args, root.parent)
    assert not lifecycle._legacy_worker(args + ['--verbose'], root)
    assert not lifecycle._legacy_worker(['llama-cli', '-m', 'model.gguf'], root)


def test_recorded_server_without_cwd(isolated_project, monkeypatch: pytest.MonkeyPatch) -> None:
    """Recover the exact launcher PID even when process metadata is restricted."""
    root, port = isolated_project
    env = {key: value for key, value in os.environ.items() if key != lifecycle.OWNER_ENV}
    code = ('import socket, time; from pathlib import Path; '
            f's = socket.socket(); s.bind(("127.0.0.1", {port})); s.listen(); '
            f'Path({str(root / "ready")!r}).touch(); time.sleep(60)')
    parent = subprocess.Popen([sys.executable, '-c', code], cwd=root.parent, env=env)
    try:
        _wait_ready(root / 'ready', parent)
        process = psutil.Process(parent.pid)
        lifecycle._record_server(process)
        monkeypatch.setattr(lifecycle, '_process_cwd', lambda _: None)
        monkeypatch.setattr(lifecycle, '_marked', lambda _: False)
        servers, _ = lifecycle.owned_processes()
        assert parent.pid in [server.pid for server in servers]
        assert lifecycle.stop() == 0
        parent.wait(timeout=5)
        assert not lifecycle._pid_path().exists()
    finally:
        _cleanup(parent)


def test_stale_pid_cannot_stop_foreign_process(isolated_project, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Reject a PID record whose creation time belongs to an earlier process."""
    root, port = isolated_project
    env = {key: value for key, value in os.environ.items() if key != lifecycle.OWNER_ENV}
    code = ('import socket, time; from pathlib import Path; '
            f's = socket.socket(); s.bind(("127.0.0.1", {port})); s.listen(); '
            'Path("foreign-ready").touch(); time.sleep(60)')
    parent = subprocess.Popen([sys.executable, '-c', code], cwd=root, env=env)
    try:
        _wait_ready(root / 'foreign-ready', parent)
        lifecycle._record_server(psutil.Process(parent.pid))
        path = lifecycle._pid_path()
        record = json.loads(path.read_text())
        record['created'] -= 1
        path.write_text(json.dumps(record))
        assert lifecycle._recorded_server() is None
        monkeypatch.setattr(sys, 'argv', ['lifecycle', 'status'])
        assert lifecycle.main() == 1
        assert 'UNKNOWN' in capsys.readouterr().out
        assert lifecycle.stop() == 1
        assert parent.poll() is None
    finally:
        _cleanup(parent)


def test_marked_legacy_server_with_unreadable_cwd(isolated_project, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep legacy owner-marker discovery independent of cwd access."""
    root, _ = isolated_project
    (root / 'uvicorn.py').write_text('import time\nfrom pathlib import Path\nPath("ready").touch()\ntime.sleep(60)\n')
    env = {**os.environ, lifecycle.OWNER_ENV: str(root)}
    parent = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'backend.app:app'], cwd=root, env=env)
    try:
        _wait_ready(root / 'ready', parent)
        original = psutil.Process.cwd

        def inaccessible(process: psutil.Process) -> str:
            if process.pid == parent.pid:
                raise psutil.AccessDenied(process.pid)
            return original(process)

        monkeypatch.setattr(psutil.Process, 'cwd', inaccessible)
        servers, _ = lifecycle.owned_processes()
        assert parent.pid in [server.pid for server in servers]
        assert lifecycle.stop() == 0
        parent.wait(timeout=5)
    finally:
        _cleanup(parent)


def test_run_stop_restart_across_sessions(isolated_project) -> None:
    """Exercise actual shell helpers and Uvicorn from separate process sessions."""
    root, port = isolated_project
    source = Path(lifecycle.__file__).resolve().parents[1]
    backend = root / 'backend'
    backend.mkdir()
    (backend / '__init__.py').touch()
    text = (source / 'backend/lifecycle.py').read_text().replace('PORT = 8090', f'PORT = {port}')
    (backend / 'lifecycle.py').write_text(text)
    (backend / 'app.py').write_text(
        'from fastapi import FastAPI\napp = FastAPI()\n'
        '@app.get("/api/health")\ndef health(): return {"ok": True}\n'
    )
    for name in ('run', 'stop', 'status', 'restart'):
        shutil.copy2(source / name, root / name)
    interpreter = root / '.venv/bin/python'
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    env = {key: value for key, value in os.environ.items() if key != lifecycle.OWNER_ENV}
    # Reuse installed test dependencies without creating a real virtualenv.
    env['PYTHONPATH'] = os.pathsep.join(
        entry for entry in sys.path if entry and Path(entry).is_absolute()
        and Path(entry).resolve() != source
    )

    def command(name: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([str(root / name)], cwd=root.parent, env=env,
                              start_new_session=True, capture_output=True, text=True, timeout=15)

    def start(name: str) -> subprocess.Popen:
        return subprocess.Popen([str(root / name)], cwd=root.parent, env=env,
                                start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def ready(process: subprocess.Popen) -> None:
        deadline = time.monotonic() + 10
        while True:
            assert process.poll() is None
            assert time.monotonic() < deadline
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/health', timeout=0.5) as reply:
                    if reply.status == 200:
                        return
            except (OSError, urllib.error.URLError):
                time.sleep(0.05)

    first = start('run')
    second = None
    try:
        ready(first)
        result = command('status')
        assert result.returncode == 0, result.stderr
        assert f'VisionLab: {first.pid}' in result.stdout
        assert command('run').returncode != 0
        assert first.poll() is None
        second = start('restart')
        first.wait(timeout=10)
        ready(second)
        assert f'VisionLab: {second.pid}' in command('status').stdout
        assert command('stop').returncode == 0
        second.wait(timeout=5)
        assert lifecycle.port_available()
        assert 'VisionLab: OFF' in command('status').stdout
        assert command('stop').returncode == 0
    finally:
        _cleanup(first)
        if second is not None:
            _cleanup(second)
