"""Inspect and stop only processes belonging to this VisionLab checkout."""

import fcntl
import json
import os
import socket
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psutil

ROOT = Path(__file__).resolve().parents[1]
HOST = '127.0.0.1'
PORT = 8090
OWNER_ENV = 'VISIONLAB_OWNER_ROOT'
GRACE_SECONDS = 30.0
KILL_SECONDS = 5.0
POLL_SECONDS = 0.1


def port_available() -> bool:
    """Check whether the exact backend bind address can be reused."""
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, PORT))
        except OSError:
            return False
    return True


def _live(process: psutil.Process) -> bool:
    """Exclude exited, reused and zombie processes from shutdown waits."""
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def _server_command(args: list[str]) -> bool:
    """Recognize the module and console-script forms of the backend command."""
    return (any(args[index:index + 3] == ['-m', 'uvicorn', 'backend.app:app']
                for index in range(1, len(args)))
            or any(Path(arg).name == 'uvicorn' and args[index + 1] == 'backend.app:app'
                   for index, arg in enumerate(args[:-1])))


def _legacy_worker(args: list[str], cwd: Path) -> bool:
    """Recognize narrowly scoped model workers launched by older releases."""
    if cwd == ROOT and len(args) == 15 and Path(args[0]).name == 'llama-server':
        return (args[1::2] == ['-m', '--mmproj', '-ngl', '-c', '-np', '--host', '--port']
                and args[6] == '99' and args[8].isdigit()
                and args[10:] == ['1', '--host', '127.0.0.1', '--port', '8084'])
    return (cwd == ROOT / 'data' / 'detector-cache'
            and len(args) >= 4
            and args[1:4] == ['-m', 'backend.native_worker', 'yoloe']
            and Path(args[0]).parent == ROOT / '.venv-models' / 'bin')


def _pid_path() -> Path:
    """Return the private runtime record path for this checkout."""
    return ROOT / 'data' / 'lifecycle.pid.json'


@contextmanager
def _lifecycle_lock() -> Iterator[None]:
    """Serialize launch and stop operations across independent terminals."""
    path = _pid_path().with_name('lifecycle.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _record_server(process: psutil.Process) -> None:
    """Record the launcher identity before exec replaces it with Uvicorn."""
    path = _pid_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({
        'pid': process.pid,
        'created': process.create_time(),
        'uid': os.getuid(),
        'root': str(ROOT),
    }), encoding='utf-8')
    temporary.replace(path)


def _recorded_server() -> psutil.Process | None:
    """Recover a recorded PID only if its process identity still matches."""
    try:
        record = json.loads(_pid_path().read_text(encoding='utf-8'))
        if (record['root'] != str(ROOT) or record['uid'] != os.getuid()
                or type(record['pid']) is not int or record['pid'] <= 1
                or record['pid'] == os.getpid()):
            return None
        process = psutil.Process(record['pid'])
        if (process.uids().real == os.getuid()
                and process.create_time() == record['created'] and _live(process)):
            return process
    except (OSError, ValueError, TypeError, KeyError, psutil.Error):
        pass
    return None


def _process_cwd(process: psutil.Process) -> Path | None:
    """Read the working directory without discarding other ownership evidence."""
    try:
        return Path(process.cwd()).resolve()
    except (psutil.Error, OSError):
        return None


def _marked(process: psutil.Process) -> bool:
    """Check inherited checkout ownership independently of the working directory."""
    try:
        return process.environ().get(OWNER_ENV) == str(ROOT)
    except (psutil.Error, OSError):
        return False


def owned_processes() -> tuple[list[psutil.Process], list[psutil.Process]]:
    """Return backend processes and workers owned by this checkout and UID."""
    recorded = _recorded_server()
    servers: list[psutil.Process] = [recorded] if recorded is not None else []
    workers: list[psutil.Process] = []
    uid = os.getuid()
    for process in psutil.process_iter():
        try:
            if process.pid == os.getpid() or process.uids().real != uid:
                continue
            if recorded is not None and process.pid == recorded.pid:
                continue
            args = process.cmdline()
            cwd = _process_cwd(process)
            server_command = _server_command(args)
            if server_command and (cwd == ROOT or _marked(process)):
                servers.append(process)
                continue
            if cwd is not None and _legacy_worker(args, cwd):
                workers.append(process)
                continue
            # Workers inherit the launcher marker even if their cwd changes.
            if _marked(process):
                workers.append(process)
        except (psutil.Error, OSError):
            continue
    # Capture descendants before the backend can exit and reparent them.
    for server in servers:
        try:
            workers.extend(child for child in server.children(recursive=True)
                           if child.uids().real == uid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return _unique_live(servers), _unique_live(workers)


def launch() -> int:
    """Reserve the backend identity before replacing the launcher with Uvicorn."""
    with _lifecycle_lock():
        servers, workers = owned_processes()
        if servers or workers or not port_available():
            print('VisionLab or its port is already in use. Use ./status or ./stop.',
                  file=sys.stderr)
            return 1
        os.chdir(ROOT)
        os.environ[OWNER_ENV] = str(ROOT)
        _record_server(psutil.Process())
    # exec preserves PID and start time; the record closes the startup race.
    args = [sys.executable, '-m', 'uvicorn', 'backend.app:app', '--host', HOST,
            '--port', str(PORT), '--no-access-log', '--timeout-graceful-shutdown', '5']
    os.execv(sys.executable, args)
    return 1


def _unique_live(processes: list[psutil.Process]) -> list[psutil.Process]:
    """Deduplicate process identities and discard those already terminated."""
    return [process for process in dict.fromkeys(processes) if _live(process)]


def _signal(processes: list[psutil.Process], *, force: bool = False) -> None:
    """Signal known process identities without targeting arbitrary port owners."""
    for process in _unique_live(processes):
        try:
            if force:
                process.kill()
            else:
                process.terminate()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            print(f'Cannot stop PID {process.pid}: permission denied.', file=sys.stderr)


def _wait(processes: list[psutil.Process], timeout: float) -> list[psutil.Process]:
    """Wait a bounded time for known processes to exit."""
    deadline = time.monotonic() + timeout
    while True:
        alive = _unique_live(processes)
        if not alive or time.monotonic() >= deadline:
            return alive
        time.sleep(POLL_SECONDS)


def _wait_port(timeout: float) -> bool:
    """Wait for the backend address to become bindable."""
    deadline = time.monotonic() + timeout
    while not port_available():
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_SECONDS)
    return True


def stop() -> int:
    """Serialize shutdown against startup and remove a verified stale record."""
    with _lifecycle_lock():
        result = _stop_owned()
        if result == 0:
            _pid_path().unlink(missing_ok=True)
        return result


def _stop_owned() -> int:
    """Stop the backend gracefully, clean up owned workers, and verify release."""
    servers, workers = owned_processes()
    _signal(servers)
    alive = _wait(servers, GRACE_SECONDS)
    if alive:
        print('Graceful shutdown timed out; stopping owned backend processes.', file=sys.stderr)
        # Capture children created during shutdown before forcing the parent down.
        _, new_workers = owned_processes()
        workers.extend(new_workers)
        _signal(alive, force=True)
        alive = _wait(alive, KILL_SECONDS)
    remaining_servers, remaining_workers = owned_processes()
    workers = _unique_live(workers + remaining_workers)
    _signal(workers)
    workers = _wait(workers, KILL_SECONDS)
    if workers:
        print('Stopping remaining owned model workers.', file=sys.stderr)
        _signal(workers, force=True)
        workers = _wait(workers, KILL_SECONDS)
    final_servers, final_workers = owned_processes()
    remaining = _unique_live(alive + remaining_servers + workers + final_servers + final_workers)
    if remaining:
        print('VisionLab still running: ' + ', '.join(str(p.pid) for p in remaining), file=sys.stderr)
        return 1
    if not _wait_port(KILL_SECONDS):
        print(f'VisionLab stop not verified: port {PORT} is still unavailable. '
              f'Inspect with ss -ltnp \'sport = :{PORT}\'. No unknown process was stopped.', file=sys.stderr)
        return 1
    print('VisionLab stopped.')
    return 0


def main() -> int:
    """Run status, verified stop, or the shared startup port check."""
    if sys.argv[1:] == ['status']:
        servers, workers = owned_processes()
        available = port_available()
        state = ', '.join(str(p.pid) for p in servers)
        if not state:
            state = 'OFF' if available else 'UNKNOWN (no verified backend PID)'
        print('VisionLab: ' + state)
        print('Model workers: ' + (', '.join(str(p.pid) for p in workers) or 'OFF'))
        print(f'Port {PORT}: ' + ('available' if available else 'unavailable'))
        return int(not servers and not available)
    if sys.argv[1:] == ['run']:
        return launch()
    if sys.argv[1:] == ['check-port']:
        if port_available():
            return 0
        print(f'Port {PORT} unavailable. Use ./status or ./stop to check VisionLab.', file=sys.stderr)
        return 1
    if sys.argv[1:] == ['stop']:
        return stop()
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
