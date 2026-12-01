"""Discover Linux V4L2 capture devices and negotiate discrete video modes."""
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

DEVICE_PATTERN = r'^/dev/(?:video[0-9]+|v4l/by-(?:id|path)/[A-Za-z0-9_.:+-]+)$'
CACHE_SECONDS = 5.0
FORMAT_ORDER = {'MJPG': 0, 'YUYV': 1, 'GRBG': 2}


def parse_modes(text: str) -> list[dict[str, Any]]:
    """Parse discrete capture modes; prefer compressed MJPEG when available."""
    if not re.search(r'^\s*Type:\s*Video Capture\s*$', text, re.M):
        return []
    modes: dict[tuple[int, int, float], str] = {}
    fmt = ''
    size = None
    for line in text.splitlines():
        match = re.search(r"\[\d+\]: '([^']+)'", line)
        if match:
            fmt, size = match[1], None
        elif match := re.search(r'Size: Discrete (\d+)x(\d+)', line):
            size = int(match[1]), int(match[2])
        elif 'Size:' in line:
            size = None
        elif size and fmt in FORMAT_ORDER and (match := re.search(r'\(([\d.]+) fps\)', line)):
            fps = float(match[1])
            if not (160 <= size[0] <= 4096 and 120 <= size[1] <= 2160 and 1 <= fps <= 240):
                continue
            key = (*size, fps)
            if key not in modes or FORMAT_ORDER[fmt] < FORMAT_ORDER[modes[key]]:
                modes[key] = fmt
    return [{'width': w, 'height': h, 'fps': fps, 'format': fmt}
            for (w, h, fps), fmt in sorted(modes.items())]


def read_text(path: Path) -> str:
    """Read optional sysfs metadata without failing on USB removal."""
    try:
        return path.read_text().strip()
    except OSError:
        return ''


def command_output(args: list[str]) -> tuple[str, str]:
    """Run a bounded, read-only device query without a shell."""
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=2,
                                env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
        return result.stdout, result.stderr.strip() if result.returncode else ''
    except (OSError, subprocess.SubprocessError) as exc:
        return '', str(exc)


def discover(dev: Path = Path('/dev'), sysfs: Path = Path('/sys/class/video4linux')) -> list[dict[str, Any]]:
    """Return capture nodes with friendly names, stable aliases and modes."""
    aliases: dict[Path, str] = {}
    for kind in ('by-path', 'by-id'):
        for path in sorted((dev / 'v4l' / kind).glob('*')):
            try:
                if path.is_symlink() and path.exists():
                    aliases[path.resolve()] = str(path)
            except OSError:
                continue
    cameras = []
    for node in sorted(dev.glob('video[0-9]*')):
        if not re.fullmatch(r'video[0-9]+', node.name):
            continue
        raw, _ = command_output(['udevadm', 'info', '--query=property', '--name', str(node)])
        props = dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)
        caps = props.get('ID_V4L_CAPABILITIES', '')
        if caps and ':capture:' not in caps:
            continue
        output, error = command_output(['v4l2-ctl', '-d', str(node), '--list-formats-ext'])
        modes = parse_modes(output)
        # Metadata-only nodes must not be offered even when their parent has capture capability.
        if not modes and (('Type:' in output and 'Type: Video Capture' not in output)
                          or (read_text(sysfs / node.name / 'index') not in ('', '0'))):
            continue
        if not modes and not error:
            continue
        name = (props.get('ID_MODEL_FROM_DATABASE') or props.get('ID_V4L_PRODUCT')
                or read_text(sysfs / node.name / 'name') or props.get('ID_MODEL', '').replace('_', ' ')
                or 'USB-камера')
        if ': ' in name:
            left, right = name.split(': ', 1)
            if left == right:
                name = left
        cameras.append({'id': aliases.get(node.resolve(), str(node)), 'device': str(node),
                        'name': name, 'driver': props.get('ID_USB_DRIVER', ''),
                        'usb_id': ':'.join(filter(None, (props.get('ID_VENDOR_ID'), props.get('ID_MODEL_ID')))),
                        'modes': modes, 'error': error or ('Нет поддерживаемых дискретных режимов' if not modes else '')})
    totals = {c['name']: sum(d['name'] == c['name'] for d in cameras) for c in cameras}
    seen: dict[str, int] = {}
    for camera in sorted(cameras, key=lambda c: c['id']):
        name = camera['name']
        seen[name] = seen.get(name, 0) + 1
        if totals[name] > 1:
            camera['name'] = f'{name} ({seen[name]})'
    return cameras


class CameraCatalog:
    """Cache device probes outside the frame capture and state locks."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.updated = -CACHE_SECONDS
        self.devices: list[dict[str, Any]] = []
        self.signature: tuple = ()

    def list(self, force: bool = False) -> list[dict[str, Any]]:
        """Refresh on topology changes or periodically, including permission changes."""
        with self.lock:
            signature_items = []
            for path in Path('/dev').glob('video[0-9]*'):
                try:
                    signature_items.append((str(path), path.stat().st_ino))
                except OSError:
                    continue
            signature = tuple(sorted(signature_items))
            now = time.monotonic()
            if force or signature != self.signature or now - self.updated >= CACHE_SECONDS:
                self.devices = discover()
                self.signature, self.updated = signature, time.monotonic()
            return self.devices


def find_camera(devices: list[dict[str, Any]], selected: str) -> dict[str, Any] | None:
    """Resolve legacy video node settings or an exact persistent identifier."""
    return next((camera for camera in devices if selected in (camera['id'], camera['device'])), None)


def select_format(camera: dict[str, Any], width: int, height: int, fps: float) -> str:
    """Reject unsupported combinations instead of silently opening another mode."""
    if not camera['modes']:
        raise RuntimeError(f"{camera['name']}: {camera['error'] or 'Нет доступных режимов'}")
    for mode in camera['modes']:
        if (mode['width'], mode['height'], mode['fps']) == (width, height, fps):
            return mode['format']
    raise RuntimeError('Выбранный режим камеры не поддерживается')
