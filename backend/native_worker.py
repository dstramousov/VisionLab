"""Isolated YOLOE detector with a local HTTP contract."""
import base64
import io
import json
import logging
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any

from backend.detection import DetectionRequest, validate_detections

LOG = logging.getLogger(__name__)


def load_image(payload: dict) -> Any:
    """Decode exactly one JPEG from the detector request."""
    from PIL import Image
    return Image.open(io.BytesIO(base64.b64decode(payload['image'], validate=True))).convert('RGB')


class NativeEngine:
    """Load YOLOE once and cache the text vocabulary across requests."""

    def __init__(self, model_id: str, weights: Path) -> None:
        if model_id != 'yoloe':
            raise ValueError('Unsupported detector')
        import torch
        from ultralytics import YOLOE
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.model = YOLOE(str(weights))
        self.model.to(self.device)
        self.classes: tuple[str, ...] = ()

    def run(self, payload: dict) -> list[dict]:
        """Detect named classes and return validated normalized boxes."""
        request = DetectionRequest.model_validate(payload['request'])
        image = load_image(payload)
        names = tuple(request.classes)
        if names != self.classes:
            labels = list(names)
            self.model.set_classes(labels, self.model.get_text_pe(labels))
            self.classes = names
        result = self.model.predict(image, conf=request.confidence, imgsz=640,
                                    device=self.device, verbose=False, max_det=100)[0]
        boxes = result.boxes
        return validate_detections([
            {'label': names[int(cls)], 'confidence': score, 'box': coords}
            for coords, score, cls in zip(boxes.xyxyn.cpu().tolist(),
                                          boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())
        ], request)


def serve(engine: NativeEngine) -> None:
    """Expose health and serialized detection on the dedicated local port."""
    inference_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != '/health':
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'OK')

        def do_POST(self) -> None:
            if self.path != '/detect':
                self.send_error(404)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 24 * 1024 * 1024:
                    self.send_error(413)
                    return
                payload = json.loads(self.rfile.read(size))
                with inference_lock:
                    result = {'detections': engine.run(payload), 'device': engine.device}
                status = 200
            except Exception as exc:
                LOG.exception('Detection failed')
                result = {'error': str(exc)}
                status = 500
            body = json.dumps(result).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ThreadingHTTPServer(('127.0.0.1', 8085), Handler).serve_forever()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    serve(NativeEngine(sys.argv[1], Path(sys.argv[2])))
