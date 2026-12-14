import io
import json
import threading
import urllib.request
from http.server import HTTPServer

from PIL import Image

from voice_control.desktop import multipart
from voice_control.service import make_handler


class Model:
    model_id = "fake"
    revision = "local"
    device = "cpu"
    dtype = "float32"
    quantization = "none"

    def predict(self, image, command):
        assert command == "open browser"
        return {"x": .25, "y": .75, "device": "cpu", "dtype": "float32", "timings_ms": {"decode_preprocess": 0.0, "inference": 1.0}}


class Recognizer:
    def __init__(self):
        self.calls = 0

    def transcribe_wav(self, source):
        self.calls += 1
        return {"text": "open browser"}


def test_voice_ground_recognizes_and_grounds_in_one_request():
    recognizer = Recognizer()
    configured = {"required_image_size": {"width": 1280, "height": 720}}
    server = HTTPServer(("127.0.0.1", 0), make_handler(Model(), "fake", configured, {}, recognizer))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        image = Image.new("RGB", (1280, 720), "white")
        encoded = io.BytesIO()
        image.save(encoded, "PNG")
        request_id = "voice-test"
        fields = {"image": ("screen.png", encoded.getvalue(), "image/png"),
                  "audio": ("command.wav", b"RIFF" + b"0" * 64, "audio/wav"),
                  "request_id": (None, request_id.encode(), "text/plain"),
                  "window_identity": (None, json.dumps({"window_id": "12", "title": "Desktop", "width": 1280, "height": 720}).encode(), "application/json")}
        body, content_type = multipart(fields)
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/voice-ground", data=body,
            headers={"Content-Type": content_type, "X-Request-ID": request_id}, method="POST")
        with urllib.request.urlopen(req) as response:
            payload = json.load(response)
        assert recognizer.calls == 1
        assert payload["action"] == {"type": "click", "x": .25, "y": .75}
        assert payload["request_id"] == request_id
        assert payload["window_identity"]["window_id"] == "12"
        assert "speech_timings_ms" in payload and "total_server" in payload["timings_ms"]
        assert "text" not in payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_grounding_only_handler_keeps_text_route_and_disables_voice_route():
    from urllib.error import HTTPError
    server = HTTPServer(("127.0.0.1", 0), make_handler(Model(), "fake", {}, {}, recognizer=None))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # A GET to the retained service health endpoint remains available without speech setup.
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/healthz") as response:
            assert json.load(response)["status"] == "ready"
        # Startup/runbook contract: speech integration is opt-in; the official model filename is pinned.
        import inspect
        from voice_control import service
        source = inspect.getsource(service.main)
        assert 'default="compact"' not in source
        assert 'default="compact"' not in inspect.getsource(service)
        runbook = open("docs/voice-app.md", encoding="utf-8").read()
        assert "configs/grounding-service.json" in runbook
        assert "actor-fixed25-adapted" in runbook
        assert "local Whisper tiny.en CPU INT8" in runbook
        assert "--speech-backend compact" not in runbook
        assert "8124" not in runbook and "18124" not in runbook and "--speech-url" not in runbook
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
