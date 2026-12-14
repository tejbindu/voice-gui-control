"""Keep one CPU INT8 Whisper model resident behind a loopback WAV endpoint."""

from __future__ import annotations

import argparse
import json
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from voice_control.speech_to_text import DEFAULT_MODEL_DIR, MAX_AUDIO_SECONDS, SAMPLE_RATE, SpeechRecognizer


MAX_WAV_BYTES = MAX_AUDIO_SECONDS * SAMPLE_RATE * 2 + 64 * 1024


def make_handler(recognizer: SpeechRecognizer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def setup(self) -> None:
            super().setup()
            # Bound slow or incomplete loopback uploads as well as inference.
            self.connection.settimeout(self.timeout)

        def send_json(self, status: int, data: dict) -> None:
            payload = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self.send_json(200, {"status": "ready"})
            else:
                self.send_json(404, {"error": "unknown endpoint"})

        def do_POST(self) -> None:
            if self.path != "/transcribe":
                self.send_json(404, {"error": "unknown endpoint"})
                return
            if self.headers.get_content_type() != "audio/wav":
                self.send_json(415, {"error": "expected audio/wav"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0:
                    self.send_json(400, {"error": "missing or empty WAV request body"})
                    return
                if size > MAX_WAV_BYTES:
                    self.send_json(413, {"error": "WAV size outside supported limits"})
                    return
                audio = self.rfile.read(size)
                if len(audio) != size:
                    raise ValueError("truncated WAV request")
                result = recognizer.transcribe_wav(audio)
            except (ValueError, EOFError, TimeoutError, wave.Error) as exc:
                self.send_json(400, {"error": str(exc) or "invalid WAV"})
                return
            except RuntimeError as exc:
                self.log_error("speech inference failed: %s", exc)
                self.send_json(500, {"error": "speech inference failed"})
                return
            self.send_json(200, result)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--port", type=int, default=8124)
    args = parser.parse_args()
    if args.num_threads < 1:
        parser.error("--num-threads must be at least 1")
    recognizer = SpeechRecognizer(args.model_dir, num_threads=args.num_threads)
    with HTTPServer(("127.0.0.1", args.port), make_handler(recognizer)) as server:
        print(json.dumps({"status": "ready", "port": server.server_port}), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
