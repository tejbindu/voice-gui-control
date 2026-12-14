"""Turn a recorded or microphone command into a grounded Ubuntu desktop click."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from PIL import ImageGrab

from voice_control.gnome_actions import DesktopActionError, GnomeActionExecutor
from voice_control.http import multipart
from voice_control.speech_service import MAX_WAV_BYTES
from voice_control.speech_to_text import record_microphone


class VoiceClientContext:
    """Reusable client resources for repeated commands in one process.

    Local Whisper is loaded lazily once and remains resident for subsequent
    ``run_command`` calls that share this context.
    """

    def __init__(self, speech_backend: str = "unified", speech_model_dir: Path | str | None = None,
                 speech_threads: int = 2) -> None:
        if speech_backend not in {"unified", "local-whisper"}:
            raise ValueError("speech_backend must be unified or local-whisper")
        if speech_threads < 1:
            raise ValueError("speech_threads must be at least 1")
        self.speech_backend = speech_backend
        self.speech_model_dir = speech_model_dir
        self.speech_threads = speech_threads
        self._recognizer: Any | None = None
        self.model_load_ms: float | None = None

    def transcribe_wav(self, source: bytes) -> tuple[str, dict[str, Any]]:
        if self.speech_backend != "local-whisper":
            raise RuntimeError("local transcription requires speech_backend=local-whisper")
        if self._recognizer is None:
            from voice_control.speech_to_text import DEFAULT_MODEL_DIR, SpeechRecognizer

            started = time.perf_counter()
            self._recognizer = SpeechRecognizer(
                self.speech_model_dir or DEFAULT_MODEL_DIR,
                num_threads=self.speech_threads,
                provider="cpu",
                quantization="int8",
            )
            self.model_load_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        result = self._recognizer.transcribe_wav(source)
        wall_ms = (time.perf_counter() - started) * 1000
        text = _speech_text(result)
        diagnostic = {
            "backend": "faster-whisper",
            "model": result.get("model", "Systran/faster-whisper-tiny.en"),
            "provider": result.get("provider", "cpu"),
            "quantization": result.get("quantization", "int8"),
            "num_threads": result.get("num_threads", self.speech_threads),
            "client_wall_ms": wall_ms,
            "decoder_ms": result.get("inference_ms"),
            "real_time_factor": result.get("real_time_factor"),
            "model_load_ms": self.model_load_ms,
        }
        return text, diagnostic


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"JSON contains a non-finite number: {token}")
    return value


def _reject_nonfinite(value: object, location: str = "response") -> None:
    """Reject non-finite floats recursively, including mocked/future payloads."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{location} contains a non-finite number")
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_nonfinite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_nonfinite(item, f"{location}[{index}]")


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"JSON contains a non-standard numeric constant: {token}")


def post_json(base_url: str, path: str, body: bytes, content_type: str, *, headers: dict[str, str] | None = None) -> dict:
    request_headers = {"Content-Type": content_type}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(
        base_url.rstrip("/") + path, data=body, headers=request_headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read(64 * 1024 + 1)
            if len(raw) > 64 * 1024:
                raise ValueError(f"{path} response exceeds 64 KiB")
            payload = json.loads(raw, parse_float=_finite_float, parse_constant=_reject_json_constant)
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read(1024).decode(errors="replace")
        raise RuntimeError(f"{path} returned HTTP {exc.code}: {detail}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} response must be a JSON object")
    _reject_nonfinite(payload, path)
    if "error" in payload:
        raise RuntimeError(f"{path} refused request: {payload['error']}")
    return payload


def _speech_text(payload: dict) -> str:
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > 512:
        raise ValueError("speech response must contain non-empty text of at most 512 characters")
    return text.strip()


def _validated_action(action: object) -> tuple[float, float]:
    if not isinstance(action, dict) or set(action) != {"type", "x", "y"} or action.get("type") != "click":
        raise ValueError("grounding response action must be a click")
    if any(isinstance(action[key], bool) or not isinstance(action[key], (int, float)) for key in ("x", "y")):
        raise ValueError("grounding response click must contain numeric x and y")
    x, y = float(action["x"]), float(action["y"])
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < 1 and 0 <= y < 1):
        raise ValueError("grounding response click coordinates must be finite and in [0, 1)")
    return x, y


def run_command(args: argparse.Namespace, context: VoiceClientContext | None = None) -> dict:
    desktop = GnomeActionExecutor()
    backend = getattr(args, "speech_backend", "unified")
    client_context = context or VoiceClientContext(
        backend,
        getattr(args, "speech_model_dir", None),
        getattr(args, "speech_threads", 2),
    )
    capture_started = time.perf_counter()
    capture_started_ns = time.perf_counter_ns()
    speech = None
    if args.text is not None:
        command = args.text
        command_ready = capture_started
    else:
        with tempfile.TemporaryDirectory(prefix="voice-gui-") as temp:
            source = args.audio
            if source is None:
                source = Path(temp) / "command.wav"
                record_microphone(args.record_seconds, args.device, source)
            command_ready = time.perf_counter()
            with source.open("rb") as wav:
                audio = wav.read(MAX_WAV_BYTES + 1)
        if not 0 < len(audio) <= MAX_WAV_BYTES:
            raise ValueError("WAV size outside supported limits")
        command = None

    transcript_ready = time.perf_counter()
    if command is not None and (not isinstance(command, str) or not command.strip() or len(command) > 512):
        raise ValueError("command must contain 1 to 512 characters")
    if command is not None:
        command = command.strip()
    local_speech = None
    voice_request = args.text is None
    if voice_request and client_context.speech_backend == "local-whisper":
        command, local_speech = client_context.transcribe_wav(audio)
        transcript_ready = time.perf_counter()
    window = desktop.capture_window_identity()
    size = desktop.screen_size()
    with ImageGrab.grab(xdisplay=desktop.display) as image, io.BytesIO() as encoded:
        if (
            image.size != size
            or desktop.screen_size() != size
            or desktop.capture_window_identity() != window
        ):
            raise DesktopActionError("display or focus changed during screenshot capture")
        image.save(encoded, format="PNG", compress_level=1)
        screenshot = encoded.getvalue()
    screenshot_ready = time.perf_counter()

    request_id = uuid.uuid4().hex
    fields = {
        "image": ("screen.png", screenshot, "image/png"),
        "request_id": (None, request_id.encode(), "text/plain"),
        "window_identity": (None, json.dumps({"window_id": window.window_id, "title": window.title,
            "width": size[0], "height": size[1]}).encode(), "application/json"),
    }
    if voice_request and local_speech is None:
        fields["audio"] = ("command.wav", audio, "audio/wav")
    else:
        fields["command"] = (None, command.encode(), "text/plain; charset=utf-8")
    local_asr = local_speech is not None
    body, content_type = multipart(fields)
    prediction = post_json(
        args.ground_url, "/ground" if (not voice_request or local_asr) else "/voice-ground", body, content_type,
        headers={"X-Request-ID": request_id},
    )
    _reject_nonfinite(prediction, "grounding response")
    grounded = time.perf_counter()
    if prediction.get("request_id") != request_id:
        raise ValueError("grounding response has a different request ID")
    if prediction.get("image_sha256") != hashlib.sha256(screenshot).hexdigest():
        raise ValueError("grounding response has a different screenshot hash")
    if prediction.get("image_size") != {"width": size[0], "height": size[1]}:
        raise ValueError("grounding response has different screenshot dimensions")
    if voice_request and prediction.get("window_identity") != {"window_id": window.window_id, "title": window.title,
            "width": size[0], "height": size[1]}:
        raise ValueError("voice response has different captured window identity")

    action = prediction.get("action")
    _validated_action(action)
    if args.timing_only:
        finished = time.perf_counter()
        return {"status": "timing_only", "request_id": request_id, "grounding_model": prediction.get("model"),
                "action": action,
                "speech": ({**local_speech, "text": command} if local_speech else None),
                "grounding_timings_ms": prediction.get("timings_ms"), "speech_timings_ms": prediction.get("speech_timings_ms"),
                "timings_ms": {"local_speech_wall": local_speech.get("client_wall_ms") if local_speech else None,
                               "local_speech_decoder": local_speech.get("decoder_ms") if local_speech else None,
                               "client_round_trip": (grounded - screenshot_ready)*1000,
                               "command_ready_to_response": (grounded-command_ready)*1000,
                               "client_total": (finished-capture_started)*1000}}
    execute = desktop.click if args.apply else desktop.plan_click
    click = execute(action, expected_window=window, expected_screen_size=size,
                    allowed_box=args.allowed_box)
    finished = time.perf_counter()
    click_finished_ns = time.perf_counter_ns()
    return {
        "status": "click_acknowledged" if args.apply else "dry_run",
        "application_effect": "not_verified",
        "request_id": request_id,
        "client_monotonic_clock": "CLOCK_MONOTONIC",
        "client_monotonic_ns": {
            "pipeline_start": capture_started_ns,
            "command_ready": int(command_ready * 1_000_000_000),
            "transcript_ready": int(transcript_ready * 1_000_000_000),
            "screenshot_ready": int(screenshot_ready * 1_000_000_000),
            "grounding_done": int(grounded * 1_000_000_000),
            "click_acknowledged": click_finished_ns if args.apply else None,
        },
        **({"command": command} if command is not None else {}),
        "speech": ({**local_speech, "text": command} if local_speech else speech),
        "grounding_model": prediction.get("model"),
        "grounding_timings_ms": prediction.get("timings_ms"),
        "action": action,
        "click": asdict(click),
        "timings_ms": {
            "microphone_capture": (command_ready - capture_started) * 1000 if args.record_seconds else None,
            "local_speech_wall": local_speech.get("client_wall_ms") if local_speech else None,
            "local_speech_decoder": local_speech.get("decoder_ms") if local_speech else None,
            "speech_request": prediction.get("speech_timings_ms", {}).get("speech") if voice_request and not local_asr else None,
            "screenshot": (screenshot_ready - transcript_ready) * 1000,
            "grounding_request": (grounded - screenshot_ready) * 1000,
            "action": (finished - grounded) * 1000,
            "command_ready_to_click_ack": (finished - command_ready) * 1000 if args.apply else None,
            "microphone_start_to_click_ack": (finished - capture_started) * 1000 if args.apply and args.record_seconds else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path, help="16 kHz mono PCM16 WAV")
    inputs.add_argument("--record-seconds", type=int, help="record 1 to 30 seconds from the Ubuntu microphone")
    inputs.add_argument("--text", help="bypass speech recognition for a text-only diagnostic")
    parser.add_argument("--device", help="ALSA capture device for --record-seconds")
    parser.add_argument("--ground-url", default="http://127.0.0.1:8123")
    parser.add_argument("--speech-backend", choices=("unified", "local-whisper"), default="unified",
                        help="keep ASR on the grounding service (default) or transcribe locally before POST /ground")
    parser.add_argument("--speech-model-dir", type=Path, help="local cached faster-whisper tiny.en snapshot")
    parser.add_argument("--speech-threads", type=int, default=2, help="local Whisper CPU threads")
    parser.add_argument("--allowed-box", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"),
                        help="accepted half-open original-pixel click region [x0,y0,x1,y1]")
    parser.add_argument("--apply", action="store_true", help="issue the predicted click")
    parser.add_argument("--timing-only", action="store_true", help="record voice request timings without planning or issuing a click")
    args = parser.parse_args()
    if args.device and args.record_seconds is None:
        parser.error("--device requires --record-seconds")
    if args.speech_threads < 1:
        parser.error("--speech-threads must be at least 1")
    try:
        context = VoiceClientContext(args.speech_backend, args.speech_model_dir, args.speech_threads)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        print(json.dumps(run_command(args, context=context), allow_nan=False))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
