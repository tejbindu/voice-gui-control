"""Loopback-first, sequential screenshot-to-click inference service."""

from __future__ import annotations

import argparse
import datetime as dt
import email.policy
import hashlib
import json
import math
import time
import traceback
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any

from PIL import Image, ImageOps

from voice_control.models import load_model

PINNED_GUI_ACTOR_REVISION = "8f87b366d004425a9823502553e2097c71116ece"
PINNED_GUI_ACTOR_SOURCE_REVISION = "23f27214d5043bc79dce3523af030364aadc4a0e"
PINNED_GUI_ACTOR_WEIGHTS_SHA256 = "63c798ba4fe73c9a92c4d15fa58ca9739774d83bfcd7911d5d2c58310fbd9146"
PINNED_GUI_ACTOR_CONFIG_SHA256 = "9257be0c7c2905e7c073f1e488815f4d707535db8ab3c5f5b38c6e790a0b2da4"


def validate_deployment_variant(config: dict[str, Any], variant: str, root: dict[str, Any]) -> None:
    """Fail before model load if an explicitly named deployment arm drifts."""
    if variant not in {"actor-fp16", "actor-fixed25-original", "actor-fixed25-adapted"}:
        return
    if config.get("id") != "microsoft/GUI-Actor-2B-Qwen2-VL":
        raise ValueError("deployment variants require the pinned GUI-Actor 2B model ID")
    if config.get("revision") != PINNED_GUI_ACTOR_REVISION:
        raise ValueError("deployment variant uses an unexpected GUI-Actor model revision")
    if config.get("source_revision") != PINNED_GUI_ACTOR_SOURCE_REVISION:
        raise ValueError("deployment variant uses an unexpected GUI-Actor source revision")
    source = root.get("gui_actor_source") or {}
    if source.get("revision") != PINNED_GUI_ACTOR_SOURCE_REVISION:
        raise ValueError("service source checkout revision differs from the pinned source")
    if config.get("expected_base_weights_sha256") != PINNED_GUI_ACTOR_WEIGHTS_SHA256 or \
       config.get("expected_base_config_sha256") != PINNED_GUI_ACTOR_CONFIG_SHA256:
        raise ValueError("deployment variant does not pin the approved base weight/config bytes")
    if config.get("dtype") != "float16" or config.get("quantization") != "none":
        raise ValueError("deployment variants require the pinned full-depth FP16 unquantized model")
    if not root.get("local_files_only"):
        raise ValueError("deployment variants must use staged local files only")
    resolution = root.get("resolution") or {}
    if resolution != {"width": 1280, "height": 720}:
        raise ValueError("deployment variants require native 1280x720 input/preprocessing")
    if variant == "actor-fp16" and config.get("deployment_mode") != "dense-original":
        raise ValueError("actor-fp16 must select the original dense model")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def parse_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    header = f"MIME-Version: 1.0\r\nContent-Type: {content_type}\r\n\r\n".encode("ascii")
    message = BytesParser(policy=email.policy.default).parsebytes(header + body)
    if not message.is_multipart():
        raise ValueError("request Content-Type must be multipart/form-data")
    fields: dict[str, bytes] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        if name in fields:
            raise ValueError(f"multipart field {name!r} must appear only once")
        payload = part.get_payload(decode=True)
        fields[name] = payload or b""
    return fields


def make_handler(model: Any, variant: str, configured: dict[str, Any], limits: dict[str, int], recognizer: Any | None = None) -> type[BaseHTTPRequestHandler]:
    inference_lock = Lock()
    max_image_bytes = int(limits.get("image_bytes", 12 * 1024 * 1024))
    max_text_chars = int(limits.get("command_chars", 512))
    from voice_control.speech_service import MAX_WAV_BYTES
    max_request_bytes = max_image_bytes + max_text_chars * 4 + 64 * 1024
    max_voice_request_bytes = max_image_bytes + MAX_WAV_BYTES + 64 * 1024

    class Handler(BaseHTTPRequestHandler):
        server_version = "Phase1Ground/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            request_id = getattr(self, "request_id", "-")
            print(f"{utc_now()} request_id={request_id} {fmt % args}", flush=True)

        def send_json(self, status: int, response: dict[str, Any]) -> None:
            payload = json.dumps(response, separators=(",", ":"), allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path != "/healthz":
                self.send_json(404, {"error": "not_found", "message": "use GET /healthz or POST /ground"})
                return
            health = {
                "status": "ready",
                "model_id": model.model_id,
                "model_revision": model.revision,
                "variant": variant,
                "device": model.device,
                "dtype": str(model.dtype).replace("torch.", ""),
                "quantization": model.quantization,
            }
            health.update(getattr(model, "response_metadata", {}))
            if recognizer is not None:
                health["speech"] = recognizer.health() if callable(getattr(recognizer, "health", None)) else {
                    "status": "ready", "backend": getattr(recognizer, "provider", "unknown"),
                    "quantization": getattr(recognizer, "quantization", "unknown"),
                }
            self.send_json(200, health)

        def do_POST(self) -> None:
            voice_request = self.path == "/voice-ground"
            if self.path != "/ground" and not voice_request:
                self.send_json(404, {"error": "not_found", "message": "use POST /ground"})
                return
            request_id = self.headers.get("X-Request-ID", "")
            self.request_id = request_id or "-"
            try:
                content_length = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                self.send_json(400, {"error": "invalid_content_length"})
                return
            request_budget = max_voice_request_bytes if voice_request else max_request_bytes
            if content_length <= 0 or content_length > request_budget:
                self.send_json(413 if content_length > request_budget else 400, {
                    "error": "request_size_rejected",
                    "maximum_bytes": max_request_bytes,
                })
                return
            content_type = self.headers.get("Content-Type", "")
            try:
                if not content_type.lower().startswith("multipart/form-data;"):
                    raise ValueError("request Content-Type must be multipart/form-data")
                server_started = time.perf_counter()
                fields = parse_multipart(content_type, self.rfile.read(content_length))
                required = ("image", "audio", "request_id", "window_identity") if voice_request else ("image", "command", "request_id")
                missing = [field for field in required if field not in fields]
                if missing:
                    raise ValueError(f"missing required multipart fields: {', '.join(missing)}")
                request_id = fields["request_id"].decode("utf-8", errors="strict")
                self.request_id = request_id
                if not request_id or len(request_id) > 128 or any(ord(character) < 32 for character in request_id):
                    raise ValueError("request_id must contain 1 to 128 printable characters")
                audio = fields.get("audio", b"")
                image_bytes = fields["image"]
                if not image_bytes or len(image_bytes) > max_image_bytes:
                    self.send_json(413, {"error": "image_size_rejected", "request_id": request_id, "maximum_bytes": max_image_bytes}); return
                if voice_request and not 0 < len(audio) <= MAX_WAV_BYTES:
                    raise ValueError("WAV size outside supported limits")
                speech_timings = {}
                if voice_request:
                    if recognizer is None:
                        self.send_json(503, {"error": "speech_recognizer_unavailable", "request_id": request_id}); return
                    speech_started = time.perf_counter()
                    command = recognizer.transcribe_wav(audio).get("text", "")
                    speech_timings["speech"] = round((time.perf_counter()-speech_started)*1000, 3)
                else:
                    command = fields["command"].decode("utf-8", errors="strict")
                if not command.strip() or len(command) > max_text_chars:
                    raise ValueError(f"command must contain 1 to {max_text_chars} characters")
                if voice_request:
                    try:
                        window_identity = json.loads(fields["window_identity"].decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ValueError("invalid window_identity JSON") from exc
                    if not isinstance(window_identity, dict) or set(window_identity) != {"window_id", "title", "width", "height"}:
                        raise ValueError("window_identity must include window_id, title, width, and height")
                image_started = time.perf_counter()
                from io import BytesIO
                with Image.open(BytesIO(image_bytes)) as source:
                    source.verify()
                with Image.open(BytesIO(image_bytes)) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                decode_ms = (time.perf_counter() - image_started) * 1000
                width, height = image.size
                if width < 1 or height < 1:
                    raise ValueError("screenshot dimensions must be positive")
                required_size = configured.get("required_image_size")
                if isinstance(required_size, dict):
                    required_size = [required_size.get("width"), required_size.get("height")]
                if required_size and [width, height] != [int(required_size[0]), int(required_size[1])]:
                    raise ValueError(f"screenshot must be {required_size[0]}x{required_size[1]}, got {width}x{height}")
                image_hash = hashlib.sha256(image_bytes).hexdigest()
                print(f"{utc_now()} request_id={request_id} image_sha256={image_hash} command_sha256={hashlib.sha256(command.encode()).hexdigest()} size={width}x{height}", flush=True)
                request_started = time.perf_counter()
                with inference_lock:
                    prediction = model.predict(image, command)
                x, y = float(prediction["x"]), float(prediction["y"])
                if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < 1 and 0 <= y < 1):
                    raise ValueError(f"model returned an invalid normalized point {(x, y)!r}")
                timings = dict(prediction["timings_ms"])
                timings["decode_preprocess"] += decode_ms
                timings["resident_request"] = (time.perf_counter() - request_started) * 1000 + decode_ms
                model_identity = {
                    "id": model.model_id,
                    "revision": model.revision,
                    "variant": variant,
                    "device": prediction["device"],
                    "dtype": prediction["dtype"],
                }
                model_identity.update(getattr(model, "response_metadata", {}))
                if prediction.get("selected_ids_sha256"):
                    model_identity["selected_ids_sha256"] = prediction["selected_ids_sha256"]
                response = {
                    "request_id": request_id,
                    "image_sha256": image_hash,
                    "image_size": {"width": width, "height": height},
                    "action": {"type": "click", "x": x, "y": y},
                    "timings_ms": timings,
                    "model": model_identity,
                }
                if voice_request:
                    response["speech_timings_ms"] = speech_timings
                    response["timings_ms"]["total_server"] = round((time.perf_counter()-server_started)*1000, 3)
                    response["window_identity"] = window_identity
                if prediction.get("execution"):
                    response["execution"] = prediction["execution"]
                self.send_json(200, response)
            except (UnicodeDecodeError, ValueError) as exc:
                self.send_json(400, {"error": "invalid_request", "request_id": request_id or None, "message": str(exc)})
            except Exception as exc:
                print(f"{utc_now()} request_id={request_id or '-'} inference_failure={type(exc).__name__}: {exc}\n{traceback.format_exc()}", flush=True)
                self.send_json(500, {"error": "inference_failed", "request_id": request_id or None, "failure_class": type(exc).__name__, "message": str(exc)})

    return Handler


def make_http_server(address: tuple[str, int], handler: type[BaseHTTPRequestHandler], *, single_worker: bool = False):
    server_type = HTTPServer if single_worker else ThreadingHTTPServer
    server = server_type(address, handler)
    if isinstance(server, ThreadingHTTPServer):
        server.daemon_threads = True
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument(
        "--single-worker", action="store_true",
        help="serve requests on the main thread; useful for serialized, resource-constrained replay",
    )
    args = parser.parse_args()
    try:
        recognizer = None
        configuration = json.loads(args.config.read_text())
        if args.variant not in configuration["models"]:
            raise ValueError(f"Unknown model variant {args.variant!r}")
        configured = dict(configuration["models"][args.variant])
        validate_deployment_variant(configured, args.variant, configuration)
        configured["cache_dir"] = str(Path(configuration.get("model_cache", "~/.cache/huggingface")).expanduser())
        configured["model_cache"] = configured["cache_dir"]
        configured["attention"] = configuration.get("attention", "sdpa")
        configured["gui_actor_source"] = configuration.get("gui_actor_source")
        configured["local_files_only"] = bool(configuration.get("local_files_only", configured.get("local_files_only", False)))
        configured["required_image_size"] = configuration.get("resolution")
        model = load_model(args.variant, configured)
        server = make_http_server(
            (args.bind, args.port),
            make_handler(model, args.variant, configured, configuration.get("limits", {}), recognizer),
            single_worker=args.single_worker,
        )
        startup = {"status": "ready", "bind": args.bind, "port": args.port, "variant": args.variant, "model_id": model.model_id, "revision": model.revision, "device": model.device}
        startup.update(getattr(model, "response_metadata", {}))
        print(json.dumps(startup, allow_nan=False), flush=True)
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"service startup failed: {type(exc).__name__}: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
