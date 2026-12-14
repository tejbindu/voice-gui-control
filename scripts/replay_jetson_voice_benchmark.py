#!/usr/bin/env python3
"""Replay frozen WAV/PNG pairs through legacy, unified, or local-PC-ASR paths."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from voice_control.http import multipart
from voice_control.speech_to_text import DEFAULT_MODEL_DIR, SpeechRecognizer

MANIFEST = ROOT / "runs/final/voice-fixtures/firefox3-vm-verification/persistent-v5/target-manifest-persistent-v5.jsonl"
RECORDINGS = ROOT / "runs/final/voice-fixtures/audio/human/recording-manifest.jsonl"
FIXTURES = ROOT / "runs/final/voice-fixtures"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_pairs() -> list[dict[str, Any]]:
    manifest = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    recordings = [json.loads(line) for line in RECORDINGS.read_text().splitlines() if line.strip()]
    output = []
    for task in ("FF-01", "FF-02", "FF-03"):
        row = next(item for item in manifest if item["task_id"] == task)
        audio = next(item for item in recordings if item.get("speaker_code") == "S01"
                     and item.get("task_id") == task and item.get("take") == 1)
        output.append({"task_id": task, "audio": FIXTURES / audio["path"],
                       "image": ROOT / row["source_screenshot_path"], "request_id_base": task})
    return output


def digest(path: Path) -> str:
    return sha(path.read_bytes())


def post(url: str, body: bytes, content_type: str, request_id: str) -> tuple[int, bytes]:
    request = Request(url, data=body, headers={"Content-Type": content_type, "X-Request-ID": request_id}, method="POST")
    try:
        with urlopen(request, timeout=120) as response:
            return response.status, response.read(65537)
    except HTTPError as exc:
        return exc.code, exc.read(65537)


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"response contains a non-finite number: {token}")
    return value


def reject_nonfinite(value: Any, location: str = "response") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{location} contains a non-finite number")
    if isinstance(value, dict):
        for key, item in value.items():
            reject_nonfinite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            reject_nonfinite(item, f"{location}[{index}]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("legacy", "unified", "pc-whisper"), required=True)
    parser.add_argument("--speech-url", default="http://127.0.0.1:8124")
    parser.add_argument("--ground-url", default="http://127.0.0.1:8123")
    parser.add_argument("--speech-model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--speech-threads", type=int, default=2)
    parser.add_argument("--arm-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--pair", action="append", nargs=3, metavar=("TASK_ID", "WAV", "PNG"),
                        help="explicit task/audio/screenshot pair; provide exactly three times")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if min(args.warmups, args.repeats) < 0 or args.repeats < 1:
        parser.error("repeats >=1 and warmups >=0 required")
    if args.speech_threads < 1:
        parser.error("speech threads must be at least one")

    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output directory must be fresh and empty")
    output.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs() if not args.pair else [
        {"task_id": task, "audio": Path(wav).resolve(), "image": Path(image).resolve(), "request_id_base": task}
        for task, wav, image in args.pair
    ]
    if len(pairs) != 3 or len({pair["task_id"] for pair in pairs}) != 3:
        parser.error("exactly three unique pairs are required")
    for pair in pairs:
        if not pair["audio"].is_file() or not pair["image"].is_file():
            parser.error(f"missing input for {pair['task_id']}")
        pair["audio_sha256"] = digest(pair["audio"])
        pair["image_sha256"] = digest(pair["image"])
        pair["audio_bytes"] = pair["audio"].stat().st_size
        pair["image_bytes"] = pair["image"].stat().st_size

    recognizer = None
    asr_runtime: dict[str, Any] | None = None
    if args.mode == "pc-whisper":
        try:
            asr_runtime = {"backend": "faster-whisper", "model": "Systran/faster-whisper-tiny.en",
                           "revision": "0d3d19a32d3338f10357c0889762bd8d64bbdeba",
                           "provider": "cpu", "compute_type": "int8", "num_threads": args.speech_threads,
                           "faster_whisper_version": importlib.metadata.version("faster-whisper"),
                           "ctranslate2_version": importlib.metadata.version("ctranslate2"), "model_load_ms": None,
                           "model_dir": str(args.speech_model_dir.resolve())}
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError("local PC Whisper mode requires the pinned speech extra") from exc

    identity = {
        "arm_id": args.arm_id, "mode": args.mode, "warmups_per_pair": args.warmups,
        "timed_repetitions_per_pair": args.repeats, "expected_timed_requests": 3 * args.repeats,
        "timing_boundary": "client monotonic clock starts after WAV and PNG bytes are resident; ends after response identity, image hash, and finite click coordinates validate",
        "pc_asr_runtime": asr_runtime,
        "inputs": [{key: (str(value.relative_to(ROOT)) if isinstance(value, Path) and value.is_relative_to(ROOT)
                           else str(value) if isinstance(value, Path) else value)
                    for key, value in pair.items()} for pair in pairs],
    }
    (output / "identity.json").write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")
    if args.prepare_only:
        return 0
    if args.mode == "pc-whisper":
        load_started = time.perf_counter_ns()
        recognizer = SpeechRecognizer(args.speech_model_dir, num_threads=args.speech_threads,
                                      provider="cpu", quantization="int8")
        asr_runtime["model_load_ms"] = (time.perf_counter_ns() - load_started) / 1e6
        identity["pc_asr_runtime"] = asr_runtime
        (output / "identity.json").write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")

    requests_path = output / "requests.jsonl"
    with requests_path.open("x", encoding="utf-8") as stream:
        for pair in pairs:
            for index in range(args.warmups + args.repeats):
                warmup = index < args.warmups
                request_id = f"{args.arm_id}-{pair['task_id']}-{index + 1}-{uuid.uuid4().hex[:8]}"
                # Both frozen inputs are available before the timed boundary.
                wav = pair["audio"].read_bytes()
                image = pair["image"].read_bytes()
                started_ns = time.perf_counter_ns()
                calls: list[dict[str, Any]] = []
                response: dict[str, Any] = {}
                failure: dict[str, str] | None = None
                asr: dict[str, Any] | None = None

                try:
                    if args.mode == "pc-whisper":
                        assert recognizer is not None
                        local_started = time.perf_counter_ns()
                        recognition = recognizer.transcribe_wav(wav)
                        local_wall_ms = (time.perf_counter_ns() - local_started) / 1e6
                        command = recognition.get("text")
                        if not isinstance(command, str) or not command.strip() or len(command) > 512:
                            raise ValueError("local Whisper returned missing or invalid command text")
                        asr = {"client_wall_ms": local_wall_ms, "decoder_ms": recognition.get("inference_ms"),
                               "audio_duration_seconds": recognition.get("audio_duration_seconds"),
                               "real_time_factor": recognition.get("real_time_factor"),
                               "model": recognition.get("model"), "provider": recognition.get("provider"),
                               "quantization": recognition.get("quantization"),
                               "num_threads": recognition.get("num_threads")}
                        fields = {"image": ("screen.png", image, "image/png"),
                                  "command": (None, command.strip().encode(), "text/plain; charset=utf-8"),
                                  "request_id": (None, request_id.encode(), "text/plain")}
                        body, content_type = multipart(fields)
                        http_started = time.perf_counter_ns()
                        status, raw = post(args.ground_url.rstrip("/") + "/ground", body, content_type, request_id)
                        calls.append({"stage": "ground", "client_rtt_ms": (time.perf_counter_ns() - http_started) / 1e6,
                                      "http_status": status})
                    elif args.mode == "legacy":
                        speech_http_started = time.perf_counter_ns()
                        status, raw = post(args.speech_url.rstrip("/") + "/transcribe", wav, "audio/wav", request_id + "-speech")
                        speech = json.loads(raw, parse_float=parse_finite_float,
                                            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
                        calls.append({"stage": "speech", "client_rtt_ms": (time.perf_counter_ns() - speech_http_started) / 1e6,
                                      "http_status": status})
                        if status != 200 or not isinstance(speech, dict):
                            raise ValueError(f"speech endpoint returned HTTP {status} or a non-object response")
                        reject_nonfinite(speech)
                        command = speech.get("text")
                        if not isinstance(command, str) or not command.strip():
                            raise ValueError("speech response did not contain text")
                        fields = {"image": ("screen.png", image, "image/png"),
                                  "command": (None, command.strip().encode(), "text/plain; charset=utf-8"),
                                  "request_id": (None, request_id.encode(), "text/plain")}
                        body, content_type = multipart(fields)
                        http_started = time.perf_counter_ns()
                        status, raw = post(args.ground_url.rstrip("/") + "/ground", body, content_type, request_id)
                        calls.append({"stage": "ground", "client_rtt_ms": (time.perf_counter_ns() - http_started) / 1e6,
                                      "http_status": status})
                    else:
                        window = {"window_id": 0, "title": "frozen persistent-v5 Firefox", "width": 1280, "height": 720}
                        fields = {"image": ("screen.png", image, "image/png"),
                                  "audio": ("command.wav", wav, "audio/wav"),
                                  "request_id": (None, request_id.encode(), "text/plain"),
                                  "window_identity": (None, json.dumps(window).encode(), "application/json")}
                        body, content_type = multipart(fields)
                        http_started = time.perf_counter_ns()
                        status, raw = post(args.ground_url.rstrip("/") + "/voice-ground", body, content_type, request_id)
                        calls.append({"stage": "unified", "client_rtt_ms": (time.perf_counter_ns() - http_started) / 1e6,
                                      "http_status": status})

                    if len(raw) > 65536:
                        raise ValueError("grounding response exceeds 64 KiB")
                    prediction = json.loads(raw, parse_float=parse_finite_float,
                                            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
                    if status != 200 or not isinstance(prediction, dict):
                        raise ValueError(f"grounding endpoint returned HTTP {status} or a non-object response")
                    reject_nonfinite(prediction)
                    if prediction.get("request_id") != request_id:
                        raise ValueError("grounding response request ID mismatch")
                    if prediction.get("image_sha256") != pair["image_sha256"]:
                        raise ValueError("grounding response screenshot hash mismatch")
                    action = prediction.get("action")
                    if not isinstance(action, dict) or set(action) != {"type", "x", "y"} or action.get("type") != "click":
                        raise ValueError("grounding response did not contain a click coordinate")
                    if not all(finite(action.get(key)) and 0 <= action[key] < 1 for key in ("x", "y")):
                        raise ValueError("grounding response click coordinates are non-finite or out of bounds")
                    timings = prediction.get("timings_ms")
                    if not isinstance(timings, dict) or not all(finite(value) and value >= 0
                                                                  for value in timings.values()):
                        raise ValueError("grounding response timings are invalid")
                    response = prediction
                except Exception as exc:
                    failure = {"class": type(exc).__name__, "message": str(exc)}

                client_total_ms = (time.perf_counter_ns() - started_ns) / 1e6
                row = {"schema_version": 2, "arm_id": args.arm_id, "mode": args.mode,
                       "task_id": pair["task_id"], "repetition": index + 1 if warmup else index - args.warmups + 1,
                       "request_id": request_id, "warmup": warmup, "client_total_ms": client_total_ms,
                       "calls": calls, "pc_asr": asr, "response": response, "failure": failure}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
