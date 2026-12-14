"""Offline CPU INT8 speech-to-text for voice GUI commands.

The default backend is the repository's cached faster-whisper tiny.en model.
The CLI and resident HTTP service share the same recognizer and strict WAV
contract. Importing this module does not load the model or capture audio.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO

SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 30
MODEL_ID = "Systran/faster-whisper-tiny.en"
MODEL_REVISION = "0d3d19a32d3338f10357c0889762bd8d64bbdeba"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = (
    ROOT
    / "runs/voice-app/pc-screen/models/whisper/models--Systran--faster-whisper-tiny.en"
    / "snapshots"
    / MODEL_REVISION
)
REQUIRED_MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")


def read_pcm16_wav(source: Path | str | bytes | bytearray | memoryview | BinaryIO) -> list[float]:
    """Read mono 16 kHz PCM16 WAV from a path, bytes, or binary file object."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        source = io.BytesIO(bytes(source))
    with wave.open(str(source) if isinstance(source, (Path, str)) else source, "rb") as wav:
        if wav.getnchannels() != 1:
            raise ValueError(f"expected mono audio, found {wav.getnchannels()} channels")
        if wav.getframerate() != SAMPLE_RATE:
            raise ValueError(f"expected {SAMPLE_RATE} Hz audio, found {wav.getframerate()} Hz")
        if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
            raise ValueError("expected uncompressed 16-bit PCM WAV audio")
        frame_count = wav.getnframes()
        if frame_count == 0:
            raise ValueError("audio contains no samples")
        if frame_count > SAMPLE_RATE * MAX_AUDIO_SECONDS:
            raise ValueError(f"audio exceeds the {MAX_AUDIO_SECONDS}-second limit")
        raw = wav.readframes(frame_count)
        if len(raw) != frame_count * 2:
            raise ValueError("WAV audio data is truncated")
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return [sample / 32768.0 for sample in samples]


def record_microphone(seconds: float, device: str | None, destination: Path) -> None:
    """Record a real microphone sample through ALSA's arecord command."""
    if not math.isfinite(seconds) or not float(seconds).is_integer() or not 1 <= seconds <= MAX_AUDIO_SECONDS:
        raise ValueError(f"record duration must be an integer from 1 to {MAX_AUDIO_SECONDS} seconds")
    executable = shutil.which("arecord")
    if executable is None:
        raise RuntimeError("arecord is required for microphone capture; install alsa-utils")
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [executable, "-q", "-t", "wav", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1"]
    if device:
        command.extend(["-D", device])
    command.extend(["-d", str(int(seconds)), str(destination)])
    subprocess.run(command, check=True, timeout=seconds + 10)


def inspect_wav(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as wav:
        channels, sample_rate, width, compression, frames = (
            wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype(), wav.getnframes()
        )
    duration = frames / sample_rate if sample_rate else 0
    if channels != 1 or sample_rate != SAMPLE_RATE or width != 2 or compression != "NONE":
        raise ValueError(f"{path}: expected uncompressed mono 16 kHz PCM16 WAV")
    if frames <= 0 or duration > MAX_AUDIO_SECONDS:
        raise ValueError(f"{path}: expected audio duration in (0, {MAX_AUDIO_SECONDS}] seconds")
    return {
        "channels": channels,
        "sample_rate_hz": sample_rate,
        "sample_width_bits": 8 * width,
        "frames": frames,
        "duration_seconds": round(duration, 4),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_recognizer(
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    num_threads: int = 2,
    provider: str = "cpu",
    quantization: str = "int8",
) -> Any:
    if num_threads < 1:
        raise ValueError("num_threads must be at least 1")
    if provider != "cpu":
        raise ValueError("the Whisper speech runtime currently supports CPU only")
    if quantization != "int8":
        raise ValueError("the Whisper speech runtime currently supports INT8 only")
    model_path = Path(model_dir)
    missing = [name for name in REQUIRED_MODEL_FILES if not (model_path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"cached Whisper model is unavailable at {model_path}; missing {', '.join(missing)}; "
            "model downloads are disabled"
        )
    # Avoid implicit Hugging Face downloads; only the caller's local snapshot is used.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("speech backend missing; install with `python -m pip install -e '.[speech]'`") from exc
    return WhisperModel(
        str(model_path), device="cpu", compute_type="int8", cpu_threads=num_threads,
        num_workers=1, local_files_only=True,
    )


def _decode(model: Any, samples: list[float]) -> str:
    import numpy as np

    segments, _ = model.transcribe(
        np.asarray(samples, dtype=np.float32),
        language="en",
        beam_size=1,
        best_of=1,
        temperature=0,
        condition_on_previous_text=False,
        vad_filter=False,
        word_timestamps=False,
    )
    # faster-whisper returns a lazy segment iterator; consume it inside the timed section.
    return " ".join(segment.text.strip() for segment in segments).strip()


class SpeechRecognizer:
    """Reusable CPU INT8 Whisper recognizer for the standalone CLI and HTTP service."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        num_threads: int = 2,
        provider: str = "cpu",
        quantization: str = "int8",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.num_threads = num_threads
        self.provider = provider
        self.quantization = quantization
        self._recognizer = make_recognizer(self.model_dir, num_threads, provider, quantization)
        self._lock = Lock()

    def transcribe_wav(self, wav_source: Path | str | bytes | bytearray | memoryview | BinaryIO) -> dict[str, Any]:
        samples = read_pcm16_wav(wav_source)
        return self.transcribe_samples(samples)

    def transcribe_samples(self, samples: list[float]) -> dict[str, Any]:
        with self._lock:
            started = time.perf_counter()
            text = _decode(self._recognizer, samples)
            inference_ms = (time.perf_counter() - started) * 1000
        duration = len(samples) / SAMPLE_RATE
        return {
            "text": text,
            "audio_duration_seconds": duration,
            "inference_ms": round(inference_ms, 3),
            "real_time_factor": round(inference_ms / duration / 1000, 4),
            "model": MODEL_ID,
            "provider": self.provider,
            "quantization": self.quantization,
            "num_threads": self.num_threads,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path, nargs="+", help="one or more local mono 16 kHz PCM16 WAV files")
    inputs.add_argument("--record-seconds", type=int, help="record 1 to 30 seconds from the selected microphone")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="local cached Whisper snapshot")
    parser.add_argument("--device", help="optional ALSA capture device for --record-seconds")
    parser.add_argument("--save-recording", type=Path, help="preserve microphone audio to this new local path")
    parser.add_argument("--num-threads", "--threads", dest="num_threads", type=int, default=2)
    args = parser.parse_args()
    if args.num_threads < 1:
        parser.error("--num-threads must be at least 1")
    if args.record_seconds is not None and not 1 <= args.record_seconds <= MAX_AUDIO_SECONDS:
        parser.error(f"--record-seconds must be from 1 to {MAX_AUDIO_SECONDS}")
    if args.audio and (args.device or args.save_recording):
        parser.error("--device and --save-recording require --record-seconds")
    if args.save_recording and args.save_recording.exists():
        parser.error(f"refusing to overwrite existing recording: {args.save_recording}")

    temporary: Path | None = None
    try:
        if args.audio:
            inputs_to_process = [(path.expanduser().resolve(strict=True), path.expanduser().resolve(strict=True)) for path in args.audio]
        else:
            if args.save_recording:
                audio_path = args.save_recording.expanduser().resolve()
                audio_path.parent.mkdir(parents=True, exist_ok=True)
                if audio_path.exists():
                    parser.error(f"refusing to overwrite existing recording: {audio_path}")
            else:
                temp = tempfile.NamedTemporaryFile(prefix="voice-gui-stt-", suffix=".wav", delete=False)
                temp.close()
                audio_path = Path(temp.name)
                temporary = audio_path
            record_microphone(args.record_seconds, args.device, audio_path)
            inputs_to_process = [(audio_path, audio_path if args.save_recording else None)]

        prepared = []
        for source_path, display_path in inputs_to_process:
            diagnostics = inspect_wav(source_path)
            samples = read_pcm16_wav(source_path)
            prepared.append((source_path, display_path, diagnostics, samples))

        model_started = time.perf_counter()
        recognizer = SpeechRecognizer(args.model_dir, num_threads=args.num_threads)
        model_load_ms = (time.perf_counter() - model_started) * 1000
        clips = []
        for source_path, display_path, diagnostics, samples in prepared:
            result = recognizer.transcribe_samples(samples)
            clips.append({
                "audio_path": str(display_path) if display_path else None,
                "sha256": sha256(source_path),
                **diagnostics,
                **result,
            })
        print(json.dumps({
            "model_revision": MODEL_REVISION if args.model_dir == DEFAULT_MODEL_DIR else None,
            "model_load_ms": round(model_load_ms, 3),
            "clips": clips,
        }, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
