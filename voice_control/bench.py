"""Offline accuracy and latency benchmark with explicit failures and memory telemetry."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from voice_control.models import load_model


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def reject_retired_xfce_fixtures(rows: list[dict[str, Any]], root: Path) -> None:
    registry = root / "fixtures/retired-xfce-images.sha256"
    retired_hashes = set(registry.read_text().split()) if registry.is_file() else set()
    retired_paths = (
        "/archive/xfce-desktop/",
        "/fixtures/phase1/live/",
        "/fixtures/phase2/data/real-app/",
        "/fixtures/phase2/data/real-app-dev/",
    )
    for row in rows:
        image_path = f"/{row.get('image_path', '')}"
        case_id = str(row.get("case_id", ""))
        digest = row.get("sha256") or row.get("image_sha256")
        if digest in retired_hashes or case_id.startswith(("phase2-dev-", "phase2-real-")) or any(
            part in image_path for part in retired_paths
        ):
            raise ValueError(f"Retired Xfce fixture {case_id!r} cannot be used in experiments. Use Ubuntu GNOME fixtures.")


def load_manifest(path: Path, root: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Fixture manifest does not exist: {path}")
    cases = []
    seen_ids: set[str] = set()
    families: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid manifest JSON at {path}:{line_number}: {exc}") from exc
        required = ("case_id", "screen_family", "split", "app", "image_path", "sha256", "width", "height", "command", "valid_boxes")
        missing = [key for key in required if key not in case]
        if missing:
            raise ValueError(f"Manifest case at line {line_number} is missing {', '.join(missing)}")
        if case["case_id"] in seen_ids:
            raise ValueError(f"Duplicate case ID {case['case_id']!r} at manifest line {line_number}")
        seen_ids.add(case["case_id"])
        previous_split = families.setdefault(case["screen_family"], case["split"])
        if previous_split != case["split"]:
            raise ValueError(f"Screen family {case['screen_family']!r} appears in both {previous_split!r} and {case['split']!r}")
        image_path = (root / case["image_path"]).resolve()
        if not image_path.is_relative_to(root.resolve()):
            raise ValueError(f"Fixture image must remain inside the repository: {case['image_path']!r}")
        case["_resolved_image"] = image_path
        cases.append(case)
    if not cases:
        raise ValueError(f"Fixture manifest is empty: {path}")
    reject_retired_xfce_fixtures(cases, root)
    return cases


def choose_cases(cases: list[dict[str, Any]], mode: str, seed: int) -> list[dict[str, Any]]:
    if mode == "smoke":
        candidates = [case for case in cases if case["split"] == "development"]
        selected = []
        for app in sorted({case["app"] for case in candidates}):
            selected.extend(sorted((case for case in candidates if case["app"] == app), key=lambda item: item["case_id"])[:2])
        return selected
    if mode == "accuracy":
        candidates = [case for case in cases if case["split"] == "test"]
        counts = {app: sum(case["app"] == app for case in candidates) for app in sorted({case["app"] for case in candidates})}
        if len(counts) != 4 or any(count != 12 for count in counts.values()):
            raise ValueError(f"Locked accuracy run needs exactly 12 test cases per app across four apps; got {counts}")
        return sorted(candidates, key=lambda item: item["case_id"])
    candidates = [case for case in cases if case["split"] == "development"]
    selected = []
    for app in sorted({case["app"] for case in candidates}):
        selected.extend(sorted((case for case in candidates if case["app"] == app), key=lambda item: item["case_id"])[:3])
    if len(selected) != 12:
        raise ValueError(f"Latency run needs three development cases per app across four apps; got {len(selected)}")
    rng = random.Random(seed)
    rng.shuffle(selected)
    return selected


class Telemetry:
    def __init__(self, output_dir: Path, sample_ms: int = 100):
        self.output_dir = output_dir
        self.sample_ms = sample_ms
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.stats_thread: threading.Thread | None = None
        self.stats_process: subprocess.Popen[str] | None = None
        self.preload_samples: list[dict[str, Any]] = []

    def _memory_loop(self) -> None:
        output = self.output_dir / "telemetry.jsonl"
        with output.open("a") as stream:
            while not self.stop_event.is_set():
                try:
                    values: dict[str, int] = {}
                    for line in Path("/proc/meminfo").read_text().splitlines():
                        key, _, value = line.partition(":")
                        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                            values[key] = int(value.strip().split()[0])
                    status = Path("/proc/self/status").read_text()
                    rss = re.search(r"^VmRSS:\s+(\d+)", status, re.MULTILINE)
                    row = {
                        "utc": utc_now(),
                        "monotonic_ns": time.monotonic_ns(),
                        "mem_total_kib": values.get("MemTotal"),
                        "mem_available_kib": values.get("MemAvailable"),
                        "mem_used_kib": values.get("MemTotal", 0) - values.get("MemAvailable", 0),
                        "swap_total_kib": values.get("SwapTotal"),
                        "swap_free_kib": values.get("SwapFree"),
                        "process_rss_kib": int(rss.group(1)) if rss else None,
                    }
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    stream.flush()
                    self.preload_samples.append(row)
                except Exception as exc:
                    stream.write(json.dumps({"utc": utc_now(), "telemetry_error": str(exc)}) + "\n")
                    stream.flush()
                self.stop_event.wait(self.sample_ms / 1000)

    def _tegrastats_loop(self) -> None:
        path = self.output_dir / "tegrastats.log"
        assert self.stats_process is not None and self.stats_process.stdout is not None
        with path.open("a") as stream:
            for line in self.stats_process.stdout:
                stream.write(line)
                stream.flush()
                if self.stop_event.is_set() and self.stats_process.poll() is not None:
                    break

    def start(self) -> None:
        self.thread = threading.Thread(target=self._memory_loop, name="memory-sampler", daemon=True)
        self.thread.start()
        executable = shutil.which("tegrastats")
        if executable:
            self.stats_process = subprocess.Popen(
                [executable, "--interval", str(self.sample_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            self.stats_thread = threading.Thread(target=self._tegrastats_loop, name="tegrastats-sampler", daemon=True)
            self.stats_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
        if self.stats_process and self.stats_process.poll() is None:
            self.stats_process.send_signal(signal.SIGTERM)
            try:
                self.stats_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.stats_process.kill()
                self.stats_process.wait(timeout=2)
        if self.stats_thread:
            self.stats_thread.join(timeout=3)


def import_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in ("torch", "torchvision", "transformers", "qwen-vl-utils", "bitsandbytes", "tensorrt", "Pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def packed_module_evidence(model: Any) -> list[dict[str, Any]]:
    evidence = []
    for name, module in model.model.named_modules():
        if not module.__class__.__name__.lower().startswith(("linear8bit", "linear4bit")):
            continue
        weight = getattr(module, "weight", None)
        state = getattr(weight, "quant_state", None)
        scales = getattr(state, "absmax", None) if state is not None else None
        evidence.append({
            "name": name,
            "module_class": module.__class__.__name__,
            "weight_parameter_class": weight.__class__.__name__ if weight is not None else None,
            "weight_shape": list(weight.shape) if weight is not None else None,
            "weight_device": str(weight.device) if weight is not None else None,
            "weight_packed_dtype": str(weight.dtype) if weight is not None else None,
            "weight_has_CB": hasattr(weight, "CB") if weight is not None else False,
            "weight_has_SCB": hasattr(weight, "SCB") if weight is not None else False,
            "state_has_CB": hasattr(getattr(module, "state", None), "CB"),
            "state_has_SCB": hasattr(getattr(module, "state", None), "SCB"),
            "compute_dtype": str(getattr(module, "compute_dtype", None)),
            "quant_type": getattr(state, "quant_type", None),
            "blocksize": getattr(state, "blocksize", None),
            "quant_state_absmax_shape": list(scales.shape) if scales is not None else None,
            "int8_has_fp16_weights": getattr(module, "has_fp16_weights", None),
        })
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--mode", choices=("smoke", "accuracy", "latency"), required=True)
    parser.add_argument("--manifest", type=Path, default=Path("fixtures/phase1/manifest.jsonl"))
    args = parser.parse_args()

    root = Path.cwd().resolve()
    config_path = args.config.resolve()
    try:
        config = json.loads(config_path.read_text())
        variants = config["models"]
        if args.variant not in variants:
            raise ValueError(f"Unknown variant {args.variant!r}; configured variants are {', '.join(variants)}")
        cases = load_manifest(args.manifest.resolve(), root)
        selected = choose_cases(cases, args.mode, int(config.get("seed", 690)))
        for case in selected:
            image_path = case["_resolved_image"]
            if not image_path.is_file():
                raise FileNotFoundError(f"Fixture image not found: {image_path}")
            actual_hash = digest_file(image_path)
            if actual_hash != case["sha256"]:
                raise ValueError(f"Fixture hash mismatch for {case['case_id']}: manifest={case['sha256']} actual={actual_hash}")
            with Image.open(image_path) as image:
                if image.size != (case["width"], case["height"]):
                    raise ValueError(f"Fixture {case['case_id']} size is {image.size}; manifest records {(case['width'], case['height'])}")
        run_started_utc = utc_now()
        run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{args.variant}-{uuid.uuid4().hex[:6]}"
        run_root = (root / config.get("run_root", "runs")).resolve()
        if not run_root.is_relative_to(root):
            raise ValueError("Configured run_root must be inside the repository")
        output = run_root / run_id
        output.mkdir(parents=True, exist_ok=False)
        configured = dict(variants[args.variant])
        configured["cache_dir"] = str(Path(config.get("model_cache", "~/.cache/huggingface")).expanduser())
        configured["model_cache"] = configured["cache_dir"]
        configured["attention"] = config.get("attention", "sdpa")
        configured["gui_actor_source"] = config.get("gui_actor_source")
        write_json(output / "config.json", {
            "run_id": run_id,
            "mode": args.mode,
            "variant": args.variant,
            "configuration": config,
            "fixture_manifest": str(args.manifest.resolve().relative_to(root)),
            "fixture_manifest_sha256": digest_file(args.manifest.resolve()),
            "selected_case_ids": [case["case_id"] for case in selected],
            "started_utc": run_started_utc,
        })
        write_json(output / "environment.json", {
            "os_release": Path("/etc/os-release").read_text() if Path("/etc/os-release").is_file() else None,
            "uname": platform.uname()._asdict(),
            "python": sys.version,
            "versions": import_versions(),
            "git_branch": subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True).stdout.strip(),
            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        })
        requests_path = output / "requests.jsonl"
        telemetry = Telemetry(output)
        telemetry.start()
        print(f"Run {run_id}: recording 30 seconds of device idle telemetry before loading {configured['id']}.", flush=True)
        time.sleep(30)
        idle_sample_count = len(telemetry.preload_samples)
        try:
            load_started = time.monotonic_ns()
            model = load_model(args.variant, configured)
            load_ms = (time.monotonic_ns() - load_started) / 1_000_000
            write_json(output / "load.json", {
                "status": "loaded",
                "duration_ms": load_ms,
                "utc": utc_now(),
                "model_id": model.model_id,
                "model_revision": model.revision,
                "device": model.device,
                "dtype": str(model.dtype).replace("torch.", ""),
                "quantization": model.quantization,
                "model_config_use_return_dict": getattr(getattr(model, "model", None), "config", None).use_return_dict
                if getattr(getattr(model, "model", None), "config", None) is not None else None,
                "packed_module_evidence": packed_module_evidence(model),
                "upstream_source_revision": getattr(model, "source_revision", None),
            })
        except Exception as exc:
            write_json(output / "load.json", {
                "status": "failed",
                "utc": utc_now(),
                "failure_stage": "model_load",
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
                "available_memory_kib_at_failure": next((row["mem_available_kib"] for row in reversed(telemetry.preload_samples) if "mem_available_kib" in row), None),
            })
            telemetry.stop()
            summary = {
                "run_id": run_id,
                "status": "model_load_failed",
                "variant": args.variant,
                "mode": args.mode,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "idle_sample_count": idle_sample_count,
                "telemetry_samples": len(telemetry.preload_samples),
                "run_directory": str(output),
            }
            write_json(output / "summary.json", summary)
            print(json.dumps(summary, indent=2))
            return 1

        try:
            import torch
            if model.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            torch = None

        warmups = int(config.get("benchmark", {}).get("warmups", 10))
        dev = sorted((case for case in cases if case["split"] == "development"), key=lambda row: row["case_id"])
        completed_warmups = 0
        try:
            for warmup in dev[:warmups]:
                with Image.open(warmup["_resolved_image"]) as image:
                    model.predict(ImageOps.exif_transpose(image).convert("RGB"), warmup["command"])
                completed_warmups += 1
        except Exception as exc:
            telemetry.stop()
            warmup_result = {
                "status": "failed",
                "failure_stage": "warmup",
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
                "completed_warmups": completed_warmups,
                "required_warmups": min(warmups, len(dev)),
                "model_load_ms": load_ms,
                "available_memory_kib_at_failure": next((row["mem_available_kib"] for row in reversed(telemetry.preload_samples) if "mem_available_kib" in row), None),
            }
            write_json(output / "warmup.json", warmup_result)
            summary = {
                "run_id": run_id,
                "status": "warmup_failed",
                "variant": args.variant,
                "mode": args.mode,
                "attempts": len(selected) * (int(config.get("benchmark", {}).get("latency_repeats", 10)) if args.mode == "latency" else 1),
                "completed_predictions": 0,
                "target_hits": 0,
                "target_hit_rate": None,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "warmup": warmup_result,
                "run_directory": str(output),
            }
            write_json(output / "summary.json", summary)
            print(json.dumps(summary, indent=2))
            return 1

        repetitions = int(config.get("benchmark", {}).get("latency_repeats", 10)) if args.mode == "latency" else 1
        rows: list[dict[str, Any]] = []
        successful_model_ms: list[float] = []
        successful_request_ms: list[float] = []
        hits = 0
        attempts = len(selected) * repetitions
        with requests_path.open("w") as stream:
            for repeat in range(repetitions):
                batch = list(selected)
                if args.mode == "latency" and repeat % 2:
                    batch.reverse()
                for case in batch:
                    request_id = f"{run_id}-{case['case_id']}-r{repeat:02d}"
                    row: dict[str, Any] = {
                        "utc": utc_now(),
                        "run_id": run_id,
                        "request_id": request_id,
                        "case_id": case["case_id"],
                        "command_sha256": hashlib.sha256(case["command"].encode()).hexdigest(),
                        "image_sha256": case["sha256"],
                        "app": case["app"],
                        "width": case["width"],
                        "height": case["height"],
                        "model_id": model.model_id,
                        "model_revision": model.revision,
                        "runtime": f"PyTorch {importlib.metadata.version('torch')}",
                        "variant": args.variant,
                        "repeat": repeat,
                        "dtype": str(model.dtype).replace("torch.", ""),
                        "device": model.device,
                        "failure_class": None,
                    }
                    request_started = time.monotonic_ns()
                    try:
                        decode_started = time.monotonic_ns()
                        with Image.open(case["_resolved_image"]) as source:
                            image = ImageOps.exif_transpose(source).convert("RGB")
                        row["image_decode_ms"] = (time.monotonic_ns() - decode_started) / 1_000_000
                        prediction = model.predict(image, case["command"])
                        predicted_x, predicted_y = float(prediction["x"]), float(prediction["y"])
                        if not (math.isfinite(predicted_x) and math.isfinite(predicted_y) and 0 <= predicted_x < 1 and 0 <= predicted_y < 1):
                            raise ValueError(f"Invalid normalized coordinates: {(predicted_x, predicted_y)!r}")
                        point_px = [math.floor(predicted_x * case["width"]), math.floor(predicted_y * case["height"])]
                        target_hit = any(left <= point_px[0] < right and top <= point_px[1] < bottom for left, top, right, bottom in case["valid_boxes"])
                        row.update({
                            "prediction_normalized": [predicted_x, predicted_y],
                            "prediction_pixel": point_px,
                            "target_hit": target_hit,
                            "timings_ms": prediction["timings_ms"],
                            "patch_grid": prediction.get("patch_grid"),
                            "model_raw_output": prediction.get("raw"),
                        })
                        if prediction.get("patch_scores") is not None:
                            grid = prediction.get("patch_grid") or {}
                            patch_scores = prediction["patch_scores"]
                            expected_scores = grid.get("width", 0) * grid.get("height", 0)
                            row["patch_score_count"] = len(patch_scores)
                            row["patch_grid_count_valid"] = expected_scores == len(patch_scores)
                            if not row["patch_grid_count_valid"]:
                                raise ValueError(f"Patch score count {len(patch_scores)} disagrees with grid {grid}")
                            already_saved = sum(1 for previous in rows if previous.get("patch_scores_saved"))
                            if already_saved < 5:
                                row["patch_scores_saved"] = True
                                row["patch_scores"] = patch_scores
                        successful_model_ms.append(sum(prediction["timings_ms"].values()))
                        hits += int(target_hit)
                        row["failure_class"] = None
                    except Exception as exc:
                        row.update({
                            "target_hit": False,
                            "failure_class": type(exc).__name__,
                            "failure": str(exc),
                        })
                    finally:
                        row["monotonic_elapsed_ms"] = (time.monotonic_ns() - request_started) / 1_000_000
                        if row.get("failure_class") is None:
                            successful_request_ms.append(row["monotonic_elapsed_ms"])
                        rows.append(row)
                        stream.write(json.dumps(row, separators=(",", ":"), default=str) + "\n")
                        stream.flush()

        time.sleep(3)
        telemetry.stop()
        test_rows = telemetry.preload_samples[idle_sample_count:]
        valid_memory = [row for row in test_rows if row.get("mem_used_kib") is not None]
        idle_memory = [row["mem_used_kib"] for row in telemetry.preload_samples[:idle_sample_count] if row.get("mem_used_kib") is not None]
        total = len(rows)
        succeeded = sum(row["failure_class"] is None for row in rows)
        peak_mem = max((row["mem_used_kib"] for row in valid_memory), default=None)
        summary = {
            "run_id": run_id,
            "status": "complete" if succeeded == attempts else "completed_with_failures",
            "variant": args.variant,
            "mode": args.mode,
            "started_utc": run_started_utc,
            "model_load_ms": load_ms,
            "warmup_count": min(warmups, len(dev)),
            "attempts": attempts,
            "completed_predictions": succeeded,
            "accuracy_denominator": total,
            "target_hits": hits,
            "target_hit_rate": hits / total if total else None,
            "completion_rate": succeeded / total if total else 0,
            "failed_case_ids": [row["case_id"] for row in rows if row["failure_class"] is not None],
            "model_latency_ms": {
                "median": statistics.median(successful_model_ms) if successful_model_ms else None,
                "p95_nearest_rank": percentile(successful_model_ms, 0.95),
                "note": "Percentiles include completed predictions only; completion rate and failures are reported separately.",
            },
            "request_latency_ms": {
                "median": statistics.median(successful_request_ms) if successful_request_ms else None,
                "p95_nearest_rank": percentile(successful_request_ms, 0.95),
            },
            "memory": {
                "sampling_interval_ms": telemetry.sample_ms,
                "idle_sample_count": idle_sample_count,
                "run_sample_count": len(valid_memory),
                "idle_median_used_kib": statistics.median(idle_memory) if idle_memory else None,
                "peak_system_used_kib": peak_mem,
                "peak_above_idle_kib": peak_mem - statistics.median(idle_memory) if peak_mem is not None and idle_memory else None,
                "minimum_available_kib": min((row["mem_available_kib"] for row in valid_memory), default=None),
                "swap_free_before_kib": telemetry.preload_samples[0].get("swap_free_kib") if telemetry.preload_samples else None,
                "swap_free_after_kib": telemetry.preload_samples[-1].get("swap_free_kib") if telemetry.preload_samples else None,
            },
            "torch_cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch is not None and model.device.startswith("cuda") else None,
            "packed_module_evidence": packed_module_evidence(model),
            "run_directory": str(output),
        }
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2))
        return 0 if succeeded == total and (args.mode != "latency" or len(selected) * repetitions == total) else 1
    except Exception as exc:
        print(f"benchmark setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
