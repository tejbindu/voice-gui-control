"""Score Phase 2 students and compute paired screen-family bootstrap intervals."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import random
import statistics
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from voice_control.bench import Telemetry, load_manifest as load_phase1_manifest, percentile, utc_now, write_json
from student_models.build_data import read_jsonl, validate_manifest
from student_models.students import load_student


def _select(rows: list[dict[str, Any]], mode: str, seed: int, repeats: int) -> list[dict[str, Any]]:
    if mode == "phase1-locked":
        selected = [row for row in rows if row["split"] == "test"]
        counts = {app: sum(row["app"] == app for row in selected) for app in {row["app"] for row in selected}}
        if len(selected) != 48 or len(counts) != 4 or set(counts.values()) != {12}:
            raise ValueError(f"Phase 1 locked set must contain 12 cases per app; got {counts}")
        return sorted(selected, key=lambda row: row["case_id"])
    if mode == "phase1-development":
        selected = [row for row in rows if row["split"] == "development"]
        counts = {app: sum(row["app"] == app for row in selected) for app in {row["app"] for row in selected}}
        if len(selected) != 32 or len(counts) != 4 or set(counts.values()) != {8}:
            raise ValueError(f"Phase 1 development set must contain 8 cases per app; got {counts}")
        return sorted(selected, key=lambda row: row["case_id"])
    if mode == "real-app":
        selected = [row for row in rows if row["split"] == "real_app_test"]
        counts = {app: sum(row["app"] == app for row in selected) for app in {row["app"] for row in selected}}
        if len(selected) != 48 or len(counts) != 4 or set(counts.values()) != {12}:
            raise ValueError(f"Real-app replay must contain 12 cases per app; got {counts}")
        return sorted(selected, key=lambda row: row["case_id"])
    if mode == "osatlas-validation":
        selected = [row for row in rows if row["split"] == "validation"]
        if len(selected) != 120:
            raise ValueError(f"OS-Atlas validation replay must contain 120 cases; got {len(selected)}")
        return sorted(selected, key=lambda row: row["case_id"])
    if mode == "latency":
        development = [row for row in rows if row["split"] == "development"]
        selected = []
        for app in sorted({row["app"] for row in development}):
            selected.extend(sorted((row for row in development if row["app"] == app), key=lambda row: row["case_id"])[:3])
        if len(selected) != 12:
            raise ValueError(f"Latency replay requires three development cases per app; selected {len(selected)}")
        random.Random(seed).shuffle(selected)
        return selected * repeats
    raise ValueError(f"Unsupported evaluation mode: {mode}")


def _contains_point(point_px: tuple[float, float], boxes: list[list[float]]) -> bool:
    x, y = point_px
    return any(x1 <= x < x2 and y1 <= y < y2 for x1, y1, x2, y2 in boxes)


def _distance(point_px: tuple[float, float], boxes: list[list[float]]) -> float:
    x, y = point_px
    return min(math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2)) for x1, y1, x2, y2 in boxes)


def _slice_tags(row: dict[str, Any]) -> list[str]:
    tags = set(row.get("slice_tags", []))
    if any(min(float(box[2]) - float(box[0]), float(box[3]) - float(box[1])) < 24 for box in row["valid_boxes"]):
        tags.add("small_icon")
    return sorted(tags)


def evaluate(config_path: Path, variant: str, manifest_path: Path, mode: str, warmups: int | None = None, repeats: int | None = None) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    candidates = {row["name"]: row for row in config["candidates"]}
    if variant not in candidates:
        raise ValueError(f"Unknown candidate {variant!r}; available candidates: {', '.join(candidates)}")
    candidate = candidates[variant]
    if mode in ("phase1-locked", "phase1-development", "latency"):
        manifest_rows = load_phase1_manifest(manifest_path, Path.cwd().resolve())
    else:
        manifest_rows = read_jsonl(manifest_path)
        validate_manifest(manifest_rows, Path.cwd().resolve(), require_files=True)
        for row in manifest_rows:
            row["_resolved_image"] = (Path.cwd() / row["image_path"]).resolve()
    repeats = repeats or 10
    selected = _select(manifest_rows, mode, int(config["seed"]), repeats)
    if mode == "latency":
        warmups = 10 if warmups is None else warmups
    else:
        warmups = 0 if warmups is None else warmups
    teacher = config["teacher"]
    if candidate.get("family") == "compact":
        model_config = {**config["compact_student"], **candidate, "family": "compact"}
    else:
        model_config = {**teacher, **candidate}
        model_config["gui_actor_source"] = {"repository": "https://github.com/microsoft/GUI-Actor.git", "revision": teacher["source_revision"], "checkout_path": "~/phase1/upstream/GUI-Actor"}
        model_config["cache_dir"] = str(Path(config.get("cache_root", "~/phase1/model-cache")).expanduser())
        model_config["quantization"] = "nf4" if candidate.get("precision") == "nf4" else "none"
    output_root = Path(config.get("run_root", "runs/phase2"))
    run_dir = output_root / f"eval-{variant}-{mode}-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    telemetry = Telemetry(run_dir)
    telemetry.start()
    time.sleep(30)
    idle_count = len(telemetry.preload_samples)
    load_started = time.perf_counter()
    try:
        model = load_student(model_config, variant)
    except Exception:
        telemetry.stop()
        raise
    load_ms = (time.perf_counter() - load_started) * 1000
    try:
        for row in selected[:warmups]:
            with Image.open(row["_resolved_image"]) as image_file:
                model.predict(ImageOps.exif_transpose(image_file).convert("RGB"), row["command"])
    except Exception:
        telemetry.stop()
        raise
    results = []
    for row in selected:
        started = time.perf_counter()
        try:
            with Image.open(row["_resolved_image"]) as image_file:
                image = ImageOps.exif_transpose(image_file).convert("RGB")
            prediction = model.predict(image, row["command"])
            x, y = float(prediction["x"]), float(prediction["y"])
            if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < 1 and 0 <= y < 1):
                raise ValueError(f"Invalid normalized coordinates {(x, y)}")
            point_px = (x * int(row["width"]), y * int(row["height"]))
            hit = _contains_point(point_px, row["valid_boxes"])
            result = {"case_id": row["case_id"], "screen_family": row["screen_family"], "app": row["app"], "split": row["split"], "slice_tags": _slice_tags(row), "status": "completed", "hit": hit, "prediction": [x, y], "prediction_pixel": list(point_px), "nearest_box_distance_px": 0.0 if hit else _distance(point_px, row["valid_boxes"]), "patch_grid": prediction.get("patch_grid"), "timings_ms": prediction.get("timings_ms")}
        except Exception as exc:
            result = {"case_id": row["case_id"], "screen_family": row["screen_family"], "app": row["app"], "split": row["split"], "slice_tags": _slice_tags(row), "status": "failed", "hit": False, "failure_type": type(exc).__name__, "failure": str(exc), "nearest_box_distance_px": None}
        result["wall_ms"] = (time.perf_counter() - started) * 1000
        results.append(result)
    telemetry.stop()
    durations = [row["wall_ms"] for row in results]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        groups.setdefault(row["app"], []).append(row)
    per_app = {app: {"hits": sum(item["hit"] for item in app_rows), "attempts": len(app_rows)} for app, app_rows in groups.items()}
    tags = sorted({tag for row in results for tag in row["slice_tags"]})
    per_slice = {tag: {"hits": sum(row["hit"] and tag in row["slice_tags"] for row in results), "attempts": sum(tag in row["slice_tags"] for row in results)} for tag in tags}
    samples = telemetry.preload_samples
    active = samples[idle_count:]
    idle = samples[:idle_count]
    peak = max((row["mem_used_kib"] for row in active if "mem_used_kib" in row), default=None)
    baseline = statistics.median(row["mem_used_kib"] for row in idle if "mem_used_kib" in row) if idle else None
    summary = {"created_at": utc_now(), "candidate": candidate, "mode": mode, "model_load_ms": load_ms, "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(), "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "loaded_pointer_head_checkpoint": getattr(model, "pointer_head_checkpoint", None), "loaded_pointer_head_checkpoint_sha256": getattr(model, "pointer_head_checkpoint_sha256", None), "loaded_vision_adaptation_checkpoint": getattr(model, "vision_adaptation_checkpoint", None), "loaded_vision_adaptation_checkpoint_sha256": getattr(model, "vision_adaptation_checkpoint_sha256", None), "attempts": len(results), "completed": sum(row["status"] == "completed" for row in results), "hits": sum(row["hit"] for row in results), "hit_rate": sum(row["hit"] for row in results) / len(results), "per_app": per_app, "per_slice": per_slice, "latency_ms": {"median": statistics.median(durations), "p95": percentile(durations, 0.95), "denominator": len(durations)}, "memory": {"idle_adjusted_peak_kib": peak - baseline if peak is not None and baseline is not None else None, "minimum_available_kib": min((row["mem_available_kib"] for row in active if "mem_available_kib" in row), default=None), "swap_free_delta_kib": (active[-1]["swap_free_kib"] - idle[-1]["swap_free_kib"]) if active and idle else None}, "run_dir": str(run_dir)}
    write_json(run_dir / "summary.json", summary)
    (run_dir / "requests.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in results))
    return summary


def paired_bootstrap(first_path: Path, second_path: Path, seed: int = 690, replicates: int = 2000) -> dict[str, Any]:
    first = {row["case_id"]: row for row in read_jsonl(first_path)}
    second = {row["case_id"]: row for row in read_jsonl(second_path)}
    common = sorted(set(first) & set(second))
    if not common or set(first) != set(second):
        raise ValueError("Paired comparison requires exactly matching case IDs")
    families: dict[str, list[str]] = {}
    for case_id in common:
        family = first[case_id]["screen_family"]
        if family != second[case_id]["screen_family"]:
            raise ValueError(f"Screen family mismatch for {case_id}")
        families.setdefault(family, []).append(case_id)
    wins = sum(bool(second[c]["hit"]) and not bool(first[c]["hit"]) for c in common)
    losses = sum(bool(first[c]["hit"]) and not bool(second[c]["hit"]) for c in common)
    observed = sum(bool(second[c]["hit"]) - bool(first[c]["hit"]) for c in common) / len(common)
    names = list(families)
    rng = random.Random(seed)
    differences = []
    for _ in range(replicates):
        draw = [rng.choice(names) for _ in names]
        ids = [case_id for family in draw for case_id in families[family]]
        differences.append(sum(bool(second[c]["hit"]) - bool(first[c]["hit"]) for c in ids) / len(ids))
    differences.sort()
    lower = differences[max(0, math.floor(0.025 * replicates))]
    upper = differences[min(replicates - 1, math.ceil(0.975 * replicates) - 1)]
    return {"first": str(first_path), "second": str(second_path), "paired_cases": len(common), "families": len(families), "hit_rate_difference": observed, "wins": wins, "losses": losses, "ties": len(common) - wins - losses, "confidence_level": 0.95, "confidence_interval": [lower, upper], "bootstrap_replicates": replicates, "seed": seed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/student_models.json"))
    parser.add_argument("--variant")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--mode", choices=("phase1-development", "phase1-locked", "real-app", "osatlas-validation", "latency"))
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(paired_bootstrap(*args.compare, replicates=args.bootstrap_replicates), indent=2))
        return 0
    if not args.variant or not args.manifest or not args.mode:
        parser.error("--variant, --manifest, and --mode are required unless --compare is used")
    print(json.dumps(evaluate(args.config, args.variant, args.manifest, args.mode, args.warmups, args.repeats), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
