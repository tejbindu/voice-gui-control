"""Cache frozen GUI-Actor hidden states for its native multi-patch pointer head."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

from voice_control.models import _prepare_gui_actor_source
from student_models.build_data import read_jsonl, validate_manifest
from student_models.geometry import align_grid_probabilities, probabilities_from_scores
from student_models.students import GUIActorStudent
from student_models.train import patch_target_distribution


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _case_file(output: Path, case_id: str) -> Path:
    return output / "features" / f"{hashlib.sha256(case_id.encode()).hexdigest()[:24]}.pt"


def _inside(point: list[float], boxes: list[list[float]], width: int, height: int) -> bool:
    x, y = point[0] * width, point[1] * height
    return any(x1 <= x < x2 and y1 <= y < y2 for x1, y1, x2, y2 in boxes)


def _teacher_inputs(
    config: dict[str, Any], manifest_path: Path, manifest_sha: str, teacher_cache_path: Path,
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    teacher = config["teacher"]
    preprocessing = {
        "max_input_resolution": teacher["input_resolution"],
        "resize": "aspect_preserving_thumbnail",
        "resampling": "lanczos",
    }
    expected_source = hashlib.sha256(json.dumps({
        "model": teacher["id"], "revision": teacher["revision"],
        "source_revision": teacher["source_revision"], "manifest_sha256": manifest_sha,
        "preprocessing": preprocessing,
    }, sort_keys=True).encode()).hexdigest()
    records = read_jsonl(teacher_cache_path)
    by_id = {row["case_id"]: row for row in records}
    manifest_by_id = {row["case_id"]: row for row in rows}
    if len(by_id) != len(records) or set(by_id) != set(manifest_by_id):
        raise ValueError("Teacher cache case IDs do not exactly match the training manifest")
    for case_id, target in by_id.items():
        source = manifest_by_id[case_id]
        if target.get("cache_source_hash") != expected_source:
            raise ValueError(f"Teacher cache source hash mismatch at {case_id}")
        if target.get("manifest_sha256") != manifest_sha or target.get("image_sha256") != source["sha256"]:
            raise ValueError(f"Teacher cache manifest/image hash mismatch at {case_id}")
        if (target.get("teacher_id"), target.get("teacher_revision")) != (teacher["id"], teacher["revision"]):
            raise ValueError(f"Teacher identity mismatch at {case_id}")
        if target.get("scores_kind") != "probabilities":
            raise ValueError(f"Teacher score kind is not declared as probabilities at {case_id}")
    return by_id


def _decoder_and_model_config(config: dict[str, Any], candidate: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    teacher = config["teacher"]
    model_config = {**teacher, **candidate}
    model_config["gui_actor_source"] = {
        "repository": "https://github.com/microsoft/GUI-Actor.git",
        "revision": teacher["source_revision"],
        "checkout_path": "~/phase1/upstream/GUI-Actor",
    }
    model_config["cache_dir"] = str(Path(config.get("cache_root", "~/phase1/model-cache")).expanduser())
    model_config["quantization"] = "none"
    actual = _prepare_gui_actor_source(model_config["gui_actor_source"])
    if actual != teacher["source_revision"]:
        raise RuntimeError(f"GUI-Actor source revision {actual} does not match pinned {teacher['source_revision']}")
    return model_config, importlib.import_module("gui_actor.inference")


def cache(
    config_path: Path, candidate_name: str, manifest_path: Path, teacher_cache_path: Path,
    output_dir: Path, root: Path, split: str, parity_cases: int = 8,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    candidates = {item["name"]: item for item in config["candidates"]}
    if candidate_name not in candidates:
        raise ValueError(f"Unknown candidate {candidate_name!r}; available: {', '.join(candidates)}")
    candidate = candidates[candidate_name]
    if candidate.get("family") != "gui_actor" or not candidate.get("checkpoint_dir"):
        raise ValueError("Native pointer features require a pruned GUI-Actor checkpoint")
    rows = read_jsonl(manifest_path)
    manifest_check = validate_manifest(rows, root, require_files=True)
    manifest_sha = _sha256(manifest_path)
    targets = _teacher_inputs(config, manifest_path, manifest_sha, teacher_cache_path, rows)
    selected = sorted((row for row in rows if row["split"] == split), key=lambda row: row["case_id"])
    expected_counts = {"train": 600, "validation": 120}
    if split not in expected_counts or len(selected) != expected_counts[split]:
        raise ValueError(f"Expected a {split!r} split with {expected_counts.get(split)} rows; got {len(selected)}")

    checkpoint_dir = Path(candidate["checkpoint_dir"]).expanduser().resolve()
    pruning_path = checkpoint_dir / "phase2-pruning.json"
    if not pruning_path.is_file():
        raise FileNotFoundError(f"Pruned checkpoint provenance is missing: {pruning_path}")
    pruning_sha = _sha256(pruning_path)
    identity = {
        "candidate": candidate_name,
        "checkpoint_dir": str(checkpoint_dir),
        "pruning_metadata_sha256": pruning_sha,
        "source_weight_sha256": json.loads(pruning_path.read_text())["source_weight_sha256"],
        "teacher_revision": config["teacher"]["revision"],
        "source_revision": config["teacher"]["source_revision"],
        "manifest_sha256": manifest_sha,
        "teacher_cache_sha256": _sha256(teacher_cache_path),
        "max_input_resolution": config["teacher"]["input_resolution"],
        "input_preprocessing": "aspect_preserving_thumbnail_lanczos",
        "feature_dtype": "float16",
        "splits": ["train", "validation"],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text())
        if old.get("identity") != identity:
            raise ValueError(f"Feature cache {output_dir} belongs to different model/data; use another output directory")
        completed = set(old.get("completed_case_ids", []))
        parity = old.get("parity", [])
    else:
        completed, parity = set(), []
        metadata_path.write_text(json.dumps({"identity": identity, "completed_case_ids": [], "parity": []}, indent=2) + "\n")

    missing = [row for row in selected if row["case_id"] not in completed]
    if missing:
        checkpoint_weight_bytes = sum(p.stat().st_size for p in checkpoint_dir.glob("*.safetensors"))
        free_bytes = shutil.disk_usage(output_dir).free
        hidden_size = int(json.loads((checkpoint_dir / "config.json").read_text()).get("hidden_size", 1536))
        estimated = sum(1196 * hidden_size * 2 * 1.15 for _ in missing)
        if free_bytes < estimated + 2 * 1024**3:
            raise OSError(f"Insufficient free disk for pointer features: need about {estimated / 1024**3:.2f} GiB plus 2 GiB; have {free_bytes / 1024**3:.2f} GiB")
        print(f"Feature output has {free_bytes / 1024**3:.1f} GiB free; checkpoint payload is {checkpoint_weight_bytes / 1024**3:.2f} GiB", flush=True)

    model_config, upstream = _decoder_and_model_config(config, candidate)
    student = GUIActorStudent(model_config, candidate_name)
    torch_model = student.adapter.model
    head = torch_model.multi_patch_pointer_head
    head.eval()
    if student.adapter.device != "cuda:0":
        raise RuntimeError("Native GUI-Actor pointer feature extraction requires CUDA")
    base_head_path = output_dir / "initial-pointer-head.pt"
    if base_head_path.exists():
        saved = torch.load(base_head_path, map_location="cpu", weights_only=False)
        if saved.get("pruning_metadata_sha256") != pruning_sha:
            raise ValueError("Saved initial pointer head does not match the pruned checkpoint")
    else:
        _atomic_torch_save({
            "state_dict": {key: value.detach().cpu() for key, value in head.state_dict().items()},
            "pruning_metadata_sha256": pruning_sha,
            "dtype": str(next(head.parameters()).dtype),
        }, base_head_path)

    captured: list[tuple[torch.Tensor, torch.Tensor]] = []
    capture_enabled = True

    def capture_inputs(_module: Any, inputs: tuple[Any, ...]) -> None:
        if capture_enabled:
            if len(inputs) < 2:
                raise RuntimeError("Native pointer head did not receive encoder and decoder hidden states")
            captured.append((inputs[0].detach().to(dtype=torch.float16).cpu(), inputs[1].detach().to(dtype=torch.float16).cpu()))

    hook = head.register_forward_pre_hook(capture_inputs)
    parity_ids = {row["case_id"] for row in sorted((r for r in rows if r["split"] == "validation"), key=lambda r: r["case_id"])[:parity_cases]}
    prediction_records: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for index, row in enumerate(selected, 1):
                feature_path = _case_file(output_dir, row["case_id"])
                if row["case_id"] in completed:
                    item = torch.load(feature_path, map_location="cpu", weights_only=False)
                    if item.get("case_id") != row["case_id"] or item.get("image_sha256") != row["sha256"] or item.get("split") != row["split"]:
                        raise ValueError(f"Resumed feature shard does not match manifest at {row['case_id']}")
                    prediction_records.append(item["prediction_record"])
                    continue
                image_path = (root / row["image_path"]).resolve()
                with Image.open(image_path) as stream:
                    image = ImageOps.exif_transpose(stream).convert("RGB")
                source_size = image.size
                image.thumbnail((int(config["teacher"]["input_resolution"]["width"]), int(config["teacher"]["input_resolution"]["height"])), Image.Resampling.LANCZOS)
                target = targets[row["case_id"]]
                transform = target["transform"]
                if (transform.get("source_width"), transform.get("source_height")) != source_size:
                    raise ValueError(f"Teacher source transform does not match image dimensions at {row['case_id']}")
                if (transform.get("teacher_input_width"), transform.get("teacher_input_height")) != image.size:
                    raise ValueError(f"Teacher preprocessing dimensions do not match current thumbnail at {row['case_id']}")
                captured.clear()
                result = student.adapter.predict(image, row["command"])
                if len(captured) != 1:
                    raise RuntimeError(f"Expected one native pointer-head call at {row['case_id']}; observed {len(captured)}")
                visual, query = captured[0]
                grid = result.get("patch_grid")
                if not grid or len(result.get("patch_scores") or []) != grid["width"] * grid["height"]:
                    raise RuntimeError(f"Incomplete native pointer grid at {row['case_id']}")
                if visual.shape[0] != grid["width"] * grid["height"] or query.shape[0] != 1:
                    raise RuntimeError(f"Captured pointer features have incompatible shapes at {row['case_id']}: {visual.shape}, {query.shape}, {grid}")
                teacher_grid = torch.tensor(target["grid_probabilities"], dtype=torch.float32).reshape(target["grid"]["height"], target["grid"]["width"])
                student_grid_shape = (int(grid["height"]), int(grid["width"]))
                teacher_probabilities = probabilities_from_scores(teacher_grid, target["scores_kind"])
                if tuple(teacher_probabilities.shape) == student_grid_shape:
                    aligned = teacher_probabilities / teacher_probabilities.sum()
                else:
                    aligned = align_grid_probabilities(teacher_probabilities, *student_grid_shape)
                input_transform = {
                    "source_width": source_size[0], "source_height": source_size[1],
                    "student_input_width": image.width, "student_input_height": image.height,
                }
                if (transform["teacher_input_width"], transform["teacher_input_height"]) != (image.width, image.height):
                    raise ValueError(f"Teacher/student spatial transforms differ at {row['case_id']}: {transform}, {input_transform}")
                prediction_point = [float(result["x"]), float(result["y"])]
                prediction_record = {
                    "case_id": row["case_id"], "screen_family": row["screen_family"],
                    "split": row["split"], "slice_tags": row.get("slice_tags", []),
                    "status": "completed", "hit": _inside(prediction_point, row["valid_boxes"], int(row["width"]), int(row["height"])),
                    "prediction": prediction_point, "grid": grid, "patch_score_count": len(result["patch_scores"]),
                    "input_size": {"width": image.width, "height": image.height},
                }
                item = {
                    "case_id": row["case_id"], "image_sha256": row["sha256"], "split": split,
                    "visual": visual.contiguous(), "query": query.contiguous(),
                    "label_distribution": patch_target_distribution(row["valid_boxes"], int(row["width"]), int(row["height"]), grid["width"], grid["height"]),
                    "teacher_probabilities": aligned.flatten().contiguous(),
                    "teacher_point": torch.tensor(target["point"], dtype=torch.float32),
                    "teacher_eligible": _inside(target["point"], row["valid_boxes"], int(row["width"]), int(row["height"])),
                    "grid_width": int(grid["width"]), "grid_height": int(grid["height"]),
                    "input_transform": input_transform, "prediction_record": prediction_record,
                }
                _atomic_torch_save(item, feature_path)
                completed.add(row["case_id"])

                if row["case_id"] in parity_ids:
                    capture_enabled = False
                    try:
                        with torch.inference_mode():
                            replay_scores, _ = head(
                                visual.to(student.adapter.device, dtype=next(head.parameters()).dtype),
                                query.to(student.adapter.device, dtype=next(head.parameters()).dtype),
                            )
                        replay = replay_scores.detach().float().cpu().reshape(-1)
                    finally:
                        capture_enabled = True
                    native = torch.tensor(result["patch_scores"], dtype=torch.float32).reshape(-1)
                    max_abs = float((replay - native).abs().max())
                    direct_point = upstream.get_prediction_region_point(
                        replay.reshape(1, -1).to(student.adapter.device), grid["width"], grid["height"],
                        return_all_regions=True, rect_center=False,
                    )[1][0]
                    dx = abs(float(direct_point[0]) - prediction_point[0]) * int(row["width"])
                    dy = abs(float(direct_point[1]) - prediction_point[1]) * int(row["height"])
                    entry = {"case_id": row["case_id"], "max_abs_score_error": max_abs, "max_axis_delta_px": max(dx, dy), "passed": max_abs <= 1e-3 and max(dx, dy) <= 1.0}
                    parity.append(entry)
                    if not entry["passed"]:
                        raise RuntimeError(f"Cached-feature pointer parity failed at {row['case_id']}: {entry}")
                prediction_records.append(prediction_record)
                metadata_path.write_text(json.dumps({"identity": identity, "completed_case_ids": sorted(completed), "parity": parity}, indent=2) + "\n")
                if index == 1 or index % 20 == 0 or index == len(selected):
                    print(f"Cached {index}/{len(selected)} {split} rows for {candidate_name}; click hits={sum(r['hit'] for r in prediction_records)}", flush=True)
    finally:
        hook.remove()

    if split == "validation" and len(parity) < parity_cases:
        raise RuntimeError(f"Only {len(parity)} parity rows completed; need {parity_cases}")
    if any(not item["passed"] for item in parity):
        raise RuntimeError("At least one cached-feature parity check failed")
    prediction_path = output_dir / f"{split}-predictions.jsonl"
    prediction_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in prediction_records))
    summary = {
        "candidate": candidate_name, "split": split, "attempts": len(prediction_records),
        "completed": sum(row["status"] == "completed" for row in prediction_records),
        "hits": sum(bool(row["hit"]) for row in prediction_records),
        "accuracy": sum(bool(row["hit"]) for row in prediction_records) / len(prediction_records),
        "manifest_sha256": manifest_sha, "teacher_cache_sha256": identity["teacher_cache_sha256"],
        "checkpoint_pruning_metadata_sha256": pruning_sha,
        "feature_dtype": "float16", "parity": parity,
        "predictions": str(prediction_path), "feature_cache": str(output_dir),
        "manifest_validation": manifest_check,
    }
    (output_dir / f"{split}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    metadata_path.write_text(json.dumps({"identity": identity, "completed_case_ids": sorted(completed), "parity": parity}, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase2-pruned-accuracy-recovery.json"))
    parser.add_argument("--variant", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("fixtures/phase2/training-manifest.jsonl"))
    parser.add_argument("--teacher-cache", type=Path, default=Path("runs/phase2/teacher-targets-1280x720.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--parity-cases", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(cache(args.config, args.variant, args.manifest, args.teacher_cache, args.output_dir, args.root.resolve(), args.split, args.parity_cases), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
