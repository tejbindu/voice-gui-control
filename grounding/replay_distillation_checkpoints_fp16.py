#!/usr/bin/env python3
"""Replay the three selected 40% checkpoints with explicit FP16 inference weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from voice_control.bench import write_json
from student_models.build_data import read_jsonl, validate_manifest
from grounding.train_token_spatial_distillation import (
    CHECKPOINT_REVISION,
    KEEP_GROUPS,
    SOURCE_REVISION,
    inside,
    image_for,
    prepare_image,
    sha256,
)
from grounding.token_pruning_forward import Trial, fast_select


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, run = args.root.resolve(), args.run.resolve()
    manifest = args.manifest.resolve()
    rows = read_jsonl(manifest)
    validate_manifest(rows, root, require_files=True)
    validation = sorted((row for row in rows if row["split"] == "validation"),
                        key=lambda row: row["case_id"])
    if len(validation) != 120 or sha256(manifest) != "e6f36778252ea1ec92fa59f4683913e31c91f35c3581013ab9d2d13e41625c95":
        raise ValueError("FP16 replay requires the exact approved 120-row OS-Atlas validation split")
    teacher_cache = {item["case_id"]: item for item in
                     (json.loads(line) for line in (run / "teacher-cache.jsonl").read_text().splitlines())}
    training_predictions = {item["case_id"]: item for item in
                           (json.loads(line) for line in (run / "per-case-validation.jsonl").read_text().splitlines())}
    validation_ids = {row["case_id"] for row in validation}
    if not validation_ids <= set(teacher_cache) or set(training_predictions) != validation_ids:
        raise ValueError("Teacher cache or saved arm predictions do not cover exactly the validation rows")
    config = json.loads(args.config.read_text())
    if config["revision"] != CHECKPOINT_REVISION or config["source_revision"] != SOURCE_REVISION:
        raise ValueError("Base checkpoint/source revisions do not match the approved model pair")
    trial = Trial(config, keep_count=KEEP_GROUPS)
    if trial.adapter.revision != CHECKPOINT_REVISION or trial.adapter.source_revision != SOURCE_REVISION:
        raise ValueError("Loaded model/source revisions do not match the approved model pair")
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(repo_id=config["id"], revision=config["revision"],
                                      cache_dir=config.get("cache_dir"), local_files_only=True))
    weight_sha = sha256(snapshot / "model.safetensors")
    config_sha = sha256(snapshot / "config.json")
    if weight_sha != "63c798ba4fe73c9a92c4d15fa58ca9739774d83bfcd7911d5d2c58310fbd9146" or config_sha != "9257be0c7c2905e7c073f1e488815f4d707535db8ab3c5f5b38c6e790a0b2da4":
        raise ValueError("Pinned base checkpoint byte identity failed during FP16 replay")

    reference_summary = json.loads((run / "summary.json").read_text())
    output_rows: list[dict[str, Any]] = []
    arm_summaries: dict[str, Any] = {}
    arms = ("labels-only", "teacher-point", "teacher-point-spatial")
    for arm in arms:
        checkpoint_path = run / arm / "best.pt"
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if (saved.get("format") != "phase3-40pct-native-token-distillation-v1"
                or saved.get("condition") != arm or saved.get("budget") != "40%"
                or saved.get("seed") != 690 or saved.get("trainable_scope") != "final_retained_vision_block+native_pointer_head"):
            raise ValueError(f"Selected checkpoint metadata mismatch for {arm}")
        vision_block = trial.model.visual.blocks[-1]
        pointer_head = trial.model.multi_patch_pointer_head
        if any(p.dtype != torch.float16 for p in vision_block.parameters()) or any(p.dtype != torch.float16 for p in pointer_head.parameters()):
            raise RuntimeError("Base deployment model must be FP16 before loading selected trainable weights")
        # load_state_dict copies FP32 optimizer-selected values into the FP16
        # deployment modules, making this the explicit checkpoint cast replay.
        vision_block.load_state_dict(saved["vision_block"], strict=True)
        pointer_head.load_state_dict(saved["pointer_head"], strict=True)
        if any(p.dtype != torch.float16 for p in vision_block.parameters()) or any(p.dtype != torch.float16 for p in pointer_head.parameters()):
            raise RuntimeError("Trainable module cast did not preserve FP16 deployment dtype")
        if not all(torch.isfinite(p).all() for p in list(vision_block.parameters()) + list(pointer_head.parameters())):
            raise RuntimeError(f"Non-finite FP16-cast parameters in {arm}")

        hits = 0
        max_abs_x = max_abs_y = max_pixel_distance = 0.0
        point_changes = 0
        rows_for_arm = []
        for index, row in enumerate(validation, 1):
            image = prepare_image(image_for(root, row))
            expected_ids = teacher_cache[row["case_id"]]["student_original_ids"]
            selected, _ = fast_select(image, KEEP_GROUPS)
            if selected != expected_ids:
                raise ValueError(f"40% selector IDs differ during FP16 replay for {row['case_id']}")
            # This is the deployment compact inference path: explicit FP16
            # module weights, same 40% IDs, and the native region decoder.
            with torch.inference_mode():
                prediction = trial._forward(image, row["command"], selected)
            point = (float(prediction["point"][0]), float(prediction["point"][1]))
            if not all(math.isfinite(value) and 0 <= value < 1 for value in point):
                raise RuntimeError(f"Invalid FP16 inference point for {row['case_id']}: {point}")
            saved_point = training_predictions[row["case_id"]]["arms"][arm]["point"]
            dx, dy = abs(point[0] - saved_point[0]), abs(point[1] - saved_point[1])
            max_abs_x, max_abs_y = max(max_abs_x, dx), max(max_abs_y, dy)
            max_pixel_distance = max(max_pixel_distance, math.hypot(dx * row["width"], dy * row["height"]))
            point_changes += int(point != tuple(saved_point))
            hit = inside(point, row)
            hits += int(hit)
            rows_for_arm.append({"point_fp16_inference": list(point), "point_training_autocast": saved_point,
                                 "correct_fp16_inference": hit,
                                 "correct_training_autocast": training_predictions[row["case_id"]]["arms"][arm]["correct"],
                                 "point_changed": point != tuple(saved_point),
                                 "max_axis_delta_normalized": max(dx, dy)})
            if index == 1 or index % 40 == 0 or index == len(validation):
                print(f"{arm} fp16 replay {index}/{len(validation)}", flush=True)
        best_training_hits = int(reference_summary["conditions"][arm]["best_validation_hits"])
        if hits != sum(item["correct_fp16_inference"] for item in rows_for_arm):
            raise AssertionError("FP16 hit aggregation inconsistency")
        arm_summary = {
            "checkpoint_sha256": sha256(checkpoint_path),
            "fp32_checkpoint_weights_loaded_into_fp16_modules": True,
            "inference_path": "Trial._forward(selected=online fast_select IDs), FP16 model weights, native GUI-Actor decoder",
            "validation_hits_fp16_inference": hits,
            "validation_hits_training_autocast": best_training_hits,
            "hit_delta_fp16_minus_training_autocast": hits - best_training_hits,
            "point_changed_rows": point_changes,
            "max_abs_x_delta_normalized": max_abs_x,
            "max_abs_y_delta_normalized": max_abs_y,
            "max_pixel_distance": max_pixel_distance,
            "per_case_prediction_sha256": hashlib.sha256(json.dumps(
                [tuple(item["point_fp16_inference"]) for item in rows_for_arm], separators=(",", ":")).encode()).hexdigest(),
        }
        arm_summaries[arm] = arm_summary
        for row, result in zip(validation, rows_for_arm):
            output_rows.append({"case_id": row["case_id"], "arm": arm, **result})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    per_case_path = args.output.with_name("fp16-replay-per-case.jsonl")
    per_case_path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in output_rows))
    result = {
        "status": "complete",
        "validation_rows": len(validation),
        "checkpoint_selection": "same three selected best checkpoints from seed 690; no training performed",
        "base_model": {"checkpoint_revision": CHECKPOINT_REVISION, "source_revision": SOURCE_REVISION,
                       "weight_sha256": weight_sha, "config_sha256": config_sha},
        "input_manifest_sha256": sha256(manifest),
        "teacher_cache_sha256": sha256(run / "teacher-cache.jsonl"),
        "per_case_output": str(per_case_path),
        "arms": arm_summaries,
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
