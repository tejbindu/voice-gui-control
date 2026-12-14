"""Matched 40% pre-encoder GUI-Actor spatial-distillation pilot."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

from voice_control.bench import write_json
from student_models.build_data import read_jsonl, validate_manifest
from student_models.train import patch_target_distribution
from grounding.spatial_distillation import (
    preflight_backward,
    prediction_digest,
    support_aware_losses,
    summarize_support,
)
from grounding.token_pruning_forward import AUDIT, Trial, fast_select

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_REVISION = "8f87b366d004425a9823502553e2097c71116ece"
SOURCE_REVISION = "23f27214d5043bc79dce3523af030364aadc4a0e"
KEEP_GROUPS = 478  # 40% of the 1,196 native 46x26 merge groups.
SEED = 690
PILOT_TRAIN_ROWS = 160  # Deterministic subset keeps this one-seed screen bounded.


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inside(point: tuple[float, float] | list[float], row: dict[str, Any]) -> bool:
    x, y = float(point[0]) * row["width"], float(point[1]) * row["height"]
    return any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in row["valid_boxes"])


def decode_sparse(probabilities: torch.Tensor, ids: list[int], trial: Trial) -> tuple[float, float]:
    dense = torch.full((1, 46 * 26), -torch.inf, dtype=torch.float32)
    dense[0, torch.as_tensor(ids, dtype=torch.long)] = probabilities.detach().float().cpu()
    point, _, _, _ = trial.upstream.get_prediction_region_point(
        dense, 46, 26, return_all_regions=True, rect_center=False,
    )
    if point is None or len(point) < 2:
        raise RuntimeError("Pinned GUI-Actor decoder returned no compact point")
    return float(point[0]), float(point[1])


def image_for(root: Path, row: dict[str, Any]) -> Image.Image:
    path = (root / row["image_path"]).resolve()
    if sha256(path) != row["sha256"]:
        raise ValueError(f"Image SHA-256 differs from the approved manifest for {row['case_id']}")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return image


def prepare_image(image: Image.Image) -> Image.Image:
    """Apply the pinned GUI-Actor aspect-preserving Lanczos 1280x720 cap."""
    prepared = image.copy()
    prepared.thumbnail((1280, 720), Image.Resampling.LANCZOS)
    if prepared.size != (1280, 720):
        raise ValueError(f"Pinned 1280x720 model input required; received {prepared.size}")
    return prepared


def prepare_teacher_cache(trial: Trial, rows: list[dict[str, Any]], manifest_path: Path, root: Path, output: Path, active_case_ids_sha256: str) -> dict[str, Any]:
    """Cache actual dense full-token teacher outputs and the fixed 40% support."""
    manifest_sha = sha256(manifest_path)
    existing_meta = output.with_suffix(".metadata.json")
    if output.exists() and existing_meta.exists():
        meta = json.loads(existing_meta.read_text())
        if (meta.get("manifest_sha256") == manifest_sha
                and meta.get("teacher_revision") == CHECKPOINT_REVISION
                and meta.get("source_revision") == SOURCE_REVISION
                and meta.get("active_case_ids_sha256") == active_case_ids_sha256
                and meta.get("checkpoint_weight_sha256") == "63c798ba4fe73c9a92c4d15fa58ca9739774d83bfcd7911d5d2c58310fbd9146"
                and meta.get("selector_sha256") == sha256(Path(AUDIT.__file__))
                and meta.get("preencoder_source_sha256") == sha256(Path(__file__).with_name("token_pruning_forward.py"))
                and meta.get("sha256") == sha256(output)):
            records = {r["case_id"]: r for r in (json.loads(line) for line in output.read_text().splitlines())}
            if set(records) == {row["case_id"] for row in rows}:
                verify_teacher_records(rows, records, root)
                return {"path": str(output), "sha256": meta["sha256"], "metadata": meta, "records": records}
        raise ValueError("Existing teacher cache provenance or inventory does not match this experiment")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".jsonl.tmp")
    temporary.unlink(missing_ok=True)
    records = {}
    with temporary.open("w") as stream, torch.inference_mode():
        for index, row in enumerate(rows, 1):
            image = image_for(root, row)
            prepared = prepare_image(image)
            selected, _ = fast_select(prepared, KEEP_GROUPS)
            if len(selected) != KEEP_GROUPS or selected != sorted(set(selected)):
                raise RuntimeError(f"40% selector returned invalid support at {row['case_id']}")
            # Cache actual outputs from the unchanged dense native adapter.
            result = trial.student.predict(image, row["command"])
            scores = torch.as_tensor(result["patch_scores"], dtype=torch.float32).flatten()
            if scores.numel() != 46 * 26 or not torch.isfinite(scores).all() or (scores < 0).any() or float(scores.sum()) <= 0:
                raise RuntimeError(f"Dense full-token teacher returned invalid patch scores at {row['case_id']}")
            scores = scores / scores.sum()
            point = (float(result["x"]), float(result["y"]))
            record = {
                "case_id": row["case_id"], "image_sha256": row["sha256"], "split": row["split"],
                "teacher_revision": CHECKPOINT_REVISION, "source_revision": SOURCE_REVISION,
                "teacher_scores_kind": "actual_dense_gui_actor_adapter_patch_probabilities",
                "teacher_probabilities": scores.tolist(), "teacher_point": list(point),
                "teacher_eligible": inside(point, row),
                "source_size": list(image.size), "model_input_size": list(prepared.size),
                "student_original_ids": selected,
                "original_grid_width": 46, "original_grid_height": 26,
                "label_distribution": patch_target_distribution(row["valid_boxes"], row["width"], row["height"], 46, 26).tolist(),
            }
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            records[row["case_id"]] = record
            if index == 1 or index % 40 == 0 or index == len(rows):
                print(f"dense-teacher {index}/{len(rows)}", flush=True)
    temporary.replace(output)
    metadata = {
        "status": "complete", "manifest": str(manifest_path.resolve()), "manifest_sha256": manifest_sha,
        "teacher_id": "microsoft/GUI-Actor-2B-Qwen2-VL", "teacher_revision": CHECKPOINT_REVISION,
        "source_revision": SOURCE_REVISION, "vision_blocks": 32, "language_blocks": 28,
        "precision": "fp16", "input_preprocessing": "EXIF transpose, RGB, aspect-preserving Lanczos thumbnail capped at 1280x720",
        "checkpoint_weight_sha256": "63c798ba4fe73c9a92c4d15fa58ca9739774d83bfcd7911d5d2c58310fbd9146",
        "checkpoint_config_sha256": "9257be0c7c2905e7c073f1e488815f4d707535db8ab3c5f5b38c6e790a0b2da4",
        "selector_sha256": sha256(Path(AUDIT.__file__)),
        "preencoder_source_sha256": sha256(Path(__file__).with_name("token_pruning_forward.py")),
        "active_case_ids_sha256": active_case_ids_sha256,
        "scores": "actual frozen dense native GUI-Actor adapter outputs from all 1,196 original positions",
        "student_support": "fixed 478 of 1,196 merge groups selected by pinned 40% image-only selector",
        "rows": len(records), "sha256": sha256(output),
    }
    verify_teacher_records(rows, records, root)
    existing_meta.write_text(json.dumps(metadata, indent=2) + "\n")
    return {"path": str(output), "sha256": metadata["sha256"], "metadata": metadata, "records": records}


def verify_teacher_records(rows, records, root):
    """Check row/image/teacher/mask identities and actual support vectors."""
    for row in rows:
        record = records[row["case_id"]]
        if record.get("image_sha256") != row["sha256"] or record.get("split") != row["split"]:
            raise ValueError(f"Teacher target does not match image/split identity at {row['case_id']}")
        if record.get("teacher_revision") != CHECKPOINT_REVISION or record.get("source_revision") != SOURCE_REVISION:
            raise ValueError(f"Teacher output has incorrect model provenance at {row['case_id']}")
        if record.get("teacher_scores_kind") != "actual_dense_gui_actor_adapter_patch_probabilities":
            raise ValueError(f"Teacher output is not an actual dense pointer distribution at {row['case_id']}")
        point = record.get("teacher_point")
        if not isinstance(point, list) or len(point) != 2 or not all(0 <= float(value) < 1 for value in point):
            raise ValueError(f"Teacher click is invalid at {row['case_id']}")
        if bool(record.get("teacher_eligible")) != inside(point, row):
            raise ValueError(f"Teacher eligibility mask disagrees with the frozen teacher click at {row['case_id']}")
        probabilities = torch.as_tensor(record["teacher_probabilities"], dtype=torch.float32)
        if probabilities.numel() != 46 * 26 or not torch.isfinite(probabilities).all() or (probabilities < 0).any() or not torch.isclose(probabilities.sum(), torch.tensor(1.0), atol=1e-5):
            raise ValueError(f"Invalid dense teacher probability distribution at {row['case_id']}")
        ids = record["student_original_ids"]
        if len(ids) != KEEP_GROUPS or len(set(ids)) != KEEP_GROUPS or ids != sorted(ids) or min(ids) < 0 or max(ids) >= 46 * 26:
            raise ValueError(f"Invalid 40% original patch IDs at {row['case_id']}")
        labels = record["label_distribution"]
        if len(labels) != 46 * 26 or not all(float(value) >= 0 for value in labels) or abs(sum(labels) - 1.0) > 1e-5:
            raise ValueError(f"Invalid original-grid target distribution at {row['case_id']}")
        image = prepare_image(image_for(root, row))
        expected_ids, _ = fast_select(image, KEEP_GROUPS)
        if expected_ids != ids:
            raise ValueError(f"40% selector IDs differ from the pinned image-only selector at {row['case_id']}")
        if record.get("model_input_size") != list(image.size):
            raise ValueError(f"Teacher preprocessing size mismatch at {row['case_id']}")


def verify_dense_parity(trial: Trial, rows: list[dict[str, Any]], root: Path, limit: int = 8) -> dict[str, Any]:
    cases = sorted((r for r in rows if r["split"] == "validation"), key=lambda r: r["case_id"])[:limit]
    records = []
    for row in cases:
        image = image_for(root, row)
        prepared = prepare_image(image)
        native = trial.student.predict(image, row["command"])
        custom = trial._forward(prepared, row["command"], None)
        native_scores = torch.as_tensor(native["patch_scores"], dtype=torch.float32)
        custom_scores = custom["scores"].detach().float().cpu()
        score_error = float((native_scores - custom_scores).abs().max())
        point_error = max(abs(native["x"] - custom["point"][0]), abs(native["y"] - custom["point"][1]))
        record = {"case_id": row["case_id"], "score_error": score_error, "point_error": point_error,
                  "passed": score_error <= 2e-4 and point_error <= 1e-6}
        records.append(record)
        if not record["passed"]:
            raise RuntimeError(f"Native dense/custom forward parity failed: {record}")
        selected, _ = fast_select(prepared, KEEP_GROUPS)
        compact_inference = trial._forward(prepared, row["command"], selected)["scores"]
        inference_support = compact_inference[torch.as_tensor(selected, device=compact_inference.device)].float().cpu()
        with torch.no_grad():
            compact = trial.forward_grad(prepared, row["command"], selected)
        if compact.numel() != KEEP_GROUPS or not torch.isfinite(compact).all() or not torch.isclose(compact.sum(), torch.tensor(1.0, device=compact.device), atol=1e-5):
            raise RuntimeError(f"Compact 40% forward failed score support/normalization at {row['case_id']}")
        compact_point = decode_sparse(compact, selected, trial)
        if not all(torch.isfinite(torch.tensor(compact_point))) or not all(0 <= coordinate < 1 for coordinate in compact_point):
            raise RuntimeError(f"Compact 40% native decoder returned an invalid point at {row['case_id']}")
        score_error = float((compact.detach().float().cpu() - inference_support).abs().max())
        compact_cpu = compact.detach().float().cpu()
        top_count = min(10, compact_cpu.numel())
        relevant = set(torch.topk(compact_cpu, top_count).indices.tolist())
        relevant.update(torch.topk(inference_support, top_count).indices.tolist())
        relevant_ids = torch.as_tensor(sorted(relevant), dtype=torch.long)
        compact_logp = compact_cpu.index_select(0, relevant_ids).clamp_min(1e-8).log()
        inference_logp = inference_support.index_select(0, relevant_ids).clamp_min(1e-8).log()
        logit_error = float(((compact_logp - compact_logp.mean()) - (inference_logp - inference_logp.mean())).abs().max())
        inference_point = tuple(trial._forward(prepared, row["command"], selected)["point"])
        point_error = max(abs(compact_point[i] - inference_point[i]) for i in range(2))
        # The gradient path executes under FP16 autocast while the validated
        # inference path consumes FP16 weights without autocast. Probabilities
        # must remain tightly matched. Compare centered log probabilities on
        # the union of both top-10 supports so near-zero tail mass does not
        # dominate the ranking/confidence check. Decoded cell coordinates can
        # move by a few millionths at the same FP16 boundary.
        tolerances = {"score_max_abs": 2e-4, "top10_centered_log_probability_max_abs": 5e-3,
                      "decoded_point_normalized": 1e-5}
        if (score_error > tolerances["score_max_abs"]
                or logit_error > tolerances["top10_centered_log_probability_max_abs"]
                or point_error > tolerances["decoded_point_normalized"]):
            raise RuntimeError(f"Differentiable/inference compact parity failed at {row['case_id']}: scores={score_error}, logits={logit_error}, point={point_error}")
        records[-1].update({"compact_point": list(compact_point), "native_decoder_point_error": point_error,
                            "compact_score_max_abs_error": score_error, "top10_centered_log_probability_max_abs_error": logit_error,
                            "differentiable_vs_inference_point_error": point_error,
                            "compact_same_support_passed": True,
                            "support_count": len(selected),
                            "support_original_ids_sha256": hashlib.sha256(json.dumps(selected, separators=(",", ":")).encode()).hexdigest(),
                            "parity_tolerances": tolerances})
    dense_check = {
        "passed": all(row["passed"] for row in records),
        "count": len(records),
        "comparison": "all-token native GUIActorStudent.predict vs all-token custom Trial._forward(selected=None)",
        "max_abs_score_error": max(row["score_error"] for row in records),
        "max_abs_decoded_point_error": max(row["point_error"] for row in records),
        "tolerances": {"score_max_abs": 2e-4, "decoded_point_normalized": 1e-6},
        "rows": [{key: row[key] for key in ("case_id", "score_error", "point_error", "passed")} for row in records],
    }
    compact_check = {
        "passed": all(row.get("compact_same_support_passed", False) for row in records),
        "count": len(records),
        "comparison": "40% differentiable forward vs 40% inference forward using the same selected original patch IDs",
        "context_note": "Both paths independently recompute compact contextual features; no equality to indexed all-token scores is asserted.",
        "max_abs_score_error": max(row["compact_score_max_abs_error"] for row in records),
        "max_abs_top10_centered_log_probability_error": max(row["top10_centered_log_probability_max_abs_error"] for row in records),
        "max_abs_decoded_point_error": max(row["differentiable_vs_inference_point_error"] for row in records),
        "tolerances": {"score_max_abs": 2e-4, "top10_centered_log_probability_max_abs": 5e-3,
                       "decoded_point_normalized": 1e-5},
        "rows": [{key: row[key] for key in ("case_id", "support_count", "support_original_ids_sha256",
                                           "compact_score_max_abs_error", "top10_centered_log_probability_max_abs_error",
                                           "differentiable_vs_inference_point_error", "compact_same_support_passed")}
                 for row in records],
    }
    return {"passed": dense_check["passed"] and compact_check["passed"], "count": len(records),
            "checks": {"all_token_adapter_vs_custom": dense_check,
                       "compact_differentiable_vs_inference": compact_check},
            "rows": records}


def eval_rows(trial: Trial, rows: list[dict[str, Any]], records: dict[str, dict[str, Any]], root: Path, model: torch.nn.Module | None = None, grad: bool = False) -> tuple[int, list[tuple[float, float]]]:
    points, hits = [], 0
    trial.model.eval()
    for row in rows:
        image = prepare_image(image_for(root, row))
        item = records[row["case_id"]]
        context = torch.enable_grad() if grad else torch.inference_mode()
        with context:
            scores = trial.forward_grad(image, row["command"], item["student_original_ids"])
        point = decode_sparse(scores, item["student_original_ids"], trial)
        points.append(point)
        hits += int(inside(point, row))
    return hits, points


def configure_scope(trial: Trial):
    model = trial.model
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    vision_block = model.visual.blocks[-1]
    pointer_head = model.multi_patch_pointer_head
    vision_block.float()
    pointer_head.float()
    for module in (vision_block, pointer_head):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    def train_mode(_model, training: bool):
        _model.eval()
        _model.model.train(training)
        _model.visual.eval()
        vision_block.train(training)
        pointer_head.train(training)
    return vision_block, pointer_head, train_mode


def train_pilot(trial: Trial, rows: list[dict[str, Any]], teacher_records: dict[str, dict[str, Any]], root: Path, output: Path, *, preflight_only: bool = False) -> dict[str, Any]:
    training_rows = sorted((row for row in rows if row["split"] == "train"), key=lambda row: row["case_id"])[:PILOT_TRAIN_ROWS]
    validation_rows = sorted((row for row in rows if row["split"] == "validation"), key=lambda row: row["case_id"])
    train_examples = [{"row": row, "item": teacher_records[row["case_id"]]} for row in training_rows]
    validation_examples = [{"row": row, "item": teacher_records[row["case_id"]]} for row in validation_rows]
    vision_block, pointer_head, train_mode = configure_scope(trial)
    initial_vision = copy.deepcopy(vision_block.state_dict())
    initial_head = copy.deepcopy(pointer_head.state_dict())
    support_train = summarize_support([example["item"] for example in train_examples])
    support_validation = summarize_support([example["item"] for example in validation_examples])

    baseline_hits, baseline_points = eval_rows(trial, validation_rows, teacher_records, root)
    baseline = {"hits": baseline_hits, "count": len(validation_rows), "prediction_sha256": prediction_digest(baseline_points)}
    write_json(output / "no-training-baseline.json", baseline)

    # Choose a target-representable row with teacher supervision for the true backward preflight.
    def target_representable(example):
        item = example["item"]
        return any(float(item["label_distribution"][i]) > 0 for i in item["student_original_ids"])
    represented = [example for example in train_examples if target_representable(example)]
    if not represented:
        raise RuntimeError("40% support removes every OS-Atlas training target; recovery is impossible")
    teacher_supported = [example for example in represented if example["item"]["teacher_eligible"] and
                         float(torch.as_tensor(example["item"]["teacher_probabilities"])[example["item"]["student_original_ids"]].sum()) > 0]
    if not teacher_supported:
        raise RuntimeError("No target-representable training row has teacher eligibility and retained teacher mass")
    preflight_example = teacher_supported[0]
    def forward_fn(_model, row, item, grad):
        image = prepare_image(image_for(root, row))
        scores = trial.forward_grad(image, row["command"], item["student_original_ids"])
        return scores.clamp_min(1e-8).log()
    train_mode(trial.model, True)
    preflight = preflight_backward(trial.model, preflight_example, forward_fn,
        vision_block=vision_block, pointer_head=pointer_head)
    train_mode(trial.model, False)
    # Exercise an actual on-disk trainable-scope reload before any optimizer
    # steps. Restore the original tensors, then require exact validation
    # prediction parity through the native compact inference/decoder path.
    initial_checkpoint = output / "preflight-initial-scope.pt"
    torch.save({"vision_block": initial_vision, "pointer_head": initial_head}, initial_checkpoint)
    for parameter in list(vision_block.parameters()) + list(pointer_head.parameters()):
        parameter.data.zero_()
    restored = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
    vision_block.load_state_dict(restored["vision_block"], strict=True)
    pointer_head.load_state_dict(restored["pointer_head"], strict=True)
    reload_hits, reload_points = eval_rows(trial, validation_rows, teacher_records, root)
    reload_digest = prediction_digest(reload_points)
    if reload_hits != baseline_hits or reload_digest != baseline["prediction_sha256"]:
        raise RuntimeError("Fresh on-disk trainable-scope reload failed exact compact validation parity")
    preflight["fresh_reload"] = {
        "passed": True, "checkpoint_sha256": sha256(initial_checkpoint),
        "validation_hits": reload_hits, "validation_count": len(validation_rows),
        "prediction_sha256": reload_digest, "matches_no_training_baseline": True,
    }
    write_json(output / "preflight-backward.json", preflight)
    if preflight_only:
        return {"status": "preflight_passed_no_training", "budget": "40%", "seed": SEED,
                "scope": "final_retained_vision_block+native_pointer_head",
                "no_training_baseline": baseline, "preflight": preflight,
                "support_train": support_train, "support_validation": support_validation}

    conditions = ("labels-only", "teacher-point", "teacher-point-spatial")
    summaries = {}
    optimizer_settings = {"epochs": 5, "batch_size": 16, "learning_rate": 3e-4, "weight_decay": 0.01,
                          "point_loss_weight": 2.0, "spatial_loss_weight": 0.5, "huber_delta": 0.05}
    for condition in conditions:
        vision_block.load_state_dict(initial_vision, strict=True)
        pointer_head.load_state_dict(initial_head, strict=True)
        torch.manual_seed(SEED)
        random.seed(SEED)
        optimizer = torch.optim.AdamW(list(vision_block.parameters()) + list(pointer_head.parameters()),
            lr=optimizer_settings["learning_rate"], weight_decay=optimizer_settings["weight_decay"])
        best_hits, best_epoch, best_points = -1, None, None
        history = []
        for epoch in range(optimizer_settings["epochs"]):
            order = list(range(len(train_examples)))
            random.Random(SEED + epoch).shuffle(order)
            train_mode(trial.model, True)
            optimizer.zero_grad(set_to_none=True)
            components = {key: [] for key in ("label_unweighted", "point_unweighted", "spatial_unweighted", "total")}
            diagnostics = []
            first_grad_norms = None
            for step, index in enumerate(order):
                example = train_examples[index]
                row, item = example["row"], example["item"]
                image = prepare_image(image_for(root, row))
                probabilities = trial.forward_grad(image, row["command"], item["student_original_ids"])
                apply_teacher = condition != "labels-only" and bool(item["teacher_eligible"])
                parts, diagnostic = support_aware_losses(
                    probabilities.clamp_min(1e-8).log(), item,
                    teacher_eligible=apply_teacher,
                    point_weight=optimizer_settings["point_loss_weight"] if apply_teacher else 0.0,
                    spatial_weight=optimizer_settings["spatial_loss_weight"] if condition == "teacher-point-spatial" and apply_teacher else 0.0,
                    huber_delta=optimizer_settings["huber_delta"],
                )
                group_size = min(optimizer_settings["batch_size"], len(order) - (step // optimizer_settings["batch_size"]) * optimizer_settings["batch_size"])
                (parts["total"] / group_size).backward()
                if step == 0:
                    def grad_norm(module):
                        terms = [p.grad.detach().float().norm().square() for p in module.parameters() if p.grad is not None]
                        return float(torch.stack(terms).sum().sqrt().cpu()) if terms else 0.0
                    first_grad_norms = {"final_retained_vision_block_l2": grad_norm(vision_block), "native_pointer_head_l2": grad_norm(pointer_head)}
                diagnostics.append(diagnostic)
                for name in components:
                    components[name].append(float(parts[name].detach().cpu()))
                if (step + 1) % optimizer_settings["batch_size"] == 0 or step + 1 == len(order):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            train_mode(trial.model, False)
            validation_hits, validation_points = eval_rows(trial, validation_rows, teacher_records, root)
            record = {
                "epoch": epoch + 1,
                "train_loss": {name: sum(vals) / max(1, len(vals)) for name, vals in components.items()},
                "teacher_loss_eligible_rows": sum(d["teacher_losses_applied"] for d in diagnostics),
                "support": {"train": support_train, "validation": support_validation},
                "gradient_norms_first_microstep": first_grad_norms,
                "validation_hits": validation_hits, "validation_count": len(validation_rows),
                "validation_prediction_sha256": prediction_digest(validation_points),
            }
            history.append(record)
            if validation_hits > best_hits:
                best_hits, best_epoch, best_points = validation_hits, epoch + 1, validation_points
                checkpoint = {
                    "format": "phase3-40pct-native-token-distillation-v1", "condition": condition,
                    "seed": SEED, "epoch": best_epoch, "budget": "40%", "keep_groups": KEEP_GROUPS,
                    "trainable_scope": "final_retained_vision_block+native_pointer_head",
                    "vision_block": {k: v.detach().cpu() for k, v in vision_block.state_dict().items()},
                    "pointer_head": {k: v.detach().cpu() for k, v in pointer_head.state_dict().items()},
                    "selected_validation_predictions": validation_points,
                    "selected_validation_prediction_sha256": prediction_digest(validation_points),
                }
                condition_dir = output / condition
                condition_dir.mkdir(parents=True, exist_ok=True)
                torch.save(checkpoint, condition_dir / "best.pt")
            print(f"{condition} epoch={epoch+1}/5 validation={validation_hits}/{len(validation_rows)}", flush=True)
        saved_path = output / condition / "best.pt"
        saved = torch.load(saved_path, map_location="cpu", weights_only=False)
        vision_block.load_state_dict(saved["vision_block"], strict=True)
        pointer_head.load_state_dict(saved["pointer_head"], strict=True)
        train_mode(trial.model, False)
        reloaded_hits, reloaded_points = eval_rows(trial, validation_rows, teacher_records, root)
        reloaded_digest = prediction_digest(reloaded_points)
        if reloaded_points != best_points or reloaded_hits != best_hits or reloaded_digest != saved["selected_validation_prediction_sha256"]:
            raise RuntimeError(f"Reloaded {condition} checkpoint failed fresh validation parity")
        summaries[condition] = {
            "best_epoch": best_epoch, "best_validation_hits": best_hits,
            "reloaded_validation_hits": reloaded_hits,
            "validation_prediction_sha256": reloaded_digest,
            "checkpoint": str(saved_path.resolve()), "checkpoint_sha256": sha256(saved_path),
            "teacher_loss_eligible_train_rows": support_train["teacher_loss_eligible_rows"],
            "teacher_support_eligible_train_rows": support_train["support_eligible_rows"],
            "target_removed_train_rows": support_train["target_removed_rows"],
            "history": history,
        }
    return {"status": "complete", "budget": "40%", "seed": SEED, "scope": "final_retained_vision_block+native_pointer_head",
            "no_training_baseline": baseline, "preflight": preflight, "training_settings": optimizer_settings,
            "support_train": support_train, "support_validation": support_validation, "conditions": summaries}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=ROOT / "fixtures/phase2/training-manifest.jsonl")
    parser.add_argument("--config", type=Path, required=True, help="explicit frozen training config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    root, manifest, output = args.root.resolve(), args.manifest.resolve(), args.output.resolve()
    rows = read_jsonl(manifest)
    manifest_validation = validate_manifest(rows, root, require_files=True)
    if sha256(manifest) != "e6f36778252ea1ec92fa59f4683913e31c91f35c3581013ab9d2d13e41625c95":
        raise ValueError("Training manifest differs from the approved 600/120 OS-Atlas manifest")
    if len(rows) != 720 or sum(r["split"] == "train" for r in rows) != 600 or sum(r["split"] == "validation" for r in rows) != 120:
        raise ValueError("OS-Atlas train/validation row counts differ from the approved split")
    if any(r.get("source") != "OS-Copilot/OS-Atlas-data" or r.get("source_revision") != "9b27843c0358c71f73ae5b827806003371b949bf" for r in rows):
        raise ValueError("Training manifest contains an unapproved source or dataset revision")
    train_families = {r["screen_family"] for r in rows if r["split"] == "train"}
    val_families = {r["screen_family"] for r in rows if r["split"] == "validation"}
    if train_families & val_families:
        raise ValueError("OS-Atlas screenshot families overlap across training and validation")
    cfg = json.loads(args.config.read_text())
    if cfg["revision"] != CHECKPOINT_REVISION or cfg["source_revision"] != SOURCE_REVISION:
        raise ValueError("Teacher checkpoint or GUI-Actor source revision does not match the approved pair")
    output.mkdir(parents=True, exist_ok=True)
    train_rows = sorted((r for r in rows if r["split"] == "train"), key=lambda r: r["case_id"])[:PILOT_TRAIN_ROWS]
    validation_rows = sorted((r for r in rows if r["split"] == "validation"), key=lambda r: r["case_id"])
    active_rows = train_rows + validation_rows
    active_ids_sha = hashlib.sha256("\n".join(r["case_id"] for r in active_rows).encode()).hexdigest()
    write_json(output / "input-preflight.json", {
        "status": "passed", "manifest_sha256": sha256(manifest), "manifest_validation": manifest_validation,
        "approved_train_rows_available": 600, "pilot_train_rows": PILOT_TRAIN_ROWS,
        "validation_rows": len(validation_rows), "active_case_ids_sha256": active_ids_sha, "family_overlap": 0,
        "all_image_hashes_verified": True, "checkpoint_revision": CHECKPOINT_REVISION,
        "source_revision": SOURCE_REVISION, "budget": "40%", "keep_groups": KEEP_GROUPS,
    })
    trial = Trial(cfg, keep_count=KEEP_GROUPS)
    if trial.adapter.revision != CHECKPOINT_REVISION or trial.adapter.source_revision != SOURCE_REVISION:
        raise ValueError("Loaded model or GUI-Actor source does not match the pinned checkpoint pair")
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(
        repo_id=cfg["id"], revision=cfg["revision"], cache_dir=cfg.get("cache_dir"), local_files_only=True,
    ))
    weight_path, config_path = snapshot / "model.safetensors", snapshot / "config.json"
    actual_weight_sha, actual_config_sha = sha256(weight_path), sha256(config_path)
    if actual_weight_sha != "63c798ba4fe73c9a92c4d15fa58ca9739774d83bfcd7911d5d2c58310fbd9146" or actual_config_sha != "9257be0c7c2905e7c073f1e488815f4d707535db8ab3c5f5b38c6e790a0b2da4":
        raise ValueError(f"Loaded base checkpoint bytes do not match verified identity: weights={actual_weight_sha}, config={actual_config_sha}")
    write_json(output / "checkpoint-preflight.json", {
        "passed": True, "snapshot_path": str(snapshot), "weight_sha256": actual_weight_sha,
        "config_sha256": actual_config_sha, "checkpoint_revision": CHECKPOINT_REVISION,
        "source_revision": trial.adapter.source_revision,
    })
    parity = verify_dense_parity(trial, rows, root)
    write_json(output / "native-compact-integration-preflight.json", parity)
    write_json(output / "all-token-adapter-custom-preflight.json", parity["checks"]["all_token_adapter_vs_custom"])
    write_json(output / "compact-differentiable-inference-preflight.json", parity["checks"]["compact_differentiable_vs_inference"])
    cached = prepare_teacher_cache(trial, active_rows, manifest, root, args.teacher_cache.resolve(), active_ids_sha)
    if args.prepare_only:
        print(json.dumps({"status": "data_and_teacher_cache_ready", "teacher_cache_sha256": cached["sha256"], "parity": parity}, indent=2))
        return 0
    # Teacher cache content and identity are checked before any optimizer is constructed.
    if cached["metadata"]["manifest_sha256"] != sha256(manifest) or cached["metadata"]["teacher_revision"] != CHECKPOINT_REVISION:
        raise ValueError("Teacher cache identity is invalid; refusing to train")
    result = train_pilot(trial, active_rows, cached["records"], root, output, preflight_only=args.preflight_only)
    result["provenance"] = {
        "manifest_sha256": sha256(manifest), "teacher_cache_sha256": cached["sha256"],
        "teacher_revision": CHECKPOINT_REVISION, "source_revision": SOURCE_REVISION,
        "model_weight_sha256": "63c798ba4fe73c9a92c4d15fa58ca9739774d83bfcd7911d5d2c58310fbd9146",
        "config_sha256": "9257be0c7c2905e7c073f1e488815f4d707535db8ab3c5f5b38c6e790a0b2da4",
        "preencoder_source_sha256": sha256(Path(__file__).with_name("token_pruning_forward.py")),
    }
    if args.preflight_only:
        write_json(output / "preflight-summary.json", result)
    else:
        write_json(output / "summary.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
