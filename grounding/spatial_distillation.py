"""Support-aware native GUI-Actor pointer-head distillation for Phase 3.

This module intentionally keeps the Phase 2 trainer intact. Feature shards use
original patch IDs so a compact forward can omit patches without inventing
scores for absent locations.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

import torch
import torch.nn.functional as F


def aligned_support(item: dict[str, Any], device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (student IDs, teacher mass on support, support mask).

    `student_original_ids` maps each compact score position to its position in
    the original unpruned GUI-Actor patch grid. Teacher probabilities remain
    the actual full-token teacher output; no click-derived heatmap is created.
    """
    teacher = torch.as_tensor(item["teacher_probabilities"], device=device, dtype=torch.float32).flatten()
    ids = torch.as_tensor(item["student_original_ids"], device=device, dtype=torch.long).flatten()
    if ids.numel() == 0:
        raise ValueError("student_original_ids must be a nonempty one-dimensional sequence")
    if ids.min() < 0 or ids.max() >= teacher.numel() or ids.unique().numel() != ids.numel():
        raise ValueError("Student original patch IDs must be unique and within the teacher grid")
    if not torch.isfinite(teacher).all() or (teacher < 0).any() or teacher.sum() <= 0:
        raise ValueError("Full teacher patch probabilities must be finite nonnegative mass")
    teacher = teacher / teacher.sum()
    selected = teacher.index_select(0, ids)
    mass_retained = selected.sum()
    normalized = selected / mass_retained.clamp_min(1e-12)
    return ids, normalized, mass_retained


def support_aware_losses(
    logits: torch.Tensor,
    item: dict[str, Any],
    *,
    teacher_eligible: bool,
    point_weight: float,
    spatial_weight: float,
    huber_delta: float,
    apply_label_loss: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compute target and teacher losses on retained IDs.

    Set ``apply_label_loss=False`` for genuinely unlabeled examples. This
    path does not fabricate a target distribution and permits teacher losses
    whenever the externally established teacher eligibility mask is true.
    """
    probabilities = logits.float().flatten().softmax(0)
    ids, teacher_spatial, retained_mass = aligned_support(item, probabilities.device)
    if probabilities.numel() != ids.numel():
        raise ValueError("Compact pointer logits and original patch ID count differ")

    target_representable: bool | None
    target_mass = None
    if apply_label_loss:
        if "label_distribution" not in item:
            raise ValueError("Label loss requested but item has no label_distribution")
        labels_full = torch.as_tensor(item["label_distribution"], device=probabilities.device, dtype=torch.float32).flatten()
        if labels_full.numel() != torch.as_tensor(item["teacher_probabilities"]).numel():
            raise ValueError("Target label distribution must use the original patch grid")
        labels_full = labels_full / labels_full.sum().clamp_min(1e-12)
        label_support = labels_full.index_select(0, ids)
        target_mass = label_support.sum()
        target_representable = bool(target_mass.detach() > 0)
        if target_representable:
            label_target = label_support / target_mass
            label_loss = -(label_target * probabilities.clamp_min(1e-8).log()).sum()
        else:
            # Keep the labeled path's valid zero-gradient loss when the target
            # was removed by the fixed support.
            label_loss = probabilities.sum() * 0.0
    else:
        target_representable = None
        label_loss = probabilities.sum() * 0.0

    point_loss = probabilities.new_zeros(())
    spatial_loss = probabilities.new_zeros(())
    # Both teacher objectives use the same row-level eligibility decision.
    # Labeled examples additionally require retained target support; unlabeled
    # examples have no target and are gated only by teacher eligibility and
    # nonzero retained teacher mass.
    applied_teacher_mask = bool(
        teacher_eligible and retained_mass.detach() > 0
        and (target_representable is None or target_representable)
    )
    if applied_teacher_mask:
        grid_width = int(item["original_grid_width"])
        grid_height = int(item["original_grid_height"])
        ys = (torch.arange(grid_height, device=probabilities.device, dtype=torch.float32) + 0.5) / grid_height
        xs = (torch.arange(grid_width, device=probabilities.device, dtype=torch.float32) + 0.5) / grid_width
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        centers = torch.stack((xx, yy), -1).reshape(-1, 2).index_select(0, ids)
        predicted_point = probabilities.unsqueeze(0) @ centers
        teacher_point = torch.as_tensor(item["teacher_point"], device=probabilities.device, dtype=torch.float32).reshape(1, 2)
        point_loss = F.huber_loss(predicted_point, teacher_point, delta=huber_delta)
        spatial_loss = F.kl_div(
            probabilities.clamp_min(1e-8).log(), teacher_spatial, reduction="sum",
        )

    total = label_loss + point_weight * point_loss + spatial_weight * spatial_loss
    if not torch.isfinite(total):
        raise FloatingPointError(f"Non-finite support-aware loss at {item.get('case_id')}")
    parts = {
        "label_unweighted": label_loss,
        "point_unweighted": point_loss,
        "spatial_unweighted": spatial_loss,
        "label_weighted": label_loss,
        "point_weighted": point_weight * point_loss,
        "spatial_weighted": spatial_weight * spatial_loss,
        "total": total,
    }
    diagnostics = {
        "teacher_mass_discarded": float((1 - retained_mass).detach().cpu()),
        "teacher_mass_retained": float(retained_mass.detach().cpu()),
        "teacher_eligible": bool(teacher_eligible),
        "teacher_losses_applied": applied_teacher_mask,
        "support_eligible": bool(retained_mass.detach() > 0),
        "target_representable": target_representable,
        "target_mass_removed": None if target_mass is None else float((1 - target_mass).detach().cpu()),
        "target_removed": None if target_representable is None else not target_representable,
        "label_loss_applied": bool(apply_label_loss and target_representable),
        "support_count": int(ids.numel()),
        "original_grid_count": int(torch.as_tensor(item["teacher_probabilities"]).numel()),
    }
    return parts, diagnostics


def paired_extra_teacher_mask(
    items: list[dict[str, Any]], *, selected_case_ids: set[str] | None = None,
) -> tuple[bool, ...]:
    """Freeze a shared eligible-row mask for click and click-plus-spatial arms.

    Eligibility is supplied by the predeclared audit-derived filter. This
    helper only intersects it with nonzero teacher mass on the retained IDs;
    it never inspects or infers target labels.
    """
    mask: list[bool] = []
    seen: set[str] = set()
    for item in items:
        case_id = str(item.get("case_id", ""))
        if not case_id or case_id in seen:
            raise ValueError("Extra teacher rows require unique, nonempty case_id values")
        seen.add(case_id)
        if selected_case_ids is not None and case_id not in selected_case_ids:
            mask.append(False)
            continue
        _, _, retained_mass = aligned_support(item, "cpu")
        mask.append(bool(item.get("teacher_eligible", False) and retained_mass > 0))
    if selected_case_ids is not None and not selected_case_ids.issubset(seen):
        raise ValueError("Selected teacher-eligible cases are missing from the extra-row inventory")
    return tuple(mask)


def assert_paired_extra_masks(click_mask: tuple[bool, ...], spatial_mask: tuple[bool, ...]) -> None:
    """Reject B/C training if their extra-row eligibility differs."""
    if len(click_mask) != len(spatial_mask) or click_mask != spatial_mask:
        raise ValueError("Teacher-click and teacher-spatial arms must use identical extra-row masks")


def summarize_support(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate row-level support and target coverage before training."""
    diagnostics = []
    for item in rows:
        ids = torch.as_tensor(item["student_original_ids"], dtype=torch.long)
        teacher = torch.as_tensor(item["teacher_probabilities"], dtype=torch.float32).flatten()
        if ids.numel() == 0 or ids.unique().numel() != ids.numel():
            raise ValueError(f"Invalid retained support at {item.get('case_id')}")
        teacher = teacher / teacher.sum()
        teacher_mass = float(teacher[ids].sum())
        target = item.get("label_distribution")
        if target is None:
            target_mass = None
        else:
            target = torch.as_tensor(target, dtype=torch.float32).flatten()
            if target.numel() != teacher.numel():
                raise ValueError(f"Target grid differs from teacher grid at {item.get('case_id')}")
            target = target / target.sum().clamp_min(1e-12)
            target_mass = float(target[ids].sum())
        diagnostics.append({
            "case_id": item["case_id"],
            "teacher_mass_discarded": 1.0 - teacher_mass,
            "support_eligible": teacher_mass > 0,
            "teacher_eligible": bool(item["teacher_eligible"]),
            "target_mass_removed": None if target_mass is None else 1.0 - target_mass,
            "target_removed": None if target_mass is None else target_mass <= 0,
            "target_representable": None if target_mass is None else target_mass > 0,
            "unlabeled": target_mass is None,
        })
    return {
        "row_count": len(diagnostics),
        "support_eligible_rows": sum(row["support_eligible"] for row in diagnostics),
        "teacher_loss_eligible_rows": sum(row["teacher_eligible"] and row["support_eligible"] and row["target_representable"] is not False for row in diagnostics),
        "teacher_point_loss_rows": sum(row["teacher_eligible"] and row["support_eligible"] and row["target_representable"] is not False for row in diagnostics),
        "teacher_spatial_loss_rows": sum(row["teacher_eligible"] and row["support_eligible"] and row["target_representable"] is not False for row in diagnostics),
        "target_representable_rows": sum(row["target_representable"] is True for row in diagnostics),
        "target_removed_rows": sum(row["target_removed"] is True for row in diagnostics),
        "unlabeled_rows": sum(row["unlabeled"] for row in diagnostics),
        "mean_teacher_mass_discarded": sum(row["teacher_mass_discarded"] for row in diagnostics) / max(1, len(diagnostics)),
        "mean_target_mass_removed": (
            sum(row["target_mass_removed"] for row in diagnostics if row["target_mass_removed"] is not None)
            / max(1, sum(row["target_mass_removed"] is not None for row in diagnostics))
        ),
        "rows": diagnostics,
    }


def prediction_digest(points: list[tuple[float, float]]) -> str:
    return hashlib.sha256(json.dumps(points, separators=(",", ":")).encode()).hexdigest()


def validate_compact_forward_parity(
    inference_compact: dict[str, Any],
    differentiable_compact: dict[str, Any],
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Compare two compact forwards on the same retained IDs.

    This helper deliberately accepts compact inference and compact
    differentiable outputs. It never indexes full-token scores: pruning
    changes contextualized vision and language features, so dense scores at
    retained positions are not a valid expected value for a compact forward.
    """
    if "student_original_ids" not in inference_compact or "student_original_ids" not in differentiable_compact:
        raise ValueError("Both compact outputs must identify their original retained patch IDs")
    inference_ids = torch.as_tensor(inference_compact["student_original_ids"], dtype=torch.long).flatten()
    differentiable_ids = torch.as_tensor(differentiable_compact["student_original_ids"], dtype=torch.long).flatten()
    if inference_ids.numel() == 0 or not torch.equal(inference_ids, differentiable_ids):
        raise ValueError("Compact parity requires identical, nonempty original patch ID sequences")
    if inference_ids.unique().numel() != inference_ids.numel():
        raise ValueError("Compact original patch IDs must be unique")
    for key in ("case_id", "image_sha256", "command_sha256", "budget"):
        left, right = inference_compact.get(key), differentiable_compact.get(key)
        if left is not None and right is not None and left != right:
            raise ValueError(f"Compact forwards used different {key} values")
    inference_scores = torch.as_tensor(inference_compact["patch_scores"], dtype=torch.float64).flatten()
    differentiable_scores = torch.as_tensor(differentiable_compact["patch_scores"], dtype=torch.float64).flatten()
    if inference_scores.numel() != inference_ids.numel() or differentiable_scores.numel() != inference_ids.numel():
        raise ValueError("Compact score count must equal the shared retained-ID count")
    if not torch.isfinite(inference_scores).all() or not torch.isfinite(differentiable_scores).all():
        raise ValueError("Compact scores must be finite")
    max_abs = float((inference_scores - differentiable_scores).abs().max())
    if max_abs > atol:
        raise AssertionError(f"Compact inference/differentiable score mismatch: max_abs={max_abs} > {atol}")
    inference_point = inference_compact.get("decoded_click")
    differentiable_point = differentiable_compact.get("decoded_click")
    point_error = None
    if inference_point is not None or differentiable_point is not None:
        if inference_point is None or differentiable_point is None or len(inference_point) != len(differentiable_point):
            raise AssertionError("Both compact forwards must provide comparable decoded clicks")
        point_error = max(abs(float(a) - float(b)) for a, b in zip(inference_point, differentiable_point))
    return {"passed": True, "retained_count": int(inference_ids.numel()),
            "max_abs_score_error": max_abs, "max_abs_decoded_point_error": point_error,
            "atol": atol, "comparison": "compact inference vs compact differentiable forward on identical retained IDs"}


def preflight_backward(
    model: torch.nn.Module,
    example: dict[str, Any],
    forward_fn: Any,
    *,
    vision_block: torch.nn.Module,
    pointer_head: torch.nn.Module,
    point_weight: float = 2.0,
    spatial_weight: float = 0.5,
    huber_delta: float = 0.05,
    apply_label_loss: bool = True,
) -> dict[str, Any]:
    """Require finite loss and nonzero gradients in both intended trainable modules."""
    model.zero_grad(set_to_none=True)
    logits = forward_fn(model, example["row"], example["item"], grad=True)
    teacher_mask = bool(example["item"]["teacher_eligible"])
    parts, diagnostic = support_aware_losses(
        logits, example["item"], teacher_eligible=teacher_mask,
        point_weight=point_weight, spatial_weight=spatial_weight,
        huber_delta=huber_delta, apply_label_loss=apply_label_loss,
    )
    parts["total"].backward()

    def norm(module: torch.nn.Module) -> float:
        grads = [parameter.grad.detach().float().norm().square() for parameter in module.parameters() if parameter.grad is not None]
        return float(torch.stack(grads).sum().sqrt().cpu()) if grads else 0.0

    vision_norm, head_norm = norm(vision_block), norm(pointer_head)
    if not torch.isfinite(torch.tensor([vision_norm, head_norm])).all() or vision_norm <= 0 or head_norm <= 0:
        raise RuntimeError(f"Preflight gradients must be finite and nonzero for both modules: vision={vision_norm}, head={head_norm}")
    if not torch.isfinite(parts["total"]):
        raise FloatingPointError("Preflight loss is non-finite")
    return {
        "passed": True,
        "case_id": example["row"]["case_id"],
        "loss_components": {key: float(value.detach().cpu()) for key, value in parts.items()},
        "gradient_norms": {"final_retained_vision_block_l2": vision_norm, "native_pointer_head_l2": head_norm},
        "support": diagnostic,
    }


def train_matched_arms(
    model: torch.nn.Module,
    train_examples: list[dict[str, Any]],
    validation_examples: list[dict[str, Any]],
    forward_fn: Any,
    decode_fn: Any,
    *,
    output_dir: Any,
    seed: int = 690,
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    point_weight: float = 2.0,
    spatial_weight: float = 0.5,
    huber_delta: float = 0.05,
    train_mode_fn: Any | None = None,
) -> dict[str, Any]:
    """Run the three matched losses from one identical trainable initialization.

    Each example is ``{"row": manifest_row, "item": feature/teacher record}``.
    `forward_fn(model, row, item, grad=...)` returns compact logits; it must
    execute the validated compact forward and attach original patch IDs to the
    item. `decode_fn(probabilities, item)` must call the pinned native decoder.
    The caller configures the final retained vision block and native pointer
    head as trainable before calling this function.
    """
    from pathlib import Path

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not train_examples or not validation_examples:
        raise ValueError("Matched arms require nonempty train and validation rows")
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("No trainable parameters are enabled")
    conditions = ("labels-only", "teacher-point", "teacher-point-spatial")
    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    optimizer_parameters = [p for p in model.parameters() if p.requires_grad]
    summaries: dict[str, Any] = {}

    def point_hit(point: tuple[float, float], row: dict[str, Any]) -> bool:
        x, y = point[0] * int(row["width"]), point[1] * int(row["height"])
        return any(x1 <= x < x2 and y1 <= y < y2 for x1, y1, x2, y2 in row["valid_boxes"])

    for condition in conditions:
        model.load_state_dict(initial, strict=True)
        torch.manual_seed(seed)
        random.seed(seed)
        optimizer = torch.optim.AdamW(optimizer_parameters, lr=learning_rate, weight_decay=weight_decay)
        (output / condition).mkdir(parents=True, exist_ok=True)
        best_hits, best_epoch = -1, 0
        best_predictions: list[tuple[float, float]] = []
        history = []
        for epoch in range(epochs):
            order = list(range(len(train_examples)))
            random.Random(seed + epoch).shuffle(order)
            if train_mode_fn is None:
                model.train()
            else:
                train_mode_fn(model, True)
            model.zero_grad(set_to_none=True)
            components_by_name: dict[str, list[float]] = {}
            epoch_diagnostics = []
            for step, index in enumerate(order):
                example = train_examples[index]
                row, item = example["row"], example["item"]
                logits = forward_fn(model, row, item, grad=True)
                eligible = (
                    condition in ("teacher-point", "teacher-point-spatial")
                    and bool(item["teacher_eligible"])
                )
                parts, diagnostic = support_aware_losses(
                    logits, item,
                    teacher_eligible=eligible,
                    point_weight=point_weight if eligible else 0.0,
                    spatial_weight=spatial_weight if condition == "teacher-point-spatial" and eligible else 0.0,
                    huber_delta=huber_delta,
                )
                loss = parts["total"]
                group_start = (step // batch_size) * batch_size
                group_size = min(batch_size, len(order) - group_start)
                (loss / group_size).backward()
                epoch_diagnostics.append(diagnostic)
                for key, value in parts.items():
                    components_by_name.setdefault(key, []).append(float(value.detach().cpu()))
                if (step + 1) % batch_size == 0 or step + 1 == len(order):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            if train_mode_fn is None:
                model.eval()
            else:
                train_mode_fn(model, False)
            hits, predictions = 0, []
            with torch.inference_mode():
                for example in validation_examples:
                    row, item = example["row"], example["item"]
                    logits = forward_fn(model, row, item, grad=False)
                    probs = logits.float().flatten().softmax(0)
                    point = tuple(map(float, decode_fn(probs, item)))
                    predictions.append(point)
                    hits += int(point_hit(point, row))
            record = {
                "epoch": epoch + 1,
                "train_loss": {key: sum(values) / len(values) for key, values in components_by_name.items()},
                "support": summarize_support([example["item"] for example in train_examples]),
                "teacher_loss_applied_rows": sum(d["teacher_losses_applied"] for d in epoch_diagnostics),
                "validation_hits": hits,
                "validation_count": len(validation_examples),
                "validation_prediction_sha256": prediction_digest(predictions),
            }
            history.append(record)
            if hits > best_hits:
                best_hits, best_epoch, best_predictions = hits, epoch + 1, predictions
                checkpoint = {
                    "format": "phase3-native-support-distillation-v1",
                    "condition": condition,
                    "seed": seed,
                    "epoch": best_epoch,
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "selected_validation_predictions": predictions,
                    "selected_validation_prediction_sha256": prediction_digest(predictions),
                }
                torch.save(checkpoint, output / condition / "best.pt")
            print(f"{condition} epoch={epoch + 1}/{epochs} validation_hits={hits}/{len(validation_examples)}", flush=True)

        best_path = output / condition / "best.pt"
        saved = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.eval()
        reloaded_predictions = []
        reloaded_hits = 0
        with torch.inference_mode():
            for example in validation_examples:
                row, item = example["row"], example["item"]
                logits = forward_fn(model, row, item, grad=False)
                point = tuple(map(float, decode_fn(logits.float().flatten().softmax(0), item)))
                reloaded_predictions.append(point)
                reloaded_hits += int(point_hit(point, row))
        digest = prediction_digest(reloaded_predictions)
        if reloaded_predictions != best_predictions or digest != saved["selected_validation_prediction_sha256"] or reloaded_hits != best_hits:
            raise RuntimeError(f"Freshly loaded {condition} checkpoint does not reproduce selected validation predictions")
        checkpoint_sha = hashlib.sha256(best_path.read_bytes()).hexdigest()
        summaries[condition] = {
            "best_epoch": best_epoch,
            "best_validation_hits": best_hits,
            "validation_count": len(validation_examples),
            "selected_validation_prediction_sha256": digest,
            "checkpoint": str(best_path.resolve()),
            "checkpoint_sha256": checkpoint_sha,
            "history": history,
        }
    model.load_state_dict(initial, strict=True)
    return {"seed": seed, "conditions": summaries}
