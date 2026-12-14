"""Train the native GUI-Actor pointer head from validated frozen features."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from voice_control.bench import write_json
from voice_control.models import _prepare_gui_actor_source
from student_models.build_data import read_jsonl, validate_manifest
from student_models.cache_pointer_features import _case_file

CONDITIONS = ("labels-only", "teacher-point", "teacher-point-spatial")


def _make_head(config: dict[str, Any], feature_dir: Path, device: str, dtype: torch.dtype) -> Any:
    source = config["teacher"]["source_revision"]
    _prepare_gui_actor_source({
        "repository": "https://github.com/microsoft/GUI-Actor.git",
        "revision": source,
        "checkout_path": "~/phase1/upstream/GUI-Actor",
    })
    modeling = importlib.import_module("gui_actor.modeling")
    initial = torch.load(feature_dir / "initial-pointer-head.pt", map_location="cpu", weights_only=False)
    state = initial["state_dict"]
    dimension = int(state["projection_enc.0.weight"].shape[1])
    head = modeling.VisionHead_MultiPatch(dimension, dimension).to(device=device, dtype=dtype)
    head.load_state_dict(state, strict=True)
    return head


def _read_case(feature_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    path = _case_file(feature_dir, row["case_id"])
    if not path.is_file():
        raise FileNotFoundError(f"Native pointer feature missing for {row['case_id']}: {path}")
    item = torch.load(path, map_location="cpu", weights_only=False)
    if item.get("case_id") != row["case_id"] or item.get("image_sha256") != row["sha256"] or item.get("split") != row["split"]:
        raise ValueError(f"Feature cache row does not match manifest for {row['case_id']}")
    if item["visual"].dtype != torch.float16 or item["query"].dtype != torch.float16:
        raise ValueError(f"Frozen pointer features must be float16 for {row['case_id']}")
    return item


def _scores(head: Any, item: dict[str, Any], device: str, dtype: torch.dtype) -> torch.Tensor:
    visual = item["visual"].to(device=device, dtype=dtype)
    query = item["query"].to(device=device, dtype=dtype)
    scores, _ = head(visual, query)
    probabilities = scores.float().reshape(-1)
    if probabilities.numel() != item["grid_width"] * item["grid_height"]:
        raise ValueError(f"Pointer score count does not match grid for {item['case_id']}")
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any() or float(probabilities.sum()) <= 0:
        raise ValueError(f"Native pointer returned invalid probabilities for {item['case_id']}")
    return probabilities / probabilities.sum()


def _decode(probabilities: torch.Tensor, item: dict[str, Any], decoder: Any) -> tuple[float, float]:
    grid = probabilities.detach().float().cpu().reshape(1, -1)
    _, centers, _, _ = decoder(
        grid, item["grid_width"], item["grid_height"],
        return_all_regions=True, rect_center=False,
    )
    if not centers:
        raise ValueError(f"Original GUI-Actor decoder returned no regions for {item['case_id']}")
    return float(centers[0][0]), float(centers[0][1])


def _point_hit(point: tuple[float, float], row: dict[str, Any]) -> bool:
    x, y = point[0] * int(row["width"]), point[1] * int(row["height"])
    return any(x1 <= x < x2 and y1 <= y < y2 for x1, y1, x2, y2 in row["valid_boxes"])


def _predict_epoch(head: Any, rows: list[dict[str, Any]], feature_dir: Path, decoder: Any, device: str, dtype: torch.dtype) -> tuple[int, list[tuple[float, float]]]:
    head.eval()
    points = []
    hits = 0
    with torch.inference_mode():
        for row in rows:
            item = _read_case(feature_dir, row)
            point = _decode(_scores(head, item, device, dtype), item, decoder)
            points.append(point)
            hits += int(_point_hit(point, row))
    return hits, points


def train(
    config_path: Path, feature_dir: Path, manifest_path: Path, output_dir: Path,
    condition: str, seed: int, epochs: int = 5, overfit: int = 0,
) -> dict[str, Any]:
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    config = json.loads(config_path.read_text())
    _prepare_gui_actor_source({
        "repository": "https://github.com/microsoft/GUI-Actor.git",
        "revision": config["teacher"]["source_revision"],
        "checkout_path": "~/phase1/upstream/GUI-Actor",
    })
    decoder = importlib.import_module("gui_actor.inference").get_prediction_region_point
    metadata = json.loads((feature_dir / "metadata.json").read_text())
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if metadata["identity"]["manifest_sha256"] != manifest_hash:
        raise ValueError("Feature cache manifest hash does not match the training manifest")
    if any(not record.get("passed") for record in metadata.get("parity", [])) or len(metadata.get("parity", [])) < 8:
        raise ValueError("Feature cache must pass eight native pointer-head parity rows before training")
    rows = read_jsonl(manifest_path)
    validate_manifest(rows, Path.cwd().resolve(), require_files=True)
    train_rows = sorted((row for row in rows if row["split"] == "train"), key=lambda row: row["case_id"])
    validation_rows = sorted((row for row in rows if row["split"] == "validation"), key=lambda row: row["case_id"])
    if len(train_rows) != 600 or len(validation_rows) != 120:
        raise ValueError(f"Expected 600/120 train/validation rows; got {len(train_rows)}/{len(validation_rows)}")
    if overfit:
        train_rows = train_rows[:overfit]
        validation_rows = train_rows
    if not train_rows or not validation_rows:
        raise ValueError("Training and validation rows must be nonempty")

    torch.manual_seed(seed)
    random.seed(seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise RuntimeError("Native GUI-Actor pointer-head training requires CUDA")
    train_head = _make_head(config, feature_dir, device, torch.float32)
    train_head.train()
    eval_head = _make_head(config, feature_dir, device, torch.float16)
    eval_head.eval()
    optimizer = torch.optim.AdamW(
        train_head.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    settings = config["training"]
    batch_size = int(settings["effective_batch_size"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_hits, best_epoch = -1, None
    history: list[dict[str, Any]] = []
    teacher_eligible = sum(_read_case(feature_dir, row)["teacher_eligible"] for row in train_rows)
    initial_train_loss = None

    def loss_components(item: dict[str, Any], head: Any = train_head) -> dict[str, torch.Tensor]:
        probabilities = _scores(head, item, device, torch.float32).clamp_min(1e-8)
        labels = item["label_distribution"].to(device=device, dtype=torch.float32)
        if labels.numel() != probabilities.numel() or not torch.isfinite(labels).all() or float(labels.sum()) <= 0:
            raise ValueError(f"Invalid target distribution for {item['case_id']}")
        labels = labels / labels.sum()
        label_loss = -(labels * probabilities.log()).sum()
        point_loss = probabilities.new_zeros(())
        spatial_loss = probabilities.new_zeros(())
        teacher = item["teacher_eligible"] and condition in ("teacher-point", "teacher-point-spatial")
        if teacher:
            gh, gw = int(item["grid_height"]), int(item["grid_width"])
            ys = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) / gh
            xs = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) / gw
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            centers = torch.stack((xx, yy), -1).reshape(-1, 2)
            predicted_point = probabilities.unsqueeze(0) @ centers
            teacher_point = item["teacher_point"].to(device=device, dtype=torch.float32).reshape(1, 2)
            point_loss = F.huber_loss(
                predicted_point, teacher_point, delta=float(settings["huber_delta"]),
            )
            if condition == "teacher-point-spatial":
                target_probability = item["teacher_probabilities"].to(device=device, dtype=torch.float32)
                if target_probability.numel() != probabilities.numel() or not torch.isfinite(target_probability).all() or (target_probability < 0).any():
                    raise ValueError(f"Invalid aligned teacher probabilities for {item['case_id']}")
                target_probability = target_probability / target_probability.sum().clamp_min(1e-12)
                spatial_loss = F.kl_div(
                    probabilities.log(), target_probability, reduction="sum",
                )
        weighted_point = point_loss * float(settings["point_loss_weight"])
        weighted_spatial = spatial_loss * float(settings["spatial_loss_weight"])
        loss = label_loss + weighted_point + weighted_spatial
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {condition} loss for {item['case_id']}")
        return {
            "label_unweighted": label_loss,
            "point_unweighted": point_loss,
            "spatial_unweighted": spatial_loss,
            "label_weighted": label_loss,
            "point_weighted": weighted_point,
            "spatial_weighted": weighted_spatial,
            "total": loss,
        }

    def loss_for(item: dict[str, Any]) -> torch.Tensor:
        return loss_components(item)["total"]

    def validation_snapshot() -> tuple[int, list[tuple[float, float]], str]:
        hits, points = _predict_epoch(eval_head, validation_rows, feature_dir, decoder, device, torch.float16)
        digest = hashlib.sha256(json.dumps(points, separators=(",", ":")).encode()).hexdigest()
        return hits, points, digest

    if overfit:
        train_head.eval()
        with torch.no_grad():
            initial_train_loss = sum(float(loss_for(_read_case(feature_dir, row)).cpu()) for row in train_rows) / len(train_rows)

    for epoch in range(epochs):
        order = list(range(len(train_rows)))
        random.Random(seed + epoch).shuffle(order)
        train_head.train()
        epoch_components: dict[str, list[float]] = {name: [] for name in (
            "label_unweighted", "point_unweighted", "spatial_unweighted",
            "label_weighted", "point_weighted", "spatial_weighted", "total",
        )}
        diagnostic_gradients: dict[str, float] | None = None
        optimizer.zero_grad(set_to_none=True)
        for step, index in enumerate(order):
            item = _read_case(feature_dir, train_rows[index])
            components = loss_components(item)
            loss = components["total"]
            group_start = (step // batch_size) * batch_size
            group_size = min(batch_size, len(order) - group_start)
            (loss / group_size).backward()
            if step == 0:
                squared_norm = sum(
                    float(parameter.grad.detach().float().norm().square().cpu())
                    for parameter in train_head.parameters() if parameter.grad is not None
                )
                diagnostic_gradients = {"pointer_head_l2": math.sqrt(squared_norm)}
            for name, value in components.items():
                epoch_components[name].append(float(value.detach().cpu()))
            if (step + 1) % batch_size == 0 or step + 1 == len(order):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        train_head.eval()
        # Validation uses the same FP16 head and original region decoder as deployment.
        eval_head.load_state_dict({key: value.detach().to(dtype=torch.float16) for key, value in train_head.state_dict().items()}, strict=True)
        validation_hits, validation_points, validation_digest = validation_snapshot()
        record = {
            "epoch": epoch + 1,
            "mean_train_loss": sum(epoch_components["total"]) / len(epoch_components["total"]),
            "train_loss_components": {
                name: sum(values) / len(values) if values else 0.0
                for name, values in epoch_components.items()
            },
            "teacher_eligible_rows": teacher_eligible,
            "gradient_norms_first_microstep": diagnostic_gradients,
            "validation_hits": validation_hits,
            "validation_count": len(validation_rows),
            "validation_prediction_sha256": validation_digest,
        }
        history.append(record)
        print(
            f"Epoch {epoch + 1}/{epochs}: train_loss={record['mean_train_loss']:.6f}, "
            f"validation_hits={validation_hits}/{len(validation_rows)}",
            flush=True,
        )
        if validation_hits > best_hits:
            best_hits, best_epoch = validation_hits, epoch + 1
            saved = {
                "state_dict": {key: value.detach().cpu() for key, value in train_head.state_dict().items()},
                "condition": condition, "seed": seed, "epoch": epoch + 1,
                "candidate": metadata["identity"]["candidate"],
                "feature_manifest_sha256": manifest_hash,
                "pruning_metadata_sha256": metadata["identity"]["pruning_metadata_sha256"],
                "feature_cache": str(feature_dir.resolve()),
                "score_kind": "probabilities",
                "selected_validation_prediction_sha256": validation_digest,
                "selected_validation_predictions": validation_points,
            }
            torch.save(saved, output_dir / "best-head.pt")

    if best_epoch is None:
        raise RuntimeError("Training produced no validation checkpoint")
    best_file = torch.load(output_dir / "best-head.pt", map_location="cpu", weights_only=False)
    reloaded_head = _make_head(config, feature_dir, device, torch.float16)
    reloaded_head.load_state_dict(best_file["state_dict"], strict=True)
    saved_hits, saved_points = _predict_epoch(reloaded_head, validation_rows, feature_dir, decoder, device, torch.float16)
    selected_points = [tuple(point) for point in best_file["selected_validation_predictions"]]
    predictions_match = saved_points == selected_points
    saved_prediction_digest = hashlib.sha256(json.dumps(saved_points, separators=(",", ":")).encode()).hexdigest()
    overfit_check = None
    if overfit:
        final_train_loss = 0.0
        train_head.eval()
        with torch.no_grad():
            final_train_loss = sum(float(loss_for(_read_case(feature_dir, row)).cpu()) for row in train_rows) / len(train_rows)
        overfit_check = {
            "initial_train_loss": initial_train_loss,
            "final_train_loss": final_train_loss,
            "loss_fell": final_train_loss < float(initial_train_loss),
            "reloaded_validation_predictions_match": predictions_match,
            "passed": final_train_loss < float(initial_train_loss) and predictions_match,
        }
    result = {
        "condition": condition, "seed": seed, "candidate": metadata["identity"]["candidate"],
        "train_count": len(train_rows), "validation_count": len(validation_rows),
        "teacher_eligible_training_rows": teacher_eligible,
        "best_epoch": best_epoch, "best_validation_hits": best_hits,
        "reloaded_best_validation_hits": saved_hits,
        "reloaded_predictions_match_best_state": predictions_match,
        "selected_validation_prediction_sha256": best_file["selected_validation_prediction_sha256"],
        "reloaded_validation_prediction_sha256": saved_prediction_digest,
        "epochs": history, "overfit_check": overfit_check,
        "feature_manifest_sha256": manifest_hash,
        "teacher_cache_sha256": metadata["identity"]["teacher_cache_sha256"],
        "feature_cache": str(feature_dir.resolve()),
        "checkpoint": str((output_dir / "best-head.pt").resolve()),
        "checkpoint_sha256": hashlib.sha256((output_dir / "best-head.pt").read_bytes()).hexdigest(),
    }
    write_json(output_dir / "summary.json", result)
    if overfit and not overfit_check["passed"]:
        raise RuntimeError(f"16-example head memorization check failed: {overfit_check}")
    if not predictions_match or saved_prediction_digest != best_file["selected_validation_prediction_sha256"]:
        raise RuntimeError("Freshly reloaded checkpoint differs from selected in-memory validation predictions")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase2-pruned-accuracy-recovery.json"))
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("fixtures/phase2/training-manifest.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, default=690)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--overfit", type=int, default=0)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    epochs = args.epochs if args.epochs is not None else int(config["training"]["epochs"])
    print(json.dumps(train(args.config, args.features, args.manifest, args.output_dir, args.condition, args.seed, epochs, args.overfit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
