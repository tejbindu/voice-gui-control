"""Matched head-only distillation runs over cached spatial features."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from voice_control.bench import utc_now, write_json
from student_models.geometry import align_grid_probabilities


CONDITIONS = ("labels-only", "teacher-point", "teacher-point-spatial")


def patch_target_distribution(boxes: list[list[float]], width: int, height: int, grid_width: int, grid_height: int) -> torch.Tensor:
    """Assign normalized target mass by each grid cell's overlap with boxes."""
    xs0 = torch.arange(grid_width, dtype=torch.float32) * width / grid_width
    xs1 = xs0 + width / grid_width
    ys0 = torch.arange(grid_height, dtype=torch.float32) * height / grid_height
    ys1 = ys0 + height / grid_height
    target = torch.zeros((grid_height, grid_width), dtype=torch.float32)
    for x0, y0, x1, y1 in boxes:
        ox = (torch.minimum(xs1, torch.tensor(x1)) - torch.maximum(xs0, torch.tensor(x0))).clamp_min(0)
        oy = (torch.minimum(ys1, torch.tensor(y1)) - torch.maximum(ys0, torch.tensor(y0))).clamp_min(0)
        target += oy[:, None] * ox[None, :]
    if target.sum() <= 0:
        centers_x = (xs0 + xs1) / 2
        centers_y = (ys0 + ys1) / 2
        nearest = min(((float((centers_x[j] - (b[0] + b[2]) / 2) ** 2 + (centers_y[i] - (b[1] + b[3]) / 2) ** 2), i, j) for b in boxes for i in range(grid_height) for j in range(grid_width)))[1:]
        target[nearest[0], nearest[1]] = 1
    return target.flatten() / target.sum()


def _expected_point(probabilities: torch.Tensor, grid_width: int, grid_height: int) -> torch.Tensor:
    centers = torch.tensor([[(x + 0.5) / grid_width, (y + 0.5) / grid_height] for y in range(grid_height) for x in range(grid_width)], dtype=probabilities.dtype, device=probabilities.device)
    return probabilities @ centers


def run(features_path: Path, output_dir: Path, condition: str, config_path: Path, seed: int | None = None, overfit: int = 0) -> dict[str, Any]:
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    config = json.loads(config_path.read_text())
    settings = config["training"]
    seed = int(seed if seed is not None else settings["seeds"][0])
    random.seed(seed)
    torch.manual_seed(seed)
    payload = torch.load(features_path, map_location="cpu", weights_only=False)
    examples = payload["examples"]
    train_rows = [row for row in examples if row["split"] == "train"]
    validation_rows = [row for row in examples if row["split"] == "validation"]
    if overfit:
        train_rows = train_rows[:overfit]
        validation_rows = train_rows
    if not train_rows or not validation_rows:
        raise ValueError("Feature cache must contain nonempty train and validation splits")
    visual_dim = int(train_rows[0]["visual"].shape[-1])
    text_dim = int(train_rows[0]["text"].numel())
    # Identical RNG seed and architecture yield matched random initialization for each condition.
    torch.manual_seed(seed)
    model = torch.nn.ModuleDict({"visual": torch.nn.Linear(visual_dim + 2, 128), "text": torch.nn.Linear(text_dim, 128)})
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(settings["learning_rate"]), weight_decay=float(settings["weight_decay"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    epochs = int(settings.get("overfit_epochs", 100)) if overfit else int(settings["epochs"])
    batch_size = int(settings["effective_batch_size"])
    history: list[dict[str, Any]] = []
    best_hits, best_epoch = -1, None
    output_dir.mkdir(parents=True, exist_ok=True)

    def score(row: dict[str, Any], head: torch.nn.Module) -> torch.Tensor:
        visual = row["visual"].to(device).float()
        coords = row["coordinates"].to(device).float()
        text = row["text"].to(device).float()
        image_v = F.normalize(head["visual"](torch.cat((visual, coords), -1)), dim=-1)
        text_v = F.normalize(head["text"](text), dim=-1)
        return (image_v @ text_v) * 10

    def loss_for(row: dict[str, Any], head: torch.nn.Module) -> torch.Tensor:
        logits = score(row, head).float()
        target = row["label_distribution"].to(device).float()
        log_probs = F.log_softmax(logits, dim=0)
        loss = -(target * log_probs).sum()
        teacher = row.get("teacher")
        if teacher and teacher.get("point_hits_target") and condition in ("teacher-point", "teacher-point-spatial"):
            probs = log_probs.exp()
            predicted_point = _expected_point(probs, int(row["grid_width"]), int(row["grid_height"]))
            teacher_point = torch.tensor(teacher["point"], device=device, dtype=torch.float32)
            loss = loss + float(settings["point_loss_weight"]) * F.huber_loss(
                predicted_point, teacher_point, delta=float(settings["huber_delta"])
            )
            if condition == "teacher-point-spatial":
                teacher_probs = teacher["aligned_probabilities"].to(device).float().clamp_min(1e-8)
                loss = loss + float(settings["spatial_loss_weight"]) * F.kl_div(
                    log_probs, teacher_probs, reduction="sum"
                )
        return loss

    def mean_loss(rows: list[dict[str, Any]], head: torch.nn.Module) -> float:
        head.eval()
        with torch.no_grad():
            losses = [float(loss_for(row, head).cpu()) for row in rows]
        return sum(losses) / len(losses)

    initial_train_loss = mean_loss(train_rows, model) if overfit else None

    for epoch in range(epochs):
        order = list(range(len(train_rows)))
        random.Random(seed + epoch).shuffle(order)
        model.train()
        epoch_losses = []
        optimizer.zero_grad(set_to_none=True)
        for step, idx in enumerate(order):
            row = train_rows[idx]
            loss = loss_for(row, model)
            group_start = (step // batch_size) * batch_size
            group_size = min(batch_size, len(order) - group_start)
            (loss / group_size).backward()
            if (step + 1) % batch_size == 0 or step + 1 == len(order):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            epoch_losses.append(float(loss.detach().cpu()))
        model.eval()
        hits = 0
        with torch.no_grad():
            for row in validation_rows:
                prediction = int(score(row, model).argmax().item())
                label = row["label_distribution"]
                hits += int(float(label[prediction]) > 0)
        record = {"epoch": epoch + 1, "mean_train_loss": sum(epoch_losses) / len(epoch_losses), "validation_hits": hits, "validation_count": len(validation_rows)}
        history.append(record)
        if hits > best_hits:
            best_hits, best_epoch = hits, epoch + 1
            torch.save({"state_dict": model.state_dict(), "seed": seed, "condition": condition, "epoch": epoch + 1, "feature_cache": str(features_path)}, output_dir / "best-head.pt")
    overfit_check = None
    if overfit:
        final_train_loss = mean_loss(train_rows, model)
        final_checkpoint = output_dir / "overfit-final-head.pt"
        torch.save({"state_dict": model.state_dict(), "seed": seed, "condition": condition}, final_checkpoint)
        saved = torch.load(final_checkpoint, map_location=device, weights_only=False)
        reloaded = torch.nn.ModuleDict({"visual": torch.nn.Linear(visual_dim + 2, 128), "text": torch.nn.Linear(text_dim, 128)}).to(device)
        reloaded.load_state_dict(saved["state_dict"])
        reloaded.eval()
        model.eval()
        with torch.no_grad():
            predictions_before_reload = [int(score(row, model).argmax().item()) for row in train_rows]
            predictions_after_reload = [int(score(row, reloaded).argmax().item()) for row in train_rows]
        reload_match = predictions_before_reload == predictions_after_reload
        overfit_check = {
            "initial_train_loss": initial_train_loss,
            "final_train_loss": final_train_loss,
            "loss_fell": final_train_loss < initial_train_loss,
            "train_hits": sum(
                int(float(row["label_distribution"][prediction]) > 0)
                for row, prediction in zip(train_rows, predictions_before_reload)
            ),
            "train_count": len(train_rows),
            "reload_predictions_match": reload_match,
            "checkpoint": str(final_checkpoint),
            "passed": final_train_loss < initial_train_loss and reload_match,
        }
    eligible = sum(bool(row.get("teacher") and row["teacher"].get("point_hits_target")) for row in train_rows)
    result = {"created_at": utc_now(), "condition": condition, "seed": seed, "overfit_cases": overfit or None, "overfit_check": overfit_check, "train_count": len(train_rows), "validation_count": len(validation_rows), "best_epoch": best_epoch, "best_validation_hits": best_hits, "teacher_eligible": eligible, "teacher_eligible_fraction": eligible / len(train_rows), "history": history, "device": device, "checkpoint": str(output_dir / "best-head.pt"), "feature_cache": str(features_path)}
    write_json(output_dir / "summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/student_models.json"))
    parser.add_argument("--features", type=Path, required=True, help="Cached per-case visual/text features and targets")
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--overfit", type=int, default=0, help="Run a short memorization check on the first N training rows")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.overfit < 0:
        parser.error("--overfit must be nonnegative")
    output = args.output_dir or Path("runs/phase2") / f"train-{args.condition}-seed{args.seed or 690}-{int(time.time())}"
    print(json.dumps(run(args.features, output, args.condition, args.config, args.seed, args.overfit), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
