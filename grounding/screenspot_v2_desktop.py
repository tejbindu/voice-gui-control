"""Matched ScreenSpot-v2 Desktop evaluation helpers for GUI-Actor 2B."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SHARED_TRANSFORM_PATH = ROOT.parent.parent / "final_project_backup/voice-gui-control/runs/phase3/screenspot-v2-desktop/code/screenspot_transform.py"


def shared_transform():
    import importlib.util
    import sys
    cached = sys.modules.get("_screenspot_transform_shared")
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location("_screenspot_transform_shared", SHARED_TRANSFORM_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Shared ScreenSpot transform helper is unavailable: {SHARED_TRANSFORM_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prepare_canvas(source: Image.Image):
    """Use the exact predeclared shared ScreenSpot-v2 transform helper."""
    return shared_transform().transform_image(source)


def score_source_point(point: tuple[float, float] | list[float], transform: Any,
                       bbox_xywh: list[float] | tuple[float, ...]) -> dict[str, Any]:
    """Map normalized canvas point to original pixels; source box is [x,y,w,h]."""
    mapper = shared_transform()
    x, y, valid = mapper.canvas_normalized_to_source(float(point[0]), float(point[1]), transform)
    bx, by, bw, bh = map(float, bbox_xywh)
    hit = bool(valid and mapper.source_box_hit(x, y, [[bx, by, bx + bw, by + bh]]))
    source_w, source_h = transform.source_width, transform.source_height
    return {"canvas_point_normalized": [float(point[0]), float(point[1])],
            "source_point_pixels": [x, y] if valid else [None, None],
            "source_point_normalized": [x / source_w, y / source_h] if valid else [None, None],
            "valid_source_region": valid, "hit": bool(hit)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_official_cases(manifest: Path, annotations: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    official = json.loads(annotations.read_text())
    if len(rows) != 334 or len(official) != 334:
        raise ValueError("Pinned official Desktop split and transformed manifest must contain all 334 cases")
    for i, (row, source) in enumerate(zip(rows, official)):
        if row.get("annotation_index") != i or row.get("official_annotation_fields") != source:
            raise ValueError(f"Transformed manifest differs from official annotation row {i}")
        if row.get("dataset_revision") != "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c":
            raise ValueError(f"Wrong official ScreenSpot-v2 dataset revision at row {i}")
        if row.get("target_type") not in {"text", "icon"} or row.get("platform") not in {"windows", "macos", "shop"}:
            raise ValueError(f"Unexpected official category/platform at row {i}")
        x, y, w, h = map(float, row["source_bbox_xywh"])
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            raise ValueError(f"Malformed official source-space box at row {i}")
    return rows


def summarize(case_rows: list[dict[str, Any]], model_names: list[str]) -> dict[str, Any]:
    """Matched complete-case accuracy, paired effects, and teacher retention."""
    n = len(case_rows)
    dense_hits = [bool(r["models"]["dense-frozen"]["hit"]) for r in case_rows]
    out: dict[str, Any] = {"cases": n, "arms": {}}
    # Cluster duplicate filenames that carry identical image bytes into one
    # screenshot family using the verified source SHA-256.
    families = sorted({r["image_sha256"] for r in case_rows})

    def clustered_delta(left: str, right: str, seed: int) -> dict[str, Any]:
        deltas = {fam: [int(bool(r["models"][left]["hit"])) - int(bool(r["models"][right]["hit"]))
                        for r in case_rows if r["image_sha256"] == fam] for fam in families}
        observed = sum(sum(v) for v in deltas.values()) / n
        rng = random.Random(seed)
        samples = []
        for _ in range(2000):
            draw = [rng.choice(families) for _ in families]
            values = [value for fam in draw for value in deltas[fam]]
            samples.append(sum(values) / len(values))
        samples.sort()
        return {"delta_hits": round(observed * n), "delta_pp": 100 * observed,
                "wins": sum(v > 0 for vals in deltas.values() for v in vals),
                "losses": sum(v < 0 for vals in deltas.values() for v in vals),
                "ties": sum(v == 0 for vals in deltas.values() for v in vals),
                "screenshot_family_cluster_bootstrap_95_ci_pp": [100 * samples[49], 100 * samples[1949]],
                "bootstrap_replicates": len(samples), "screenshot_families": len(families)}
    for name in model_names:
        hits = [bool(r["models"][name]["hit"]) for r in case_rows]
        rec = {"hits": sum(hits), "total": n, "accuracy": sum(hits) / n if n else None}
        if name != "dense-frozen":
            for ref in ("dense-frozen", "compact-40-untrained"):
                wins = losses = ties = 0
                for row in case_rows:
                    a, b = bool(row["models"][name]["hit"]), bool(row["models"][ref]["hit"])
                    wins += int(a and not b)
                    losses += int(b and not a)
                    ties += int(a == b)
                rec[f"vs_{ref}"] = {"delta_hits": wins - losses, "delta_pp": 100 * (wins - losses) / n if n else None,
                                    "wins": wins, "ties": ties, "losses": losses,
                                    "family_bootstrap": clustered_delta(name, ref, 690)}
            teacher_n = sum(dense_hits)
            rec["teacher_correct_retention"] = {"hits": sum(h for h, t in zip(hits, dense_hits) if t),
                                                 "teacher_correct_cases": teacher_n,
                                                 "rate": sum(h for h, t in zip(hits, dense_hits) if t) / teacher_n if teacher_n else None}
        out["arms"][name] = rec
    out["teacher-point-spatial_vs_teacher-point"] = clustered_delta("teacher-point-spatial", "teacher-point", 1690)
    # Official task category and platform breakdowns use the same case rows.
    for field in ("data_type", "data_source"):
        out[field] = {}
        for value in sorted({r[field] for r in case_rows}):
            subset = [r for r in case_rows if r[field] == value]
            groups = {}
            for name in model_names:
                hits = sum(bool(r["models"][name]["hit"]) for r in subset)
                groups[name] = {"hits": hits, "total": len(subset), "accuracy": hits / len(subset)}
                if name != "dense-frozen":
                    for ref in ("dense-frozen", "compact-40-untrained"):
                        wins = sum(bool(r["models"][name]["hit"]) and not bool(r["models"][ref]["hit"]) for r in subset)
                        losses = sum(bool(r["models"][ref]["hit"]) and not bool(r["models"][name]["hit"]) for r in subset)
                        groups[name][f"vs_{ref}"] = {"delta_hits": wins - losses,
                                                     "delta_pp": 100 * (wins - losses) / len(subset),
                                                     "wins": wins, "ties": len(subset) - wins - losses,
                                                     "losses": losses}
            out[field][value] = groups
    return out


def load_arm_state(trial: Any, checkpoint: Path) -> tuple[str, str]:
    import torch
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    arm = checkpoint.parent.name
    if (saved.get("format") != "phase3-40pct-native-token-distillation-v1"
            or saved.get("condition") != arm or saved.get("budget") != "40%"
            or saved.get("seed") != 690
            or saved.get("trainable_scope") != "final_retained_vision_block+native_pointer_head"):
        raise ValueError(f"Checkpoint is not the approved matched 40% arm: {checkpoint}")
    trial.model.visual.blocks[-1].load_state_dict(saved["vision_block"], strict=True)
    trial.model.multi_patch_pointer_head.load_state_dict(saved["pointer_head"], strict=True)
    modules = (trial.model.visual.blocks[-1], trial.model.multi_patch_pointer_head)
    if any(p.dtype != torch.float16 for module in modules for p in module.parameters()):
        raise RuntimeError("Trainable module load changed the explicit FP16 inference dtype")
    if not all(torch.isfinite(p).all() for module in modules for p in module.parameters()):
        raise RuntimeError(f"Non-finite weights after loading {arm}")
    tensor_digest = hashlib.sha256()
    for module in modules:
        for key, tensor in sorted(module.state_dict().items()):
            tensor_digest.update(key.encode())
            tensor_digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return sha256(checkpoint), tensor_digest.hexdigest()


def self_test() -> dict[str, Any]:
    # Identity, center padding/inverse map, and source-space box boundary rules.
    native = Image.new("RGB", (1280, 720), (17, 31, 47))
    native_out, ident = prepare_canvas(native)
    assert ident.no_op and native_out.tobytes() == native.tobytes()
    wide = Image.new("RGB", (1600, 900), (255, 0, 0))
    canvas, trans = prepare_canvas(wide)
    assert canvas.size == (1280, 720) and trans.resized_width == 1280 and trans.resized_height == 720
    pred = score_source_point((0.5, 0.5), trans, [790, 440, 40, 20])
    assert pred["valid_source_region"] and pred["hit"] and abs(pred["source_point_pixels"][0] - 800) < 1e-8
    tall = Image.new("RGB", (900, 1600))
    _, tall_t = prepare_canvas(tall)
    pad_point = score_source_point((0.01, 0.5), tall_t, [0, 0, 900, 1600])
    assert not pad_point["valid_source_region"] and not pad_point["hit"]
    edge = score_source_point((0.5, 0.5), ident, [640, 360, 1, 1])
    assert edge["hit"]
    miss = score_source_point((0.5, 0.5), ident, [641, 360, 10, 10])
    assert not miss["hit"]
    return {"status": "passed", "checks": ["native_noop", "aspect_fit_inverse", "pad_is_miss", "source_box_hit", "source_box_miss"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-self-test", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--data-status", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick-count", type=int, default=8,
                        help="Measured prefix for paid-runtime estimate and model parity before full scoring")
    args = parser.parse_args()
    if args.cpu_self_test:
        print(json.dumps(self_test(), indent=2))
        return
    if not all((args.run, args.data_status, args.config, args.output)):
        parser.error("model evaluation requires --run --data-status --config --output")
    import torch
    from grounding.token_pruning_forward import Trial, fast_select
    from grounding.train_token_spatial_distillation import CHECKPOINT_REVISION, KEEP_GROUPS, SOURCE_REVISION

    data_status = json.loads(args.data_status.read_text())
    if data_status.get("status") != "ready" or data_status.get("case_count") != 334:
        raise RuntimeError("Official Desktop data status is not ready for all 334 cases")
    data_root = args.data_status.resolve().parent
    manifest = data_root / "manifests/desktop-evaluation.jsonl"
    annotations = data_root / "raw/screenspot_desktop_v2.json"
    hashes = data_status["input_hashes"]
    if sha256(manifest) != hashes["desktop_manifest_sha256"]:
        raise ValueError("Desktop case manifest hash differs from the ready status")
    if sha256(annotations) != hashes["official_annotation_sha256"]:
        raise ValueError("Official Desktop annotation hash differs from the ready status")
    if hashes["official_annotation_sha256"] != "96f494e0b28eead9187c67794b02bde63350b9cb753acc5fc0384fa77c7182a4":
        raise ValueError("Official annotation bytes do not match the audited OS-Copilot Desktop release")
    cases = read_official_cases(manifest, annotations)
    images_dir = data_root / "images"
    canvas_dir = data_root / "canvas-1280x720"
    transform_module = shared_transform()
    # Verify source bytes, cached canvas bytes, and transform metadata before model load.
    case_rows = []
    transforms = []
    for idx, item in enumerate(cases):
        filename = item["image_filename"]
        image_path, canvas_path = images_dir / filename, canvas_dir / filename
        if sha256(image_path) != item["source_image_sha256"]:
            raise ValueError(f"Source image hash mismatch for {item['case_id']}")
        if sha256(canvas_path) != item["canvas_image_sha256"]:
            raise ValueError(f"Canvas image hash mismatch for {item['case_id']}")
        with Image.open(image_path) as src:
            original = ImageOps.exif_transpose(src).convert("RGB")
            expected_canvas, transform = prepare_canvas(original)
        with Image.open(canvas_path) as src_canvas:
            cached_canvas = src_canvas.convert("RGB")
        if expected_canvas.size != cached_canvas.size or expected_canvas.tobytes() != cached_canvas.tobytes():
            raise ValueError(f"Cached canvas bytes differ from shared transform for {item['case_id']}")
        normalized_transform = json.loads(json.dumps(transform.to_dict()))
        if normalized_transform != item["transform"]:
            raise ValueError(f"Transform metadata differs from ready manifest for {item['case_id']}")
        annotation = item["official_annotation_fields"]
        bx, by, bw, bh = map(float, annotation["bbox"])
        if bx + bw > original.width + 1e-4 or by + bh > original.height + 1e-4:
            raise ValueError(f"Official source-space box exceeds its image at {item['case_id']}")
        row = {**annotation, "case_id": item["case_id"], "image_sha256": item["source_image_sha256"],
               "canvas_image_sha256": item["canvas_image_sha256"],
               "source_width": original.width, "source_height": original.height,
               "platform": item["platform"], "transform": normalized_transform, "models": {}}
        case_rows.append(row)
        transforms.append(transform)
    config = json.loads(args.config.read_text())
    if config["revision"] != CHECKPOINT_REVISION or config["source_revision"] != SOURCE_REVISION:
        raise ValueError("Base checkpoint/source revision differs from the pinned model")
    trial = Trial(config, keep_count=KEEP_GROUPS)
    if trial.adapter.revision != CHECKPOINT_REVISION or trial.adapter.source_revision != SOURCE_REVISION:
        raise ValueError("Loaded teacher/checkpoint source does not match pinned identity")
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(repo_id=config["id"], revision=config["revision"],
                                      cache_dir=config.get("cache_dir"), local_files_only=True))
    base_weight_sha = sha256(snapshot / "model.safetensors")
    base_config_sha = sha256(snapshot / "config.json")
    if base_weight_sha != "63c798ba4fe73c9a92c4d15fa58ca9739774d83bfcd7911d5d2c58310fbd9146" or base_config_sha != "9257be0c7c2905e7c073f1e488815f4d707535db8ab3c5f5b38c6e790a0b2da4":
        raise ValueError("Hydrated full-depth checkpoint bytes are not the verified pinned checkpoint")
    run = args.run.resolve()
    arms = ["dense-frozen", "compact-40-untrained", "labels-only", "teacher-point", "teacher-point-spatial"]
    checkpoints = {name: run / name / "best.pt" for name in arms[2:]}
    checkpoint_hashes = {name: sha256(path) for name, path in checkpoints.items()}
    base_block = copy.deepcopy(trial.model.visual.blocks[-1].state_dict())
    base_head = copy.deepcopy(trial.model.multi_patch_pointer_head.state_dict())
    # Restore pristine module tensors exactly once per condition, then score its
    # whole matched case set. The adapter/custom parity probe is separate and small.
    parity_rows = []
    def module_digest() -> str:
        digest = hashlib.sha256()
        for module in (trial.model.visual.blocks[-1], trial.model.multi_patch_pointer_head):
            for key, tensor in sorted(module.state_dict().items()):
                digest.update(key.encode())
                digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    pristine_module_digest = module_digest()

    for idx in range(min(8, len(cases))):
        item, row = cases[idx], case_rows[idx]
        annotation = item["official_annotation_fields"]
        with Image.open(canvas_dir / item["image_filename"]) as src:
            canvas = src.convert("RGB")
        adapter = trial.student.predict(canvas, annotation["instruction"])
        custom = trial._forward(canvas, annotation["instruction"], None)
        adapter_scores = torch.as_tensor(adapter["patch_scores"], dtype=torch.float32).flatten()
        custom_scores = custom["scores"].detach().float().cpu().flatten()
        score_err = float((adapter_scores - custom_scores).abs().max())
        point_err = max(abs(float(adapter["x"]) - custom["point"][0]),
                        abs(float(adapter["y"]) - custom["point"][1]))
        parity_rows.append({"case_id": row["case_id"], "max_score_delta": score_err, "point_delta": point_err})
        if score_err > 2e-4 or point_err > 1e-6:
            raise RuntimeError(f"All-token adapter/custom parity failed for {row['case_id']}")
    import time
    started = time.perf_counter()
    condition_digests: dict[str, str] = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial_path = args.output.parent / "per-prediction-order.jsonl"
    partial_path.write_text("")
    partial_stream = partial_path.open("a")

    def save_prediction(case_row: dict[str, Any], model_name: str) -> None:
        partial_stream.write(json.dumps({"case_id": case_row["case_id"],
                                        "img_filename": case_row["img_filename"],
                                        "data_type": case_row["data_type"],
                                        "data_source": case_row["data_source"],
                                        "model": model_name,
                                        **case_row["models"][model_name]}, sort_keys=True) + "\n")
        partial_stream.flush()

    for name in arms:
        trial.model.visual.blocks[-1].load_state_dict(base_block, strict=True)
        trial.model.multi_patch_pointer_head.load_state_dict(base_head, strict=True)
        if name in checkpoints:
            load_arm_state(trial, checkpoints[name])
        active_module_digest = module_digest()
        condition_digests[name] = active_module_digest
        if name in ("dense-frozen", "compact-40-untrained") and active_module_digest != pristine_module_digest:
            raise AssertionError("Untrained control weights differ from restored pristine initialization")
        for idx in range(min(args.quick_count, len(cases))):
            item, row = cases[idx], case_rows[idx]
            annotation = item["official_annotation_fields"]
            with Image.open(canvas_dir / item["image_filename"]) as src:
                canvas = src.convert("RGB")
            transform = transforms[idx]
            ids = None
            if name != "dense-frozen":
                ids, _ = fast_select(canvas, KEEP_GROUPS)
                if len(ids) != 478 or len(set(ids)) != 478 or ids != sorted(ids):
                    raise RuntimeError(f"40% selector support invalid for {row['case_id']}")
            with torch.inference_mode():
                prediction = trial._forward(canvas, annotation["instruction"], ids)
            if name == "compact-40-untrained" and trial.last_execution.get("vision_merge_groups_executed") != 478:
                raise RuntimeError("Compact control did not execute exactly 478 visual groups")
            if name != "dense-frozen":
                expected_shape = {"vision_merge_groups_executed": 478,
                                  "vision_patch_tokens_executed": 1912,
                                  "full_visual_placeholders": 1196,
                                  "language_visual_tokens_executed": 478}
                if any(trial.last_execution.get(k) != v for k, v in expected_shape.items()):
                    raise RuntimeError(f"Unexpected compact execution accounting for {row['case_id']}: {trial.last_execution}")
                for previous in row["models"].values():
                    if previous["original_grid_ids"] is not None and previous["original_grid_ids"] != ids:
                        raise RuntimeError(f"40% support differs across conditions at {row['case_id']}")
            scored = score_source_point(prediction["point"], transform, annotation["bbox"])
            row["models"][name] = {**scored, "original_grid_ids": ids,
                                    "retained_group_count": len(ids) if ids is not None else 1196,
                                    "execution": dict(trial.last_execution),
                                    "checkpoint_sha256": checkpoint_hashes.get(name, base_weight_sha)}
            save_prediction(row, name)
            if idx == 0 or idx + 1 == min(args.quick_count, len(cases)):
                print(f"{name}: {idx + 1}/{len(cases)}", flush=True)
    elapsed = time.perf_counter() - started
    prologue_forwards = min(args.quick_count, len(cases)) * len(arms)
    estimate = elapsed / max(1, prologue_forwards) * len(cases) * len(arms)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runtime = {"quick_cases_per_arm": min(args.quick_count, len(cases)),
               "measured_five_model_forwards": prologue_forwards, "elapsed_seconds": elapsed,
               "estimated_total_seconds": estimate, "gpu_hours_estimate": estimate / 3600,
               "full_set_forwards": len(cases) * len(arms)}
    (args.output.parent / "runtime-estimate.json").write_text(json.dumps(runtime, indent=2) + "\n")
    if estimate > 3000:
        raise RuntimeError(f"Projected run time {estimate:.0f}s exceeds the bounded GPU session; keep only the reproducible prologue")
    for name in arms:
        trial.model.visual.blocks[-1].load_state_dict(base_block, strict=True)
        trial.model.multi_patch_pointer_head.load_state_dict(base_head, strict=True)
        if name in checkpoints:
            load_arm_state(trial, checkpoints[name])
        for idx in range(min(args.quick_count, len(cases)), len(cases)):
            item, row = cases[idx], case_rows[idx]
            annotation = item["official_annotation_fields"]
            with Image.open(canvas_dir / item["image_filename"]) as src:
                canvas = src.convert("RGB")
            transform = transforms[idx]
            ids = None if name == "dense-frozen" else fast_select(canvas, KEEP_GROUPS)[0]
            if ids is not None:
                for previous in row["models"].values():
                    if previous["original_grid_ids"] is not None and previous["original_grid_ids"] != ids:
                        raise RuntimeError(f"40% support differs across conditions at {row['case_id']}")
            with torch.inference_mode():
                prediction = trial._forward(canvas, annotation["instruction"], ids)
            if name != "dense-frozen":
                expected_shape = {"vision_merge_groups_executed": 478,
                                  "vision_patch_tokens_executed": 1912,
                                  "full_visual_placeholders": 1196,
                                  "language_visual_tokens_executed": 478}
                if any(trial.last_execution.get(k) != v for k, v in expected_shape.items()):
                    raise RuntimeError(f"Unexpected compact execution accounting for {row['case_id']}: {trial.last_execution}")
            scored = score_source_point(prediction["point"], transform, annotation["bbox"])
            row["models"][name] = {**scored, "original_grid_ids": ids,
                                    "retained_group_count": len(ids) if ids is not None else 1196,
                                    "execution": dict(trial.last_execution),
                                    "checkpoint_sha256": checkpoint_hashes.get(name, base_weight_sha)}
            save_prediction(row, name)
            if (idx + 1) % 20 == 0 or idx + 1 == len(cases):
                print(f"{name}: {idx + 1}/{len(cases)}", flush=True)
    names = arms
    result = {"status": "complete", "manifest_sha256": sha256(manifest), "case_count": len(case_rows),
              "base_checkpoint": {"revision": CHECKPOINT_REVISION, "source_revision": SOURCE_REVISION,
                                  "weights_sha256": base_weight_sha, "config_sha256": base_config_sha},
              "arm_checkpoint_sha256": checkpoint_hashes, "condition_module_tensor_sha256": condition_digests,
              "pristine_module_tensor_sha256": pristine_module_digest,
              "all_token_adapter_custom_parity": parity_rows,
              "runtime_estimate": runtime, "summary": summarize(case_rows, names), "preprocessing": "matched deterministic centered Lanczos aspect-fit canvas; native screenshots pixel-identical; exact inverse map",
              "cases": case_rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial_stream.close()
    (args.output.parent / "per-case.jsonl").write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in case_rows))
    (args.output.parent / "summary.json").write_text(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2) + "\n")
    result.pop("cases")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
