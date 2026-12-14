#!/usr/bin/env python3
"""Image-only, matched-budget patch survival audit for authorized dev fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageStat


GRID_W, GRID_H = 46, 26
CELL_COUNT = GRID_W * GRID_H
BUDGETS = (("full", CELL_COUNT), ("75_percent", 897), ("50_percent", 598), ("25_percent", 299))
SECTOR_COLS, SECTOR_ROWS = 8, 5
PHASE3_MANIFEST = Path("fixtures/phase3/ubuntu-dev-manifest.jsonl")
PHASE2_MANIFEST = Path("fixtures/phase2/real-app-dev-manifest.jsonl")
PHASE2_PAIRS = Path("runs/phase3/pruning-triage/diagnostics/command-swap-pairs.jsonl")
PHASE2_CONFIG = Path("configs/phase2-pruned-accuracy-recovery.json")
PHASE3_CONFIG = Path("configs/phase2-pruned-accuracy-recovery.json")
REFERENCE_REQUESTS = Path(
    "runs/phase3/gui-actor-ubuntu/"
    "eval-actor-fp16-1280x720-latency-20261206T004049Z-d93144/requests.jsonl"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dump_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def cell_edges(index: int, length: int, count: int) -> tuple[float, float]:
    return index * length / count, (index + 1) * length / count


def cell_pixel_edges(index: int, length: int, count: int) -> tuple[int, int]:
    return index * length // count, (index + 1) * length // count


def grid_cells(image: Image.Image) -> list[dict[str, Any]]:
    width, height = image.size
    cells: list[dict[str, Any]] = []
    means: list[tuple[float, float, float]] = []
    textures: list[float] = []
    for row in range(GRID_H):
        y0, y1 = cell_pixel_edges(row, height, GRID_H)
        for col in range(GRID_W):
            x0, x1 = cell_pixel_edges(col, width, GRID_W)
            stat = ImageStat.Stat(image.crop((x0, y0, x1, y1)))
            index = row * GRID_W + col
            means.append(tuple(stat.mean[:3]))
            # Mean per-channel standard deviation: a cheap, deterministic texture score.
            textures.append(sum(stat.stddev[:3]) / 3.0)
            cells.append({
                "index": index,
                "row": row,
                "column": col,
                "pixel_bounds": [x0, y0, x1, y1],
            })

    for cell in cells:
        row, col, index = cell["row"], cell["column"], cell["index"]
        neighbors = []
        for nr, nc in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= nr < GRID_H and 0 <= nc < GRID_W:
                neighbors.append(means[nr * GRID_W + nc])
        redundancy = sum(
            sum(abs(means[index][channel] - other[channel]) for channel in range(3)) / 3.0
            for other in neighbors
        ) / len(neighbors)
        cell["image_score"] = textures[index] + redundancy
    return cells


def uniform_farthest_order() -> tuple[list[int], list[float], list[int]]:
    """Image-independent maximin ordering; ties are broken by original row-major ID."""
    centers = [
        ((col + 0.5) * 1280 / GRID_W, (row + 0.5) * 720 / GRID_H)
        for row in range(GRID_H)
        for col in range(GRID_W)
    ]
    center_x, center_y = 640.0, 360.0
    first = min(
        range(CELL_COUNT),
        key=lambda i: ((centers[i][0] - center_x) ** 2 + (centers[i][1] - center_y) ** 2, i),
    )
    order = [first]
    priorities = [float("inf")]
    tie_counts = [1]
    chosen = {first}
    nearest = [
        (x - centers[first][0]) ** 2 + (y - centers[first][1]) ** 2
        for x, y in centers
    ]
    while len(order) < CELL_COUNT:
        best = max(nearest[i] for i in range(CELL_COUNT) if i not in chosen)
        tied = [
            i for i in range(CELL_COUNT)
            if i not in chosen and math.isclose(nearest[i], best, rel_tol=1e-12, abs_tol=1e-9)
        ]
        picked = min(tied)
        order.append(picked)
        priorities.append(best)
        tie_counts.append(len(tied))
        chosen.add(picked)
        px, py = centers[picked]
        for i, (x, y) in enumerate(centers):
            if i not in chosen:
                nearest[i] = min(nearest[i], (x - px) ** 2 + (y - py) ** 2)
    return order, priorities, tie_counts


def sector_members() -> list[list[int]]:
    sectors = [[] for _ in range(SECTOR_COLS * SECTOR_ROWS)]
    for index in range(CELL_COUNT):
        row, col = divmod(index, GRID_W)
        sx = min(SECTOR_COLS - 1, col * SECTOR_COLS // GRID_W)
        sy = min(SECTOR_ROWS - 1, row * SECTOR_ROWS // GRID_H)
        sectors[sy * SECTOR_COLS + sx].append(index)
    return sectors


SECTORS = sector_members()


def proportional_quotas(budget: int) -> list[int]:
    exact = [budget * len(sector) / CELL_COUNT for sector in SECTORS]
    quotas = [math.floor(value) for value in exact]
    remainder = budget - sum(quotas)
    ranked = sorted(range(len(SECTORS)), key=lambda i: (-(exact[i] - quotas[i]), i))
    for index in ranked[:remainder]:
        quotas[index] += 1
    assert sum(quotas) == budget
    return quotas


def redundancy_select(cells: list[dict[str, Any]], budget: int) -> tuple[set[int], dict[str, int]]:
    """Select high-activity cells within fixed image-space sectors; never reads labels."""
    selected: set[int] = set()
    tied_cells = tie_breaks = 0
    by_id = {cell["index"]: cell for cell in cells}
    for members, quota in zip(SECTORS, proportional_quotas(budget)):
        if quota == 0:
            continue
        ranked = sorted(members, key=lambda i: (-by_id[i]["image_score"], i))
        selected.update(ranked[:quota])
        if quota < len(ranked):
            cutoff = by_id[ranked[quota - 1]]["image_score"]
            tied = [
                i for i in ranked
                if math.isclose(by_id[i]["image_score"], cutoff, rel_tol=0.0, abs_tol=1e-9)
            ]
            strictly_higher = sum(by_id[i]["image_score"] > cutoff + 1e-9 for i in ranked)
            selected_from_tie = quota - strictly_higher
            if len(tied) > 1:
                tied_cells += len(tied)
                if selected_from_tie < len(tied):
                    tie_breaks += 1
    assert len(selected) == budget
    return selected, {"cutoff_tie_cells": tied_cells, "cutoff_tie_breaks": tie_breaks}


def target_assignment(box: list[float], selected: set[int], width: int, height: int) -> dict[str, Any]:
    x0, y0, x1, y1 = map(float, box)
    overlap_cells = 0
    retained_cells = 0
    retained_overlap_area = 0.0
    center_cells = 0
    for row in range(GRID_H):
        cy0, cy1 = cell_edges(row, height, GRID_H)
        oy = max(0.0, min(y1, cy1) - max(y0, cy0))
        for col in range(GRID_W):
            cx0, cx1 = cell_edges(col, width, GRID_W)
            ox = max(0.0, min(x1, cx1) - max(x0, cx0))
            index = row * GRID_W + col
            if ox > 0 and oy > 0:
                overlap_cells += 1
                if index in selected:
                    retained_cells += 1
                    retained_overlap_area += ox * oy
            center_x = (col + 0.5) * width / GRID_W
            center_y = (row + 0.5) * height / GRID_H
            if x0 <= center_x < x1 and y0 <= center_y < y1:
                center_cells += 1
    area = (x1 - x0) * (y1 - y0)
    assert overlap_cells >= 1 and area > 0
    return {
        "target_area_px2": area,
        "target_patch_count_by_positive_overlap": overlap_cells,
        "target_patch_centers_inside": center_cells,
        "retained_target_patch_count": retained_cells,
        "target_patch_fraction_retained": retained_cells / overlap_cells,
        "any_overlapping_patch_survives": retained_cells > 0,
        "target_overlap_area_retained_px2": retained_overlap_area,
        "target_overlap_area_fraction_retained": retained_overlap_area / area,
    }


def size_stratum(box: list[float]) -> str:
    area = (float(box[2]) - float(box[0])) * (float(box[3]) - float(box[1]))
    if area <= 1024:
        return "small_le_1024px2"
    if area <= 4096:
        return "medium_1025_to_4096px2"
    return "large_gt_4096px2"


def validate_box(box: list[float], width: int, height: int) -> None:
    if len(box) != 4:
        raise ValueError(f"Expected half-open [x0,y0,x1,y1] target box, got {box!r}")
    x0, y0, x1, y1 = map(float, box)
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Out-of-bounds or empty target box: {box!r}")


def resolve_image(root: Path, row: dict[str, Any]) -> tuple[Path, Image.Image]:
    path = (root / row["image_path"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256(path) != row["sha256"]:
        raise ValueError(f"Image SHA-256 mismatch for {row['case_id']}: {path}")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image.size != (1280, 720) or (row["width"], row["height"]) != (1280, 720):
        raise ValueError(f"Expected native 1280x720 image and metadata for {row['case_id']}; got {image.size}")
    return path, image


def check_native_reference(root: Path, phase3_rows: list[dict[str, Any]]) -> dict[str, Any]:
    config = json.loads((root / PHASE3_CONFIG).read_text())
    candidate = next(row for row in config["candidates"] if row["name"] == "actor-fp16-1280x720")
    if (candidate["width"], candidate["height"]) != (1280, 720):
        raise ValueError("Pinned GUI-Actor candidate is not configured for 1280x720")
    if candidate["input_preprocessing"] != "aspect_preserving_thumbnail_lanczos":
        raise ValueError("Unexpected GUI-Actor input preprocessing path")
    student_source = (root / "phase2/students.py").read_text()
    if "prepared.thumbnail((self.width, self.height), Image.Resampling.LANCZOS)" not in student_source:
        raise ValueError("Could not verify the configured aspect-preserving thumbnail implementation")
    request_path = root / REFERENCE_REQUESTS
    reference = read_jsonl(request_path)
    by_id = {row["case_id"]: row for row in reference}
    expected_ids = {row["case_id"] for row in phase3_rows}
    if len(reference) != len(phase3_rows) or set(by_id) != expected_ids:
        raise ValueError("Saved full-model reference does not cover exactly the 12 Phase 3 dev cases")
    grids = {tuple(sorted(row["patch_grid"].items())) for row in reference if row.get("status") == "completed"}
    expected_grid = tuple(sorted({"width": GRID_W, "height": GRID_H}.items()))
    if grids != {expected_grid} or any(row.get("status") != "completed" for row in reference):
        raise ValueError(f"Saved GUI-Actor reference grid mismatch: {grids!r}")
    return {
        "candidate": candidate["name"],
        "configured_input_preprocessing": candidate["input_preprocessing"],
        "configured_resolution": [candidate["width"], candidate["height"]],
        "actual_source_resolution": [1280, 720],
        "wrapper_effect": "thumbnail(max=1280x720) is a no-op for native 1280x720 images; RGB conversion only",
        "pointer_grid": {"width": GRID_W, "height": GRID_H, "cells": CELL_COUNT},
        "reference_requests": str(REFERENCE_REQUESTS),
        "reference_requests_sha256": sha256(request_path),
        "reference_rows": len(reference),
        "reference_all_rows_completed_and_grid_matched": True,
        "phase2_students_py_sha256": sha256(root / "phase2/students.py"),
        "phase1_models_py_sha256": sha256(root / "phase1/models.py"),
        "native_processor_recreated": False,
        "recreation_scope": (
            "The audit uses the saved model's verified 46x26 output grid and projects those cell identities "
            "onto the unchanged screenshot. It does not rerun Qwen2-VL AutoProcessor pixel resampling or "
            "recreate internal model patch tensors."
        ),
    }


def make_dataset_rows(
    root: Path,
    dataset: str,
    rows: list[dict[str, Any]],
    boxes_for: Any,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    records: list[dict[str, Any]] = []
    image_hashes: dict[str, str] = {}
    for row in rows:
        image_path, image = resolve_image(root, row)
        image_hashes[row["image_path"]] = row["sha256"]
        cells = grid_cells(image)
        if [cell["index"] for cell in cells] != list(range(CELL_COUNT)):
            raise ValueError(f"Pointer-cell identities are not unique row-major 0..{CELL_COUNT - 1}: {row['case_id']}")
        selections: dict[str, dict[str, Any]] = {}
        boxes = boxes_for(row)
        for target in boxes:
            validate_box(target["box"], row["width"], row["height"])
        for budget_name, budget in BUDGETS:
            if budget_name == "full":
                masks = {
                    "full_grid": (set(range(CELL_COUNT)), {"cutoff_tie_cells": 0, "cutoff_tie_breaks": 0}),
                    "uniform_spatial": (set(range(CELL_COUNT)), {"cutoff_tie_cells": 0, "cutoff_tie_breaks": 0}),
                    "image_redundancy": (set(range(CELL_COUNT)), {"cutoff_tie_cells": 0, "cutoff_tie_breaks": 0}),
                }
            else:
                uniform_order, uniform_priority, uniform_ties = UNIFORM_ORDER
                uniform = set(uniform_order[:budget])
                uniform_cutoff_ties = uniform_ties[budget - 1]
                masks = {
                    "uniform_spatial": (
                        uniform,
                        {
                            "cutoff_tie_cells": uniform_cutoff_ties,
                            "cutoff_tie_breaks": int(uniform_cutoff_ties > 1),
                            "cutoff_priority_distance2_px": uniform_priority[budget - 1],
                        },
                    ),
                    "image_redundancy": redundancy_select(cells, budget),
                }
            for method, (selected, tie_data) in masks.items():
                target_results = []
                for target in boxes:
                    metrics = target_assignment(target["box"], selected, row["width"], row["height"])
                    target_results.append({
                        "target_id": target["target_id"],
                        "size_stratum": size_stratum(target["box"]),
                        "box": target["box"],
                        **metrics,
                    })
                selections[f"{method}:{budget_name}"] = {
                    "requested_budget": budget,
                    "retained_patch_count": len(selected),
                    "retained_fraction": len(selected) / CELL_COUNT,
                    "cutoff_tie_cells": tie_data["cutoff_tie_cells"],
                    "cutoff_tie_breaks": tie_data["cutoff_tie_breaks"],
                    **({"cutoff_priority_distance2_px": tie_data["cutoff_priority_distance2_px"]}
                       if "cutoff_priority_distance2_px" in tie_data else {}),
                    "targets": target_results,
                    "all_targets_survive": all(t["any_overlapping_patch_survives"] for t in target_results),
                }
        records.append({
            "dataset": dataset,
            "case_id": row["case_id"],
            "app": row["app"],
            "screen_family": row["screen_family"],
            "image_path": row["image_path"],
            "image_sha256": row["sha256"],
            "width": row["width"],
            "height": row["height"],
            "grid": {"width": GRID_W, "height": GRID_H},
            "source_cell_identity": "row_major_original_grid_index=row*46+column",
            "input_preprocessing": (
                "GUI-Actor wrapper aspect_preserving_thumbnail_lanczos (no-op at 1280x720 bound), "
                "then profile EXIF-transpose-if-present and RGB conversion; audit crops source-space "
                "cells projected onto the verified 46x26 grid; Qwen2-VL tensor preprocessing not rerun"
            ),
            "budget_results": selections,
        })
    return records, image_hashes


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    methods = ("full_grid", "uniform_spatial", "image_redundancy")
    output: dict[str, Any] = {}
    for dataset in sorted({record["dataset"] for record in records}):
        subset = [record for record in records if record["dataset"] == dataset]
        output[dataset] = {"cases": len(subset), "methods": {}}
        for method in methods:
            available_budgets = ("full",) if method == "full_grid" else tuple(name for name, _ in BUDGETS)
            output[dataset]["methods"][method] = {}
            for budget in available_budgets:
                key = f"{method}:{budget}"
                target_rows = [
                    (record, result, target)
                    for record in subset
                    for result in [record["budget_results"][key]]
                    for target in result["targets"]
                ]
                per_app: dict[str, list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]] = defaultdict(list)
                per_size: dict[str, list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]] = defaultdict(list)
                for item in target_rows:
                    per_app[item[0]["app"]].append(item)
                    per_size[item[2]["size_stratum"]].append(item)

                def summarize(items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
                    targets = [item[2] for item in items]
                    cases = {item[0]["case_id"] for item in items}
                    pair_both_count = None
                    if dataset == "phase2_command_swap":
                        case_rows = [case for case in subset if case["case_id"] in cases]
                        pair_both_count = sum(case["budget_results"][key]["all_targets_survive"] for case in case_rows)
                    return {
                        "cases": len(cases),
                        "targets": len(targets),
                        "targets_with_any_overlapping_patch_surviving": sum(t["any_overlapping_patch_survives"] for t in targets),
                        "target_survival_fraction": sum(t["any_overlapping_patch_survives"] for t in targets) / len(targets),
                        "target_patches_retained": sum(t["retained_target_patch_count"] for t in targets),
                        "target_patches_total": sum(t["target_patch_count_by_positive_overlap"] for t in targets),
                        "target_patch_fraction_retained": (
                            sum(t["retained_target_patch_count"] for t in targets)
                            / sum(t["target_patch_count_by_positive_overlap"] for t in targets)
                        ),
                        "target_overlap_area_retained_px2": sum(t["target_overlap_area_retained_px2"] for t in targets),
                        "target_area_total_px2": sum(t["target_area_px2"] for t in targets),
                        "target_overlap_area_fraction_retained": (
                            sum(t["target_overlap_area_retained_px2"] for t in targets)
                            / sum(t["target_area_px2"] for t in targets)
                        ),
                        "command_pairs_both_targets_survive": (
                            {"count": pair_both_count, "denominator": len(cases)}
                            if dataset == "phase2_command_swap" else None
                        ),
                    }

                output[dataset]["methods"][method][budget] = {
                    "retained_patch_count_per_case": (
                        CELL_COUNT if method == "full_grid" else dict(BUDGETS)[budget]
                    ),
                    "selection_cutoff_tie_cases": sum(record["budget_results"][key]["cutoff_tie_cells"] > 1 for record in subset),
                    "sum_cutoff_tied_cells_across_cases": sum(
                        record["budget_results"][key]["cutoff_tie_cells"] for record in subset
                    ),
                    "sum_cutoff_tie_breaks_across_cases": sum(
                        record["budget_results"][key]["cutoff_tie_breaks"] for record in subset
                    ),
                    "max_cutoff_tied_cells_in_one_case": max(
                        record["budget_results"][key]["cutoff_tie_cells"] for record in subset
                    ),
                    "overall": summarize(target_rows),
                    "by_app": {name: summarize(items) for name, items in sorted(per_app.items())},
                    "by_target_size": {name: summarize(items) for name, items in sorted(per_size.items())},
                }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    phase3_path, phase2_path, pairs_path = root / PHASE3_MANIFEST, root / PHASE2_MANIFEST, root / PHASE2_PAIRS
    phase3_rows = read_jsonl(phase3_path)
    phase2_rows = read_jsonl(phase2_path)
    pair_rows = read_jsonl(pairs_path)
    if len(phase3_rows) != 12 or len({row["case_id"] for row in phase3_rows}) != 12:
        raise ValueError("Expected exactly 12 unique Phase 3 development cases")
    if any(row.get("split") != "development" for row in phase3_rows):
        raise ValueError("Phase 3 input contains a non-development row")
    if any(sum(row["app"] == app for row in phase3_rows) != 3 for app in {row["app"] for row in phase3_rows}):
        raise ValueError("Expected three Phase 3 development screenshots per app")
    if len(pair_rows) != 8 or len({row["case_id"] for row in pair_rows}) != 8:
        raise ValueError("Expected exactly eight unique saved Phase 2 command-swap cases")
    if any(row.get("split") != "development" or "alternate_command" not in row for row in pair_rows):
        raise ValueError("Phase 2 pair file contains a non-development row or lacks the alternate target")
    full_phase2 = {row["case_id"]: row for row in phase2_rows}
    for pair in pair_rows:
        source = full_phase2.get(pair["case_id"])
        if source is None or any(source.get(field) != pair.get(field) for field in (
            "app", "screen_family", "image_path", "sha256", "width", "height", "valid_boxes"
        )):
            raise ValueError(f"Saved pair metadata does not match the Phase 2 source manifest: {pair['case_id']}")
        if source.get("alternate_command") != pair.get("alternate_command"):
            raise ValueError(f"Saved alternate target differs from source manifest: {pair['case_id']}")
    if len({row["app"] for row in pair_rows}) != 4 or any(
        sum(row["app"] == app for row in pair_rows) != 2 for app in {row["app"] for row in pair_rows}
    ):
        raise ValueError("Expected two selected Phase 2 pairs per app across four apps")

    reference_facts = check_native_reference(root, phase3_rows)
    if len({(row["width"], row["height"]) for row in phase3_rows + pair_rows}) != 1:
        raise ValueError("The two input sets do not have a matched native source resolution")

    phase3_records, phase3_hashes = make_dataset_rows(
        root,
        "phase3_ubuntu_dev",
        phase3_rows,
        lambda row: [{"target_id": "primary", "box": row["valid_boxes"][0]}],
    )
    phase2_records, phase2_hashes = make_dataset_rows(
        root,
        "phase2_command_swap",
        pair_rows,
        lambda row: [
            {"target_id": "primary", "box": row["valid_boxes"][0]},
            {"target_id": "alternate", "box": row["alternate_command"]["valid_boxes"][0]},
        ],
    )
    records = phase3_records + phase2_records

    # Invariants: exact budgets, stable identity range, box overlap is defined even without a center.
    for record in records:
        for result in record["budget_results"].values():
            assert result["retained_patch_count"] in {1196, 897, 598, 299}
            assert all(target["target_patch_count_by_positive_overlap"] >= 1 for target in result["targets"])
            assert all(0.0 <= target["target_overlap_area_fraction_retained"] <= 1.0 + 1e-12 for target in result["targets"])
    example = next(r for r in phase3_records if r["case_id"] == "phase3-ubuntu-dev-editor-02")
    if example["budget_results"]["full_grid:full"]["targets"][0]["target_patch_centers_inside"] != 1:
        raise ValueError("Small-target example no longer matches the saved native-grid center check")
    if example["budget_results"]["full_grid:full"]["targets"][0]["target_patch_count_by_positive_overlap"] < 1:
        raise ValueError("Small-target positive-overlap assignment failed")

    per_case_path = output_dir / "per-case-results.jsonl"
    per_case_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
    aggregate_value = {
        "audit": "Phase 3 patch survival / image-only redundancy, workstation-only",
        "grid": {"width": GRID_W, "height": GRID_H, "full_count": CELL_COUNT},
        "budgets": [{"name": name, "retained": count, "fraction": count / CELL_COUNT} for name, count in BUDGETS],
        "selector": {
            "image_redundancy": (
                "Per-cell score = mean RGB channel standard deviation + mean RGB-L1 distance "
                "to four-neighbor cell means; select highest scores within 8x5 spatial sectors "
                "with sector quotas proportional to cell count and largest-remainder rounding; ties by row-major ID."
            ),
            "uniform_spatial": (
                "Image-independent farthest-point/maximin sequence over native pointer-cell centers; "
                "ties by row-major ID."
            ),
            "full_grid": "No cells removed.",
            "selection_uses_target_boxes_or_commands": False,
        },
        "native_reference": reference_facts,
        "input_sets": {
            "phase3_ubuntu_dev": {
                "manifest": str(PHASE3_MANIFEST),
                "manifest_sha256": sha256(phase3_path),
                "cases": len(phase3_rows),
                "apps": {app: sum(row["app"] == app for row in phase3_rows) for app in sorted({row["app"] for row in phase3_rows})},
                "split": "development",
                "source": "live Ubuntu 24.04 GNOME application capture; separate 12-case fixture set",
                "preprocessing": "same native 1280x720 screen; aspect-preserving 1280x720 thumbnail is a no-op; source cells mapped to verified 46x26 grid",
            },
            "phase2_command_swap": {
                "selected_pairs": str(PHASE2_PAIRS),
                "selected_pairs_sha256": sha256(pairs_path),
                "source_manifest": str(PHASE2_MANIFEST),
                "source_manifest_sha256": sha256(phase2_path),
                "cases": len(pair_rows),
                "targets": 2 * len(pair_rows),
                "apps": {app: sum(row["app"] == app for row in pair_rows) for app in sorted({row["app"] for row in pair_rows})},
                "split": "development",
                "source": "separate Phase 2 four-app Ubuntu development capture; existing eight-pair subset",
                "preprocessing": "same native 1280x720 screen and wrapper no-op; source cells mapped to verified 46x26 grid",
            },
        },
        "datasets": aggregate(records),
        "examples": {
            "phase3_smallest_target_case_id": example["case_id"],
            "phase3_smallest_target_full_grid_assignment": example["budget_results"]["full_grid:full"]["targets"][0],
        },
        "denominator_note": (
            "Target survival means >=1 selected cell has positive-area intersection with the half-open target box. "
            "Target patch fraction counts all intersecting cells; overlap-area fraction weights by target pixel area. "
            "For Phase 2, a command pair survives only if both its primary and alternate target boxes survive."
        ),
        "accuracy_and_latency": (
            "This is patch/target coverage only. It does not mask or rerun a model, decode a click, estimate accuracy, "
            "or measure latency."
        ),
    }
    aggregate_path = output_dir / "aggregate.json"
    dump_json(aggregate_path, aggregate_value)
    hashes = {
        "manifests": {
            str(PHASE3_MANIFEST): sha256(phase3_path),
            str(PHASE2_MANIFEST): sha256(phase2_path),
            str(PHASE2_PAIRS): sha256(pairs_path),
        },
        "config": {str(PHASE3_CONFIG): sha256(root / PHASE3_CONFIG)},
        "code_references": {
            "phase2/students.py": sha256(root / "phase2/students.py"),
            "phase1/models.py": sha256(root / "phase1/models.py"),
            str(REFERENCE_REQUESTS): sha256(root / REFERENCE_REQUESTS),
        },
        "phase3_image_sha256": phase3_hashes,
        "phase2_pair_image_sha256": phase2_hashes,
        "verified_phase2_pair_cases": [row["case_id"] for row in pair_rows],
        "selected_image_count": len(phase3_hashes) + len(phase2_hashes),
    }
    input_hashes_path = output_dir / "input-hashes.json"
    dump_json(input_hashes_path, hashes)

    command = (
        "python runs/phase3/pruning-triage/patch-survival-audit/audit_patch_survival.py "
        '--repo-root "$PWD" --output-dir runs/phase3/pruning-triage/patch-survival-audit'
    )
    (output_dir / "command.txt").write_text(command + "\n")
    selected_checks = {
        "assertions_passed": [
            "12 unique Phase 3 development rows only",
            "8 saved Phase 2 development pairs (2 per app); each joined to the 24-case source manifest",
            "20 selected screenshot SHA-256 hashes and native 1280x720 dimensions match metadata",
            "all 12 saved full-model requests completed on the verified 46x26 pointer grid",
            "exact 1196/897/598/299 retained counts per case and selector",
            "all original row-major cell identities unique and in range",
            "every target has at least one positive-overlap cell, including the small-target example",
            "target overlap area retained is bounded by target area",
        ],
        "smallest_phase3_target": {
            "case_id": example["case_id"],
            "box": example["budget_results"]["full_grid:full"]["targets"][0]["box"],
            "center_cells": example["budget_results"]["full_grid:full"]["targets"][0]["target_patch_centers_inside"],
            "positive_overlap_cells": example["budget_results"]["full_grid:full"]["targets"][0]["target_patch_count_by_positive_overlap"],
            "25_percent_uniform": example["budget_results"]["uniform_spatial:25_percent"]["targets"][0],
            "25_percent_image_redundancy": example["budget_results"]["image_redundancy:25_percent"]["targets"][0],
        },
    }
    checks_path = output_dir / "selected-example-checks.json"
    dump_json(checks_path, selected_checks)

    # Hash primary outputs, the report if present, and the runnable source; exclude this hash manifest itself.
    generated = [per_case_path, aggregate_path, input_hashes_path, output_dir / "command.txt", checks_path, Path(__file__).resolve()]
    report_path = root / "reports/phase-3-patch-survival-audit.md"
    if report_path.is_file():
        generated.append(report_path)
    dump_json(output_dir / "artifact-hashes.json", {
        str(path.relative_to(root) if path.is_relative_to(root) else path): sha256(path)
        for path in generated
    })
    print(json.dumps({
        "output_dir": str(output_dir),
        "cases": {"phase3_ubuntu_dev": len(phase3_records), "phase2_command_swap": len(phase2_records)},
        "grid": f"{GRID_W}x{GRID_H}",
        "budgets": {name: count for name, count in BUDGETS},
        "image_hashes_verified": len(phase3_hashes) + len(phase2_hashes),
        "reference_grid_verified": True,
    }, indent=2))
    return 0


UNIFORM_ORDER = uniform_farthest_order()


if __name__ == "__main__":
    raise SystemExit(main())
