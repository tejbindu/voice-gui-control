"""Build or validate Phase 2 screenshot-command manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from voice_control.bench import digest_file, reject_retired_xfce_fixtures


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected an object at {path}:{line_number}")
        rows.append(row)
    return rows


def validate_manifest(rows: list[dict[str, Any]], root: Path, require_files: bool = True) -> dict[str, Any]:
    reject_retired_xfce_fixtures(rows, root)
    required = ("case_id", "source", "source_revision", "split", "screen_family", "image_path", "sha256", "width", "height", "command", "valid_boxes", "slice_tags")
    ids: set[str] = set()
    families: dict[str, str] = {}
    hashes: dict[str, str] = {}
    counts: dict[str, int] = defaultdict(int)
    for index, row in enumerate(rows, 1):
        absent = [key for key in required if key not in row]
        if absent:
            raise ValueError(f"Row {index} is missing fields: {', '.join(absent)}")
        if row["case_id"] in ids:
            raise ValueError(f"Duplicate case_id: {row['case_id']!r}")
        ids.add(row["case_id"])
        split = row["split"]
        if split not in ("train", "validation", "real_app_test", "development"):
            raise ValueError(f"Unsupported split {split!r} in row {index}")
        family_split = families.setdefault(row["screen_family"], split)
        if family_split != split:
            raise ValueError(f"Screen family {row['screen_family']!r} leaks across {family_split!r} and {split!r}")
        sha = row["sha256"]
        if len(sha) != 64 or any(char not in "0123456789abcdef" for char in sha):
            raise ValueError(f"Invalid SHA-256 for {row['case_id']!r}")
        hash_split = hashes.setdefault(sha, split)
        if hash_split != split:
            raise ValueError(f"Image hash {sha} leaks across {hash_split!r} and {split!r}")
        if int(row["width"]) < 1 or int(row["height"]) < 1 or not row["command"].strip():
            raise ValueError(f"Invalid dimensions or empty command in row {index}")
        boxes = row["valid_boxes"]
        if not isinstance(boxes, list) or not boxes:
            raise ValueError(f"No valid target boxes in row {index}")
        for box in boxes:
            if len(box) != 4:
                raise ValueError(f"Expected [x1,y1,x2,y2] in row {index}")
            x1, y1, x2, y2 = (float(value) for value in box)
            if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
                raise ValueError(f"Out-of-bounds or empty target box in row {index}: {box}")
        image_path = (root / row["image_path"]).resolve()
        if not image_path.is_relative_to(root.resolve()):
            raise ValueError(f"Image path escapes dataset root: {row['image_path']!r}")
        if require_files:
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            if digest_file(image_path) != sha:
                raise ValueError(f"Image hash does not match manifest for {row['case_id']!r}")
        counts[split] += 1
    return {"rows": len(rows), "splits": dict(counts), "families": len(families), "unique_images": len(hashes)}


def assign_family_splits(rows: list[dict[str, Any]], seed: int = 690, train_count: int = 600, validation_count: int = 120) -> list[dict[str, Any]]:
    """Deterministically partition whole screenshot families into requested counts."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["screen_family"])].append(dict(row))
    families = list(grouped)
    random.Random(seed).shuffle(families)
    result: list[dict[str, Any]] = []
    train_used = validation_used = 0
    for family in families:
        batch = grouped[family]
        if train_used < train_count and train_used + len(batch) <= train_count:
            split = "train"
            train_used += len(batch)
        elif validation_used < validation_count and validation_used + len(batch) <= validation_count:
            split = "validation"
            validation_used += len(batch)
        else:
            raise ValueError(f"Cannot partition whole families to {train_count}/{validation_count}; family {family!r} would overflow")
        for row in batch:
            row["split"] = split
            result.append(row)
    if train_used != train_count or validation_used != validation_count:
        raise ValueError(f"Whole-family partition produced train={train_used}, validation={validation_used}, requested {train_count}/{validation_count}")
    return sorted(result, key=lambda item: item["case_id"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--assign-splits", action="store_true")
    parser.add_argument("--train-count", type=int, default=600)
    parser.add_argument("--validation-count", type=int, default=120)
    parser.add_argument("--seed", type=int, default=690)
    args = parser.parse_args()
    rows = read_jsonl(args.manifest)
    if args.assign_splits:
        rows = assign_family_splits(rows, args.seed, args.train_count, args.validation_count)
    summary = validate_manifest(rows, args.root.resolve(), require_files=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
