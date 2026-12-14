"""Score repeated native desktop replay clicks against accepted target regions."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from voice_control.bench import load_manifest
from student_models.evaluate import _contains_point


def score(manifest_path: Path, summary_path: Path) -> dict:
    cases = {item["case_id"]: item for item in load_manifest(manifest_path, Path.cwd().resolve())}
    summary = json.loads(summary_path.read_text())
    if summary.get("requests_failed") != 0:
        raise ValueError("Cannot score an incomplete timed replay")
    rows = summary.get("requests", [])
    if len(rows) != 24 or summary.get("requests_completed") != 24:
        raise ValueError(f"Expected exactly 24 timed predictions, found {len(rows)}")
    expected_order = []
    pass_counts = defaultdict(list)
    scored = []
    for row in rows:
        case_id = row["case_id"]
        if case_id not in cases:
            raise ValueError(f"Unexpected case ID {case_id!r}")
        case = cases[case_id]
        if row["source_size"] != [1280, 720] or row["command"] != case["command"]:
            raise ValueError(f"Input metadata differs from the development manifest for {case_id!r}")
        if row["pass"] == 0:
            expected_order.append(case_id)
        point = row["point"]
        hit = _contains_point((point[0] * case["width"], point[1] * case["height"]), case["valid_boxes"])
        pass_counts[row["pass"]].append((case_id, hit))
        scored.append({"index": row["index"], "pass": row["pass"], "case_id": case_id, "hit": hit, "point": point})
    if sorted(pass_counts) != [0, 1]:
        raise ValueError(f"Expected two ordered passes, found pass IDs {sorted(pass_counts)}")
    second_order = [case_id for case_id, _ in pass_counts[1]]
    first_order = [case_id for case_id, _ in pass_counts[0]]
    if first_order != expected_order or second_order != expected_order or len(set(first_order)) != 12:
        raise ValueError("Timed replay does not contain the same 12 development cases in two ordered passes")
    by_pass = []
    for pass_id in (0, 1):
        rows_for_pass = pass_counts[pass_id]
        by_pass.append({"pass": pass_id, "hits": sum(hit for _, hit in rows_for_pass), "total": len(rows_for_pass)})
    app_hits = defaultdict(lambda: {"hits": 0, "total": 0})
    for item in scored:
        app = cases[item["case_id"]]["app"]
        app_hits[app]["hits"] += int(item["hit"])
        app_hits[app]["total"] += 1
    hits = sum(item["hits"] for item in by_pass)
    return {
        "variant": summary["variant"],
        "revision": summary["revision"],
        "timed_request_hits": hits,
        "timed_request_total": 24,
        "timed_request_accuracy": hits / 24,
        "pass_scores": by_pass,
        "by_app_across_both_passes": dict(app_hits),
        "unique_case_count": len(set(first_order)),
        "case_order": first_order,
        "cases": scored,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.manifest, args.summary)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
