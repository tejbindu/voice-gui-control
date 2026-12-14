"""Score the normalized clicks from a completed Phase 3 screenshot replay."""

import argparse
import json
from pathlib import Path

from voice_control.bench import load_manifest
from student_models.evaluate import _contains_point


def score(manifest: Path, summary: Path) -> dict:
    cases = {case["case_id"]: case for case in load_manifest(manifest, Path.cwd())}
    profile = json.loads(summary.read_text())
    if profile["status"] != "complete" or profile["requests_failed"] != 0:
        raise ValueError("Accuracy scoring requires a completed replay without request failures")

    counts: dict[str, dict[str, int]] = {}
    seen = set()
    scored = []
    for row in profile["requests"]:
        case_id = row["case_id"]
        if case_id in seen or case_id not in cases:
            raise ValueError(f"Unexpected or repeated prediction for {case_id!r}")
        seen.add(case_id)
        case = cases[case_id]
        width, height = case["width"], case["height"]
        if row["source_size"] != [width, height] or row["app"] != case["app"]:
            raise ValueError(f"Prediction metadata differs from the manifest for {case_id!r}")
        x, y = row["point"]
        if not (0 <= x < 1 and 0 <= y < 1):
            raise ValueError(f"Prediction is not normalized for {case_id!r}: {(x, y)}")
        point_px = (x * width, y * height)
        hit = _contains_point(point_px, case["valid_boxes"])
        app = counts.setdefault(case["app"], {"hits": 0, "total": 0})
        app["hits"] += hit
        app["total"] += 1
        scored.append({"case_id": case_id, "app": case["app"], "point_px": point_px, "hit": hit})

    if missing := cases.keys() - seen:
        raise ValueError(f"Missing predictions: {', '.join(sorted(missing))}")
    hits = sum(app["hits"] for app in counts.values())
    return {
        "variant": profile["variant"],
        "revision": profile["revision"],
        "hits": hits,
        "total": len(cases),
        "accuracy": hits / len(cases),
        "by_app": counts,
        "cases": sorted(scored, key=lambda row: row["case_id"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.manifest, args.summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
