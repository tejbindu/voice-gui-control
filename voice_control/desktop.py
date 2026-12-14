"""Capture an isolated X11 test desktop, request one prediction, and verify its click."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from PIL import ImageGrab

from voice_control.bench import load_manifest, write_json
from voice_control.http import multipart


def active_window_title() -> str:
    window = subprocess.run(["xdotool", "getactivewindow"], check=True, capture_output=True, text=True, timeout=2).stdout.strip()
    return subprocess.run(["xdotool", "getwindowname", window], check=True, capture_output=True, text=True, timeout=2).stdout.strip()


def focus_fixture_window(expected_title: str) -> str:
    matches = subprocess.run(
        ["xdotool", "search", "--name", expected_title],
        check=False, capture_output=True, text=True, timeout=2,
    )
    for window in matches.stdout.splitlines():
        title = subprocess.run(
            ["xdotool", "getwindowname", window], check=False, capture_output=True, text=True, timeout=2
        ).stdout.strip()
        if expected_title.casefold() in title.casefold():
            subprocess.run(["xdotool", "windowmap", window], check=False, timeout=2, capture_output=True)
            subprocess.run(["xdotool", "windowactivate", window], check=True, timeout=3, capture_output=True)
            time.sleep(0.15)
            time.sleep(0.2)
            focused = active_window_title()
            if expected_title.casefold() in focused.casefold():
                return focused
    raise ValueError(f"Isolated test window not found: title containing {expected_title!r}")


def check_verification(case: dict[str, Any]) -> tuple[bool, str]:
    specification = case.get("verification")
    if not isinstance(specification, dict):
        return False, "fixture manifest has no executable app-state verification rule"
    command = specification.get("command")
    expected = specification.get("expected_stdout_contains")
    if not isinstance(command, list) or not command or not all(isinstance(item, str) for item in command):
        return False, "fixture verification.command must be a nonempty argument list"
    if not isinstance(expected, str) or not expected:
        return False, "fixture verification.expected_stdout_contains must be nonempty"
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=2, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return False, f"verification command failed: {type(exc).__name__}: {exc}"
    combined = result.stdout + result.stderr
    return result.returncode == 0 and expected in result.stdout, combined[-2000:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-url", required=True, help="Jetson URL reachable from this test desktop, for example http://10.0.2.2:8123")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("fixtures/phase1/manifest.jsonl"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/live"))
    args = parser.parse_args()

    root = Path.cwd().resolve()
    try:
        cases = load_manifest(args.manifest.resolve(), root)
        case = next((row for row in cases if row["case_id"] == args.case_id), None)
        if case is None:
            raise ValueError(f"Case ID {args.case_id!r} does not exist in {args.manifest}")
        width, height = int(case["width"]), int(case["height"])
        desktop = case.get("desktop")
        if not isinstance(desktop, dict) or not desktop.get("window_title_contains"):
            raise ValueError("This case has no isolated desktop window-title guard. Synthetic replay cases cannot be used as live test windows.")
        if not isinstance(case.get("verification"), dict):
            raise ValueError("This case has no predeclared app-state verification rule; refusing to issue a click.")
        run_root = (root / args.run_dir).resolve()
        if not run_root.is_relative_to(root):
            raise ValueError("--run-dir must remain inside this repository")
        run_root.mkdir(parents=True, exist_ok=True)
        run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{case['case_id']}-{uuid.uuid4().hex[:6]}"
        result: dict[str, Any] = {
            "run_id": run_id,
            "case_id": case["case_id"],
            "app": case["app"],
            "command_sha256": hashlib.sha256(case["command"].encode()).hexdigest(),
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"),
            "status": "refused",
            "click_input_acknowledged": False,
        }
        preparation_started_ns = time.monotonic_ns()
        start_ns: int | None = None
        screenshot_path = run_root / f"{run_id}-before.png"
        after_path = run_root / f"{run_id}-after.png"
        before = None
        try:
            title = focus_fixture_window(desktop["window_title_contains"])
            result["active_window_title_on_focus"] = title
            reset_command = case.get("reset_command")
            if reset_command is not None:
                if not isinstance(reset_command, list) or not reset_command or not all(isinstance(item, str) for item in reset_command):
                    raise ValueError("fixture reset_command must be a nonempty argument list")
                reset_title = case.get("reset_window_title_contains", desktop["window_title_contains"])
                reset_started = time.monotonic_ns()
                reset_ok = False
                for _ in range(2):
                    subprocess.run(reset_command, check=True, timeout=5, capture_output=True)
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        result["active_window_title_after_reset"] = active_window_title()
                        if reset_title.casefold() in result["active_window_title_after_reset"].casefold():
                            reset_ok = True
                            break
                        time.sleep(0.1)
                    if reset_ok:
                        break
                if not reset_ok:
                    raise ValueError("Test window did not return after its predeclared reset command")
                result["reset_duration_ms"] = (time.monotonic_ns() - reset_started) / 1_000_000
                title = result["active_window_title_after_reset"]
            result["active_window_title_before"] = title
            result["fixture_preparation_ms"] = (time.monotonic_ns() - preparation_started_ns) / 1_000_000
            start_ns = time.monotonic_ns()
            result["text_command_received_monotonic_ns"] = start_ns
            capture_start = time.monotonic_ns()
            before = ImageGrab.grab(all_screens=False).convert("RGB")
            result["capture_ms"] = (time.monotonic_ns() - capture_start) / 1_000_000
            if before.size != (width, height):
                raise ValueError(f"Captured display is {before.width}x{before.height}, expected {width}x{height}; fix the isolated X11 display before clicking")
            screenshot_path.parent.mkdir(parents=True, exist_ok=True)
            before.save(screenshot_path, format="PNG", optimize=True)
            image_bytes = screenshot_path.read_bytes()
            result["image_sha256"] = hashlib.sha256(image_bytes).hexdigest()
            result["image_bytes"] = len(image_bytes)
            request_id = run_id
            body, content_type = multipart({
                "image": ("screen.png", image_bytes, "image/png"),
                "command": (None, case["command"].encode("utf-8"), "text/plain; charset=utf-8"),
                "request_id": (None, request_id.encode("ascii"), "text/plain; charset=utf-8"),
            })
            endpoint = args.service_url.rstrip("/") + "/ground"
            request = urllib.request.Request(endpoint, data=body, headers={"Content-Type": content_type, "X-Request-ID": request_id}, method="POST")
            http_started = time.monotonic_ns()
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    response_body = response.read()
                    result["http_status"] = response.status
            except urllib.error.HTTPError as exc:
                result["http_status"] = exc.code
                response_body = exc.read()
                result["service_error"] = response_body.decode("utf-8", errors="replace")[:2000]
                raise ValueError(f"Jetson service refused request with HTTP {exc.code}") from exc
            result["request_round_trip_ms"] = (time.monotonic_ns() - http_started) / 1_000_000
            prediction = json.loads(response_body)
            if prediction.get("request_id") != request_id:
                raise ValueError("Jetson response does not echo the submitted request ID")
            if prediction.get("image_sha256") != result["image_sha256"]:
                raise ValueError("Jetson response screenshot hash does not match the screenshot submitted by the desktop")
            action = prediction.get("action", {})
            if action.get("type") != "click":
                raise ValueError(f"Unsupported action from Jetson: {action.get('type')!r}")
            x, y = float(action["x"]), float(action["y"])
            if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < 1 and 0 <= y < 1):
                raise ValueError(f"Jetson returned out-of-bounds normalized coordinates: {(x, y)!r}")
            result["prediction_normalized"] = [x, y]
            result["prediction_pixel"] = [math.floor(x * width), math.floor(y * height)]
            px, py = result["prediction_pixel"]
            result["target_hit"] = any(left <= px < right and top <= py < bottom for left, top, right, bottom in case["valid_boxes"])
            result["device_timings_ms"] = prediction.get("timings_ms", {})
            result["model"] = prediction.get("model")

            if not result["target_hit"]:
                result["failure_class"] = "PredictionOutsideValidTarget"
                result["failure"] = "Refusing click because the predicted point is outside every declared valid target box."
                result["text_to_input_ack_ms"] = None
                result["before_frame"] = str(screenshot_path.relative_to(root))
                result["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
                with (run_root / "live-requests.jsonl").open("a") as output:
                    output.write(json.dumps(result, separators=(",", ":"), default=str) + "\n")
                write_json(run_root / f"{run_id}.json", result)
                print(json.dumps(result, indent=2))
                return 1

            current_title = active_window_title()
            result["active_window_title_before_click"] = current_title
            if current_title != title:
                raise ValueError(f"Refusing click because the active window changed during inference: {title!r} -> {current_title!r}")
            x_px, y_px = result["prediction_pixel"]
            click_started = time.monotonic_ns()
            subprocess.run(["xdotool", "mousemove", str(x_px), str(y_px)], check=True, timeout=3, capture_output=True)
            subprocess.run(["xdotool", "click", "1"], check=True, timeout=3, capture_output=True)
            result["click_input_acknowledged"] = True
            result["click_duration_ms"] = (time.monotonic_ns() - click_started) / 1_000_000
            result["text_to_input_ack_ms"] = (time.monotonic_ns() - start_ns) / 1_000_000

            deadline = time.monotonic() + float(case.get("verification_timeout_seconds", 3))
            verification_output = ""
            while time.monotonic() < deadline:
                success, verification_output = check_verification(case)
                if success:
                    result["app_success"] = True
                    result["app_success_elapsed_ms"] = (time.monotonic_ns() - start_ns) / 1_000_000
                    break
                time.sleep(0.15)
            else:
                result["app_success"] = False
                result["verification_output_tail"] = verification_output[-1000:]
            if not result["app_success"]:
                after = ImageGrab.grab(all_screens=False).convert("RGB")
                after.save(after_path, format="PNG", optimize=True)
                result["before_frame"] = str(screenshot_path.relative_to(root))
                result["after_frame"] = str(after_path.relative_to(root))
                result["status"] = "click_issued_app_effect_not_verified"
                result["failure_class"] = "AppEffectTimeout"
            else:
                result["status"] = "app_success"
                screenshot_path.unlink(missing_ok=True)
        except (ValueError, OSError, subprocess.SubprocessError, KeyError, json.JSONDecodeError) as exc:
            result["failure_class"] = type(exc).__name__
            result["failure"] = str(exc)
            if before is not None and not result.get("click_input_acknowledged"):
                before.save(screenshot_path, format="PNG", optimize=True)
                result["before_frame"] = str(screenshot_path.relative_to(root))
            if result.get("click_input_acknowledged"):
                after = ImageGrab.grab(all_screens=False).convert("RGB")
                after.save(after_path, format="PNG", optimize=True)
                result["after_frame"] = str(after_path.relative_to(root))
            result["text_to_input_ack_ms"] = (time.monotonic_ns() - start_ns) / 1_000_000 if result.get("click_input_acknowledged") else None

        result["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
        path = run_root / "live-requests.jsonl"
        with path.open("a") as output:
            output.write(json.dumps(result, separators=(",", ":"), default=str) + "\n")
        write_json(run_root / f"{run_id}.json", result)
        print(json.dumps(result, indent=2))
        return 0 if result.get("status") == "app_success" else 1
    except Exception as exc:
        print(f"desktop request setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
