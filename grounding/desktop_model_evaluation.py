"""Bounded native-resolution Jetson screen for selected desktop grounding models."""

from __future__ import annotations

import argparse
import json
import re
import signal
import statistics
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from voice_control.bench import Telemetry, choose_cases, import_versions, load_manifest, percentile, utc_now, write_json


class GUIOwl15Adapter:
    """GUI-Owl 1.5's Qwen3-VL generation path and official 0–1000 point convention."""

    MIN_PIXELS = 196 * 32 * 32
    MAX_PIXELS = 9800 * 32 * 32
    SYSTEM_PROMPT = '''# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.\n* The screen's resolution is 1000x1000.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.\n* don't use any other computer use tool like type, key, scroll, left_click_drag and so on.\n* you can only use the left_click and mouse_move action to interact with the computer. if you can't find the element, you should terminate the task and report the failure.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `mouse_move`: Move the mouse to a specified (x, y) pixel coordinate on the screen.\n* `left_click`: Click the left mouse button with coordinate (x, y) pixel coordinate on the screen.", "enum": ["mouse_move", "left_click"], "type": "string"}, "coordinate": {"description": "(x, y): (pixels from the left edge, pixels from the top edge) coordinate. Required only by `action=mouse_move` and `action=left_click`.", "type": "array"}}, "required": ["action"], "type": "object"}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
'''

    def __init__(self, config: dict[str, Any], variant: str):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("GUI-Owl evaluation requires Jetson CUDA; CPU fallback is disabled")
        self.torch = torch
        self.device = "cuda:0"
        self.dtype = torch.bfloat16
        self.model_id = config["id"]
        self.revision = config["revision"]
        self.variant = variant
        cache_dir = config["cache_dir"]
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id,
            revision=self.revision,
            cache_dir=cache_dir,
            local_files_only=True,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            device_map={"": self.device},
        ).eval()
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            revision=self.revision,
            cache_dir=cache_dir,
            local_files_only=True,
            min_pixels=self.MIN_PIXELS,
            max_pixels=self.MAX_PIXELS,
        )
        self.dtype = next(self.model.parameters()).dtype

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": command},
                ],
            },
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        facts: dict[str, Any] = {"prompt_token_count": int(inputs.input_ids.shape[-1])}
        for key in ("image_grid_thw", "pixel_values"):
            value = getattr(inputs, key, None)
            if value is not None:
                facts[key + "_shape"] = list(value.shape)
                if key == "image_grid_thw":
                    facts[key] = value.detach().cpu().tolist()
        inputs = inputs.to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        continuation = [ids[len(prompt_ids) :] for ids, prompt_ids in zip(output, inputs.input_ids)]
        raw = self.processor.batch_decode(
            continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        # The publisher's grounding evaluator reads the final (x, y) or [x, y]
        # pair and treats it as a 0–1000 coordinate on each screen axis.
        pairs = re.findall(r"\((\d+),\s*(\d+)\)", raw)
        if not pairs:
            pairs = re.findall(r"\[(\d+), (\d+)\]", raw)
        if not pairs:
            raise RuntimeError(f"GUI-Owl output contains no publisher-format coordinate pair: {raw!r}")
        x, y = map(int, pairs[-1])
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            raise RuntimeError(f"GUI-Owl coordinate is outside the published 0–1000 range: {(x, y)!r}")
        return {
            "x": x / 1000.0,
            "y": y / 1000.0,
            "raw": raw,
            "raw_coordinate_0_1000": [x, y],
            "processor_facts": facts,
            "dtype": str(self.dtype).replace("torch.", ""),
            "device": self.device,
        }


class OfficialGoClickLargeAdapter:
    """Reuse GoClickAdapter loading while matching GoClick-Large's first-token decoder."""

    def __init__(self, config: dict[str, Any], variant: str):
        from voice_control.models import GoClickAdapter

        self.base = GoClickAdapter(config, variant)
        self.torch = self.base.torch
        self.model = self.base.model
        self.processor = self.base.processor
        self.device = self.base.device
        self.dtype = self.base.dtype
        self.model_id = self.base.model_id
        self.revision = self.base.revision
        self.variant = self.base.variant
        self.quantization = self.base.quantization

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        intent = command.strip()
        prompt = f"I want to {intent[0].lower() + intent[1:]}. Please locate the target element I should interact with. (Output the center coordinates of the target)"
        timings = {"decode_preprocess": 0.0, "model_forward": 0.0, "point_decode": 0.0}
        started = time.perf_counter()
        inputs = self.processor(images=image, text=prompt, return_tensors="pt", do_resize=True)
        timings["decode_preprocess"] = (time.perf_counter() - started) * 1000
        facts = {"processor_do_resize": True, "processor_input_size": list(image.size)}
        pixels = inputs.get("pixel_values") if hasattr(inputs, "get") else None
        if pixels is not None:
            facts["pixel_values_shape"] = list(pixels.shape)
            if len(pixels.shape) >= 4:
                facts["processor_output_image_hw"] = [int(pixels.shape[-2]), int(pixels.shape[-1])]
        facts["prompt_token_count"] = int(inputs.input_ids.shape[-1])
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=64, use_cache=True)
        self.torch.cuda.synchronize()
        timings["model_forward"] = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        text = self.processor.tokenizer.batch_decode(output, skip_special_tokens=False)[0]
        matches = re.findall(r"<loc_(\d+)>,<loc_(\d+)>", text)
        if not matches:
            raise RuntimeError(f"GoClick-Large output contains no <loc_x>,<loc_y> point: {text!r}")
        # GoClick-Large's published postprocessor selects the first location token.
        x_i, y_i = map(int, matches[0])
        x, y = x_i / 1000.0, y_i / 1000.0
        timings["point_decode"] = (time.perf_counter() - started) * 1000
        if not (0 <= x < 1 and 0 <= y < 1):
            raise RuntimeError(f"GoClick-Large returned an out-of-range normalized point: {(x, y)!r}")
        return {
            "x": x,
            "y": y,
            "raw": text,
            "raw_coordinate_0_1000": [x_i, y_i],
            "processor_facts": facts,
            "dtype": str(self.dtype).replace("torch.", ""),
            "device": self.device,
            "timings_ms": timings,
        }


def _adapter(config: dict[str, Any], variant: str):
    if config["family"] == "goclick":
        # Reuse Phase 1 loading and processor setup, with the model card's first-token decoder.
        return OfficialGoClickLargeAdapter(config, variant)
    if config["family"] == "gui_owl_15":
        return GUIOwl15Adapter(config, variant)
    raise ValueError(f"Unsupported desktop evaluation family: {config['family']!r}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = json.loads(args.config.read_text())
    candidate = dict(config["candidates"][args.variant])
    candidate["cache_dir"] = str(Path(config["cache_root"]).expanduser())
    root = args.repo_root.resolve()
    cases = load_manifest(args.manifest, root)
    selected = choose_cases(cases, "latency", int(config["seed"]))
    output = args.run_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    allowed_precreated = {"stdout.log", "stderr.log", "resource-watch.jsonl"}
    unexpected = {path.name for path in output.iterdir()} - allowed_precreated
    if unexpected:
        raise FileExistsError(f"Refusing to reuse nonempty stage output directory: {output}; found {sorted(unexpected)}")
    telemetry = Telemetry(output)
    telemetry.start()
    previous_sigterm = signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(SystemExit("guard terminated benchmark")))
    started = time.perf_counter()
    result: dict[str, Any] = {
        "variant": args.variant,
        "model_id": candidate["id"],
        "revision": candidate["revision"],
        "precision_requested": candidate["precision"],
        "quantization": "none",
        "candidate_config": candidate,
        "mode": args.mode,
        "run_dir": str(output),
        "manifest_sha256": __import__("hashlib").sha256(args.manifest.read_bytes()).hexdigest(),
        "started_utc": utc_now(),
        "status": "running",
    }
    model = None
    load_ms = None
    failures: list[dict[str, Any]] = []
    measured: list[dict[str, Any]] = []
    try:
        time.sleep(30)
        idle_count = len(telemetry.preload_samples)
        load_started = time.perf_counter()
        model = _adapter(candidate, args.variant)
        load_ms = (time.perf_counter() - load_started) * 1000
        cases_to_run = selected
        warmups = 3
        repeats = 2
        if args.mode == "smoke":
            cases_to_run = [selected[0]]
            warmups = 0
            repeats = 1
        warmup_rows = []
        for index, case in enumerate(selected[:warmups]):
            with Image.open(case["_resolved_image"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            if image.size != (1280, 720):
                raise ValueError(f"Expected native 1280x720 input for {case['case_id']}, got {image.size}")
            prediction = model.predict(image, case["command"])
            model.torch.cuda.synchronize()
            warmup_rows.append(
                {"index": index, "case_id": case["case_id"], "point": [prediction["x"], prediction["y"]], "raw_output": prediction.get("raw")}
            )
        timing_start_count = len(telemetry.preload_samples)
        if model.torch.cuda.is_available():
            model.torch.cuda.reset_peak_memory_stats()
        requests = cases_to_run * repeats
        for index, case in enumerate(requests):
            start = time.perf_counter()
            try:
                with Image.open(case["_resolved_image"]) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                if image.size != (1280, 720):
                    raise ValueError(f"Expected native 1280x720 input, got {image.size}")
                prediction = model.predict(image, case["command"])
                model.torch.cuda.synchronize()
                row = {
                    "index": index,
                    "pass": index // len(cases_to_run),
                    "case_id": case["case_id"],
                    "app": case["app"],
                    "command": case["command"],
                    "source_size": list(image.size),
                    "point": [prediction["x"], prediction["y"]],
                    "raw_coordinate_0_1000": prediction.get("raw_coordinate_0_1000"),
                    "processor_facts": prediction.get("processor_facts"),
                    "raw_output": prediction.get("raw"),
                    "elapsed_ms": (time.perf_counter() - start) * 1000,
                }
                measured.append(row)
            except Exception as exc:
                failures.append({"index": index, "case_id": case["case_id"], "error_type": type(exc).__name__, "error": str(exc)})
                break
        torch = model.torch
        result.update(
            {
                "status": "complete" if not failures else "failed_request",
                "model_load_ms": load_ms,
                "warmups_completed": len(warmup_rows),
                "warmup_predictions": warmup_rows,
                "requests_expected": len(requests),
                "requests_completed": len(measured),
                "requests_failed": len(failures),
                "request_p50_ms": statistics.median(r["elapsed_ms"] for r in measured) if measured else None,
                "request_p95_ms": percentile([r["elapsed_ms"] for r in measured], 0.95),
                "memory": _memory_summary(output / "telemetry.jsonl", idle_count, timing_start_count),
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
                "precision_actual": str(getattr(model, "dtype", candidate["precision"])),
                "runtime_versions": import_versions(),
                "requests": measured,
                "failures": failures,
            }
        )
        write_json(output / "summary.json", result)
        (output / "requests.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in measured))
        return result
    except Exception as exc:
        result.update(
            {
                "status": "load_or_setup_failure",
                "model_load_ms": load_ms,
                "failure_stage": "model load, preprocessing, or warmup",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        write_json(output / "summary.json", result)
        raise
    finally:
        del model
        telemetry.stop()
        signal.signal(signal.SIGTERM, previous_sigterm)


def _memory_summary(path: Path, idle_count: int, start_count: int) -> dict[str, Any]:
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    memory = [row for row in rows if "mem_used_kib" in row]
    idle = memory[:idle_count]
    active = memory[idle_count:]
    idle_used = statistics.median(row["mem_used_kib"] for row in idle) if idle else None
    peak_used = max((row["mem_used_kib"] for row in active), default=None)
    return {
        "idle_median_used_kib": idle_used,
        "peak_used_kib": peak_used,
        "peak_used_above_idle_kib": peak_used - idle_used if peak_used is not None and idle_used is not None else None,
        "minimum_available_kib": min((row["mem_available_kib"] for row in active), default=None),
        "swap_free_delta_kib": memory[-1]["swap_free_kib"] - memory[0]["swap_free_kib"] if len(memory) > 1 else None,
        "samples": len(memory),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "latency"), required=True)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
