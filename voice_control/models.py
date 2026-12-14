"""Adapters around the released GUI-Actor and GoClick inference paths."""

from __future__ import annotations

import importlib
import hashlib
import subprocess
import re
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image


def _prepare_gui_actor_source(source: dict[str, Any] | None, *, local_files_only: bool = False) -> str | None:
    if not source:
        return None
    checkout = source.get("checkout_path")
    repository = source.get("repository")
    revision = source.get("revision")
    if not checkout or not repository or not revision:
        raise ValueError("gui_actor_source requires repository, revision, and checkout_path")
    checkout_path = Path(checkout).expanduser().resolve()
    if local_files_only:
        if not (checkout_path / ".git").exists():
            raise FileNotFoundError(f"Pinned GUI-Actor source checkout is missing: {checkout_path}")
        actual_revision = subprocess.run(
            ["git", "-C", str(checkout_path), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if actual_revision != revision:
            raise RuntimeError(f"Local GUI-Actor source is {actual_revision}; expected pinned revision {revision}")
        dirty = subprocess.run(
            ["git", "-C", str(checkout_path), "status", "--porcelain", "--untracked-files=no"],
            check=True, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if dirty:
            raise RuntimeError("Pinned GUI-Actor source checkout has tracked modifications")
        source_directory = str(checkout_path / "src")
        if source_directory not in sys.path:
            sys.path.insert(0, source_directory)
        return actual_revision
    checkout_path.parent.mkdir(parents=True, exist_ok=True)
    if not (checkout_path / ".git").exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", repository, str(checkout_path)], check=True, timeout=180)
    subprocess.run(["git", "-C", str(checkout_path), "fetch", "--quiet", "--depth", "1", "origin", revision], check=True, timeout=180)
    subprocess.run(["git", "-C", str(checkout_path), "checkout", "--quiet", "--detach", revision], check=True, timeout=60)
    actual_revision = subprocess.run(
        ["git", "-C", str(checkout_path), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if actual_revision != revision:
        raise RuntimeError(f"Checked out GUI-Actor source {actual_revision}; expected pinned revision {revision}")
    source_directory = str(checkout_path / "src")
    if source_directory not in sys.path:
        sys.path.insert(0, source_directory)
    return actual_revision

SYSTEM_PROMPT = (
    "You are a GUI agent. You are given a screenshot of the current GUI and a "
    "human instruction. Locate the screen element that corresponds to the instruction."
)


def _sync(torch: Any, device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


class _TimedProcessor:
    """Delegate Transformers processor APIs while measuring its multimodal tensor conversion."""

    def __init__(self, processor: Any, timings: dict[str, float]):
        self.processor = processor
        self.timings = timings

    def __getattr__(self, name: str) -> Any:
        return getattr(self.processor, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        output = self.processor(*args, **kwargs)
        self.timings["decode_preprocess"] += (time.perf_counter() - started) * 1000
        return output


class GUIActorAdapter:
    def __init__(self, config: dict[str, Any], variant: str):
        self.source_revision = _prepare_gui_actor_source(
            config.get("gui_actor_source"),
            local_files_only=bool(config.get("local_files_only", False)),
        )
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig
        from huggingface_hub import snapshot_download

        self.torch = torch
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            raise RuntimeError("GUI-Actor experiment requires the Jetson CUDA device; no CUDA device is available")
        self.dtype = torch.float16 if config.get("dtype", "float16") == "float16" else torch.bfloat16
        model_id = config["id"]
        revision = config["revision"]
        cache_dir = config.get("cache_dir")
        local_files_only = bool(config.get("local_files_only", False))
        expected_weights = config.get("expected_base_weights_sha256")
        expected_config = config.get("expected_base_config_sha256")
        if bool(expected_weights) != bool(expected_config):
            raise ValueError("Pinned base identity requires both expected weights and config SHA-256 values")
        if expected_weights:
            snapshot = Path(snapshot_download(
                repo_id=model_id, revision=revision, cache_dir=cache_dir,
                local_files_only=local_files_only,
            ))
            observed_weights = self._sha256(snapshot / "model.safetensors")
            observed_config = self._sha256(snapshot / "config.json")
            if observed_weights != expected_weights or observed_config != expected_config:
                raise RuntimeError(
                    "Cached GUI-Actor snapshot identity mismatch: "
                    f"weights={observed_weights}, config={observed_config}"
                )
        self.base_weights_sha256 = expected_weights
        self.base_config_sha256 = expected_config
        self.processor = AutoProcessor.from_pretrained(
            model_id, revision=revision, cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        if config.get("model_architecture") == "qwen2_5_vl":
            from gui_actor.modeling_qwen25vl import Qwen2_5_VLForConditionalGenerationWithPointer

            model_class = Qwen2_5_VLForConditionalGenerationWithPointer
        else:
            from gui_actor.modeling import Qwen2VLForConditionalGenerationWithPointer

            model_class = Qwen2VLForConditionalGenerationWithPointer

        kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "device_map": "cuda:0",
            "revision": revision,
            "cache_dir": cache_dir,
            "attn_implementation": config.get("attention", "sdpa"),
            "local_files_only": local_files_only,
        }
        quantization = config.get("quantization", "none")
        protected_modules = config.get(
            "quantization_skip_modules",
            ["lm_head", "multi_patch_pointer_head", "visual"],
        )
        if quantization in ("int8", "nf4"):
            from voice_control.gui_actor_compat import DispatchableGUIActor

            model_class = DispatchableGUIActor
        if quantization == "int8":
            prepacked_dir = config.get("prepacked_int8_dir")
            if prepacked_dir:
                # The snapshot declares BNB INT8 metadata. Install its serialized
                # int8 tensors/scales directly through a process-scoped loader;
                # never call Int8Params.to(cuda) on a CPU-backed parameter.
                from grounding.prepacked_bnb import direct_prepacked_bnb8_loader

                kwargs.pop("revision", None)
                kwargs.pop("cache_dir", None)
                kwargs["local_files_only"] = True
                kwargs["low_cpu_mem_usage"] = True
                manifest_path = config.get("prepacked_int8_manifest")
                if not manifest_path:
                    raise RuntimeError("Prepacked INT8 loading requires its repack audit manifest")
                import json
                expected_manifest = json.loads(Path(manifest_path).read_text())
                packed_file = Path(prepacked_dir) / "model.safetensors"
                packed_hash = hashlib.sha256()
                with packed_file.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        packed_hash.update(chunk)
                if packed_hash.hexdigest() != expected_manifest.get("output_sha256"):
                    raise RuntimeError("Prepacked INT8 checkpoint SHA-256 differs from its repack audit")
                if expected_manifest.get("source_sha256") != config.get("expected_checkpoint_weight_sha256"):
                    raise RuntimeError("Prepacked INT8 checkpoint source SHA differs from the pinned teacher")
                if expected_manifest.get("source_config_sha256") != config.get("expected_checkpoint_config_sha256"):
                    raise RuntimeError("Prepacked INT8 source config SHA differs from the pinned teacher")
                with direct_prepacked_bnb8_loader() as load_records:
                    self.model = model_class.from_pretrained(prepacked_dir, **kwargs).eval()
                self.prepacked_int8_load_records = list(load_records)
                expected_names = set(expected_manifest["quantized_modules"])
                loaded_names = {row["name"] for row in self.prepacked_int8_load_records}
                actual_names = {name for name, module in self.model.named_modules()
                                if module.__class__.__name__ == "Linear8bitLt"}
                if loaded_names != expected_names or actual_names != expected_names:
                    raise RuntimeError(
                        f"Prepacked INT8 scope mismatch: loaded={len(loaded_names)}, "
                        f"manifest={len(expected_names)}, actual={len(actual_names)}"
                    )
                for name, module in self.model.named_modules():
                    if name not in expected_names:
                        continue
                    if module.weight.dtype != torch.int8 or module.weight.CB is None or module.weight.SCB is None:
                        raise RuntimeError(f"Prepacked INT8 state is incomplete at {name}")
                self.prepacked_int8_verified = True
            else:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_skip_modules=protected_modules,
                )
        elif quantization == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_use_double_quant=False,
                llm_int8_skip_modules=protected_modules,
            )
        elif quantization == "int4":
            raise RuntimeError(
                "The installed TensorRT Python binding does not expose the upstream GUI-Actor pointer-model INT4 integration; "
                "a full-model INT4 result cannot be claimed by a dequantized or simulated fallback."
            )
        if not config.get("prepacked_int8_dir"):
            self.model = model_class.from_pretrained(model_id, **kwargs).eval()
        self.variant = variant
        self.model_id = model_id
        self.revision = revision
        self.upstream = importlib.import_module("gui_actor.inference")
        self.tokenizer = self.processor.tokenizer
        self.quantization = quantization
        self.response_metadata = {
            "base_weights_sha256": self.base_weights_sha256,
            "base_config_sha256": self.base_config_sha256,
            "source_revision": self.source_revision,
        }
        precision_violations = []
        for module_name, module in self.model.named_modules():
            if module_name.split(".", 1)[0] in protected_modules and module.__class__.__name__.lower().startswith(("linear8bit", "linear4bit")):
                precision_violations.append(f"{module_name} was unexpectedly packed as {module.__class__.__name__}")
        if precision_violations:
            raise RuntimeError("Protected GUI-Actor modules were quantized: " + "; ".join(precision_violations))

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        timings = {"decode_preprocess": 0.0, "model_forward": 0.0, "point_decode": 0.0}
        original_generate = self.model.generate
        original_point_decoder = self.upstream.get_prediction_region_point
        pointer_head_module = self.model.multi_patch_pointer_head
        original_pointer_forward = pointer_head_module.forward

        def timed_generate(*args: Any, **kwargs: Any) -> Any:
            _sync(self.torch, self.device)
            started = time.perf_counter()
            result = original_generate(*args, **kwargs)
            _sync(self.torch, self.device)
            timings["model_forward"] += (time.perf_counter() - started) * 1000
            return result

        def timed_point_decoder(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            result = original_point_decoder(*args, **kwargs)
            timings["point_decode"] += (time.perf_counter() - started) * 1000
            return result

        def timed_pointer_head(*args: Any, **kwargs: Any) -> Any:
            _sync(self.torch, self.device)
            started = time.perf_counter()
            result = original_pointer_forward(*args, **kwargs)
            _sync(self.torch, self.device)
            timings["model_forward"] += (time.perf_counter() - started) * 1000
            return result

        self.model.generate = timed_generate
        pointer_head_module.forward = timed_pointer_head
        self.upstream.get_prediction_region_point = timed_point_decoder
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": command}]},
        ]
        try:
            prediction = self.upstream.inference(
                conversation,
                self.model,
                self.tokenizer,
                _TimedProcessor(self.processor, timings),
                use_placeholder=True,
                topk=3,
            )
        finally:
            self.model.generate = original_generate
            pointer_head_module.forward = original_pointer_forward
            self.upstream.get_prediction_region_point = original_point_decoder

        points = prediction.get("topk_points") or []
        if not points:
            raise RuntimeError(f"GUI-Actor returned no pointer coordinates; output={prediction.get('output_text')!r}")
        x, y = float(points[0][0]), float(points[0][1])
        if not (0 <= x < 1 and 0 <= y < 1):
            raise RuntimeError(f"GUI-Actor returned an out-of-range normalized point: {(x, y)!r}")

        patch_scores = prediction.get("attn_scores")
        width = prediction.get("n_width")
        height = prediction.get("n_height")
        scores = self.torch.as_tensor(patch_scores).detach().float().cpu().flatten().tolist() if patch_scores is not None else None
        return {
            "x": x,
            "y": y,
            "raw": prediction.get("output_text"),
            "patch_grid": {"width": width, "height": height} if width and height else None,
            "patch_scores": scores,
            "dtype": str(self.dtype).replace("torch.", ""),
            "device": self.device,
            "timings_ms": timings,
        }

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


class GoClickAdapter:
    """GoClick's released coordinate-token path; its output is not a GUI-Actor patch score."""

    def __init__(self, config: dict[str, Any], variant: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.torch = torch
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            raise RuntimeError("GoClick board comparison requires the Jetson CUDA device; no CUDA device is available")
        self.dtype = torch.float16 if config.get("dtype", "float16") == "float16" else torch.bfloat16
        kwargs = {
            "trust_remote_code": True,
            "revision": config["revision"],
            "cache_dir": config.get("cache_dir"),
            "torch_dtype": self.dtype,
            "device_map": "cuda:0",
        }
        self.model = AutoModelForCausalLM.from_pretrained(config["id"], **kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(
            config["id"], trust_remote_code=True, revision=config["revision"], cache_dir=config.get("cache_dir")
        )
        self.variant = variant
        self.model_id = config["id"]
        self.revision = config["revision"]
        self.quantization = "none"

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        intent = command.strip()
        prompt = f"I want to {intent[0].lower() + intent[1:]}. Please locate the target element I should interact with. (Output the center coordinates of the target)"
        timings = {"decode_preprocess": 0.0, "model_forward": 0.0, "point_decode": 0.0}
        started = time.perf_counter()
        inputs = self.processor(images=image, text=prompt, return_tensors="pt", do_resize=True)
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        timings["decode_preprocess"] = (time.perf_counter() - started) * 1000
        _sync(self.torch, self.device)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=64, use_cache=True)
        _sync(self.torch, self.device)
        timings["model_forward"] = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        text = self.processor.tokenizer.batch_decode(output, skip_special_tokens=False)[0]
        matches = re.findall(r"<loc_(\d+)>,<loc_(\d+)>", text)
        if not matches:
            raise RuntimeError(f"GoClick output contains no <loc_x>,<loc_y> point: {text!r}")
        x, y = (int(value) / 1000 for value in matches[-1])
        timings["point_decode"] = (time.perf_counter() - started) * 1000
        if not (0 <= x < 1 and 0 <= y < 1):
            raise RuntimeError(f"GoClick returned an out-of-range normalized point: {(x, y)!r}")
        return {
            "x": x,
            "y": y,
            "raw": text,
            "patch_grid": None,
            "patch_scores": None,
            "dtype": str(self.dtype).replace("torch.", ""),
            "device": self.device,
            "timings_ms": timings,
        }


class FixedPointAdapter:
    """Predeclared per-command click points for a no-model desktop overhead control."""

    def __init__(self, config: dict[str, Any], variant: str):
        self.points = config["points"]
        self.variant = variant
        self.model_id = config["id"]
        self.revision = config["revision"]
        self.device = "cpu"
        self.dtype = "control"
        self.quantization = "none"

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        del image
        if command not in self.points:
            raise ValueError(f"No predeclared control point for command {command!r}")
        x, y = self.points[command]
        return {
            "x": float(x), "y": float(y), "raw": "predeclared-control-point",
            "patch_grid": None, "patch_scores": None, "dtype": self.dtype,
            "device": self.device,
            "timings_ms": {"decode_preprocess": 0.0, "model_forward": 0.0, "point_decode": 0.0},
        }


def load_model(variant: str, configured: dict[str, Any]) -> GUIActorAdapter | GoClickAdapter | FixedPointAdapter | Any:
    config = dict(configured)
    if config.get("family") == "gui_actor":
        return GUIActorAdapter(config, variant)
    if config.get("family") == "gui_actor_token_pruned":
        from voice_control.token_pruned_actor import TokenPrunedGUIActorAdapter

        return TokenPrunedGUIActorAdapter(config, variant)
    if config.get("family") == "goclick":
        return GoClickAdapter(config, variant)
    if config.get("family") == "fixed_point_control":
        return FixedPointAdapter(config, variant)
    raise ValueError(f"Unsupported model family for {variant!r}: {config.get('family')!r}")
