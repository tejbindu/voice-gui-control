"""Inference-only adapters for Phase 3 unpruned GUI grounding candidates."""

from __future__ import annotations

import importlib.util
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image


class Seg2ClickAdapter:
    def __init__(self, config: dict[str, Any], variant: str):
        import torch
        from seg2click.predictor import Seg2ClickPredictor

        if not torch.cuda.is_available():
            raise RuntimeError("Seg2Click profile requires CUDA; CPU fallback is disabled")
        self.torch = torch
        source = config.get("source_path")
        if not source:
            from huggingface_hub import snapshot_download

            source = snapshot_download(config["id"], revision=config["revision"], cache_dir=config.get("cache_dir"))
        self.predictor = Seg2ClickPredictor.from_pretrained(
            source, device="cuda:0", dtype=torch.bfloat16,
            attn_implementation=config.get("attn_implementation"),
        )
        self.device = str(self.predictor.device)
        self.dtype = self.predictor.model.dtype
        self.decoder_dtype = next(self.predictor.decoder.parameters()).dtype
        self.processor = getattr(self.predictor, "processor", None)
        self.model = getattr(self.predictor, "model", None)
        self.model_id = config["id"]
        self.revision = config["revision"]
        self.variant = variant

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        result = self.predictor.predict(image, command)
        point = getattr(result, "point", None)
        if point is None:
            raise RuntimeError(f"Seg2Click produced no point: {result!r}")
        x, y = map(float, point)
        if not (0 <= x < 1 and 0 <= y < 1):
            raise RuntimeError(f"Seg2Click point is out of range: {(x, y)!r}")
        mask = getattr(result, "probability", None)
        mask_shape = list(mask.shape) if mask is not None and hasattr(mask, "shape") else None
        return {"x": x, "y": y, "raw": getattr(result, "decode_reason", None), "mask_shape": mask_shape, "processed_size": list(reversed(mask_shape[-2:])) if mask_shape and len(mask_shape) >= 2 else None, "dtype": str(self.dtype), "decoder_dtype": str(self.decoder_dtype), "device": self.device}


class UIVenusGroundingAdapter:
    """Use UI-Venus-1.5 publisher's documented direct-grounding prompt and parser."""

    def __init__(self, config: dict[str, Any], variant: str):
        import torch
        from qwen_vl_utils import process_vision_info
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("UI-Venus profile requires CUDA; CPU fallback is disabled")
        self.torch = torch
        self.device = "cuda:0"
        self.dtype = torch.bfloat16
        model_id, revision = config["id"], config["revision"]
        self.quantization = config.get("quantization", "none")
        load_kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
            "attn_implementation": "sdpa",
            "device_map": {"": self.device},
            "cache_dir": config.get("cache_dir"),
            "local_files_only": True,
        }
        if self.quantization == "nf4":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_use_double_quant=False,
                llm_int8_skip_modules=["lm_head"],
            )
        elif self.quantization != "none":
            raise ValueError(f"Unsupported UI-Venus quantization: {self.quantization!r}")
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, torch_dtype=self.dtype,
            **{key: value for key, value in load_kwargs.items() if key != "torch_dtype"},
        ).eval()
        self.processor = AutoProcessor.from_pretrained(
            model_id, revision=revision, cache_dir=config.get("cache_dir"), local_files_only=True,
        )
        self.process_vision_info = process_vision_info
        self.model_id, self.revision, self.variant = model_id, revision, variant
        packed = [(name, module) for name, module in self.model.named_modules() if module.__class__.__name__ == "Linear4bit"]
        self.quantized_linear_count = len(packed)
        self.higher_precision_linear_modules = [
            name for name, module in self.model.named_modules()
            if isinstance(module, torch.nn.Linear) and name.endswith("lm_head")
        ]
        if self.quantization == "nf4" and not self.quantized_linear_count:
            raise RuntimeError("UI-Venus NF4 was requested but no Linear4bit modules were loaded")
        if self.quantization == "nf4" and not self.higher_precision_linear_modules:
            raise RuntimeError("UI-Venus native language output head was not found in higher precision")

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        instruction = command[:-1] if command.endswith(".") else command
        prompt = (
            "Output the center point of the position corresponding to the following instruction:\n"
            f"{instruction}.\n\nThe output should just be the coordinates of a point, in the format [x,y]. "
            "Additionally, if the task is infeasible (e.g., the task is not related to the image), "
            "the output should be [-1,-1]."
        )
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = self.process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt")
        processor_facts = {"prompt_token_count": int(inputs.input_ids.shape[-1])}
        if getattr(inputs, "image_grid_thw", None) is not None:
            processor_facts["image_grid_thw"] = inputs.image_grid_thw.detach().cpu().tolist()
        if getattr(inputs, "pixel_values", None) is not None:
            processor_facts["pixel_values_shape"] = list(inputs.pixel_values.shape)
        inputs = inputs.to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        tail = [ids[len(prompt_ids):] for ids, prompt_ids in zip(output, inputs.input_ids)]
        raw = self.processor.batch_decode(tail, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
        match = re.fullmatch(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", raw)
        if not match:
            raise RuntimeError(f"UI-Venus output did not match its documented coordinate format: {raw!r}")
        x, y = (float(match.group(1)) / 1000, float(match.group(2)) / 1000)
        if (x, y) == (-0.001, -0.001):
            raise RuntimeError("UI-Venus returned its documented infeasible marker [-1,-1]")
        if not (0 <= x < 1 and 0 <= y < 1):
            raise RuntimeError(f"UI-Venus returned out-of-range coordinates: {(x, y)!r}")
        return {"x": x, "y": y, "raw": raw, "processor_facts": processor_facts, "dtype": "bfloat16", "device": self.device}


def load_adapter(config: dict[str, Any], variant: str):
    family = config["family"]
    if family == "seg2click":
        import transformers
        import torch
        from transformers.utils import is_torch_available

        if importlib.util.find_spec("seg2click") is None:
            raise RuntimeError("Seg2Click runtime blocker: publisher inference package is not installed in the existing isolated Jetson environments; checkpoint download was skipped")
        if not is_torch_available():
            raise RuntimeError(
                f"Seg2Click runtime blocker: Transformers {transformers.__version__} disables "
                f"the installed PyTorch {torch.__version__} (CUDA {torch.version.cuda}); no weights were loaded"
            )
        if importlib.util.find_spec("transformers.models.qwen3_5") is None:
            raise RuntimeError(f"Seg2Click runtime blocker: Transformers {transformers.__version__} has no qwen3_5 model module; publisher repository documents a newer Transformers 5.16.1 environment; checkpoint download was skipped")
        return Seg2ClickAdapter(config, variant)
    if family == "ui_venus":
        import transformers

        from packaging.version import Version

        if Version(transformers.__version__) < Version("4.57.0"):
            raise RuntimeError(f"UI-Venus runtime blocker: Transformers {transformers.__version__} is older than the publisher's documented >=4.57.0 requirement; model weights were not requested")
        if importlib.util.find_spec("transformers.models.qwen3_vl") is None:
            raise RuntimeError(f"UI-Venus runtime blocker: Transformers {transformers.__version__} has no qwen3_vl model module; model weights were not requested")
        return UIVenusGroundingAdapter(config, variant)
    if family == "gui_actor_qwen2_5":
        import torch

        if config.get("quantization", "none") == "none":
            required = int(config["checkpoint_weight_bytes"])
            available = next(
                int(line.split()[1]) * 1024
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
            if required > available:
                raise RuntimeError(
                    f"GUI-Actor-3B memory preflight blocked load: official BF16 weight shards require about {required} bytes, "
                    f"but current MemAvailable is {available} bytes; no load or swap experiment was attempted"
                )
        from student_models.students import GUIActorStudent

        model = GUIActorStudent(config, variant)
        inner = model.adapter
        modules = list(inner.model.named_modules())
        protected_modules = set(
            config.get(
                "quantization_skip_modules",
                ["lm_head", "multi_patch_pointer_head", "visual"],
            )
        )
        inner.quantized_linear_count = sum(module.__class__.__name__ in {"Linear4bit", "Linear8bitLt"} for _, module in modules)
        inner.higher_precision_linear_modules = [
            name for name, module in modules
            if isinstance(module, torch.nn.Linear)
            and name.split(".", 1)[0] in protected_modules
        ]
        return model
    raise ValueError(f"Unsupported Phase 3 profile family: {family!r}")
