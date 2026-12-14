"""Phase 2 model candidates with the Phase 1 normalized click contract."""

from __future__ import annotations

import json
import hashlib
import math
import time
from pathlib import Path
from typing import Any

from PIL import Image

from voice_control.models import GUIActorAdapter


def retained_layer_indices(total: int, keep: int) -> list[int]:
    """Evenly retain blocks while always preserving the first and last."""
    if total < 2 or keep < 2 or keep > total:
        raise ValueError(f"Expected 2 <= keep <= total, got keep={keep}, total={total}")
    return [math.floor(i * (total - 1) / (keep - 1) + 0.5) for i in range(keep)]


class GUIActorStudent:
    """Resized or structurally shortened GUI-Actor using the Phase 1 adapter."""

    def __init__(self, config: dict[str, Any], variant: str):
        self.config = dict(config)
        self.variant = variant
        self.width = int(config.get("width", 1280))
        self.height = int(config.get("height", 720))
        self.depth = config.get("depth")
        checkpoint = config.get("checkpoint_dir")
        if checkpoint:
            checkpoint = str(Path(checkpoint).expanduser().resolve())
            self.config["id"] = checkpoint
        self.adapter = GUIActorAdapter(self.config, variant)
        self.model_id = self.adapter.model_id
        self.revision = self.adapter.revision
        self.device = self.adapter.device
        self.dtype = self.adapter.dtype
        self.quantization = self.adapter.quantization
        if checkpoint:
            pruning_report = Path(checkpoint) / "phase2-pruning.json"
            if not pruning_report.is_file():
                raise FileNotFoundError(f"Pruned checkpoint is missing provenance metadata: {pruning_report}")
            pruning = json.loads(pruning_report.read_text())
            self.retained_layer_indices = pruning["retained_layer_indices"]
            self.retained_vision_layer_indices = pruning.get("retained_vision_layer_indices")
        elif self.depth is not None:
            self._prune_layers(int(self.depth))

        head_checkpoint = config.get("pointer_head_checkpoint")
        adaptation_checkpoint = config.get("vision_adaptation_checkpoint")
        if head_checkpoint and adaptation_checkpoint:
            raise ValueError("Specify either pointer_head_checkpoint or vision_adaptation_checkpoint, not both")
        if adaptation_checkpoint:
            adaptation_checkpoint = Path(adaptation_checkpoint).expanduser().resolve()
            saved = self.adapter.torch.load(adaptation_checkpoint, map_location="cpu", weights_only=False)
            if saved.get("format") != "phase2-native-vision-adaptation-v1":
                raise ValueError(f"Unsupported vision adaptation checkpoint format: {saved.get('format')!r}")
            expected_parent = config.get("adaptation_parent", variant)
            if saved.get("candidate") != expected_parent:
                raise ValueError(f"Vision adaptation checkpoint parent {saved.get('candidate')!r} does not match {expected_parent!r}")
            pruning_path = Path(checkpoint).expanduser().resolve() / "phase2-pruning.json"
            pruning_sha = hashlib.sha256(pruning_path.read_bytes()).hexdigest()
            if saved.get("pruning_metadata_sha256") != pruning_sha:
                raise ValueError("Vision adaptation checkpoint belongs to a different pruned architecture")
            state = saved["state_dict"]
            self.adapter.model.visual.blocks[-1].load_state_dict(state["vision_block"], strict=True)
            self.adapter.model.multi_patch_pointer_head.load_state_dict(state["pointer_head"], strict=True)
            self.vision_adaptation_checkpoint = str(adaptation_checkpoint)
            self.vision_adaptation_checkpoint_sha256 = hashlib.sha256(adaptation_checkpoint.read_bytes()).hexdigest()
            self.pointer_head_checkpoint = str(adaptation_checkpoint)
            self.pointer_head_checkpoint_sha256 = self.vision_adaptation_checkpoint_sha256
        else:
            self.vision_adaptation_checkpoint = None
            self.vision_adaptation_checkpoint_sha256 = None
        if head_checkpoint:
            head_checkpoint = Path(head_checkpoint).expanduser().resolve()
            saved = self.adapter.torch.load(head_checkpoint, map_location="cpu", weights_only=False)
            state = saved.get("state_dict", saved)
            self.adapter.model.multi_patch_pointer_head.load_state_dict(state, strict=True)
            self.pointer_head_checkpoint = str(head_checkpoint)
            self.pointer_head_checkpoint_sha256 = hashlib.sha256(head_checkpoint.read_bytes()).hexdigest()
        else:
            if not adaptation_checkpoint:
                self.pointer_head_checkpoint = None
                self.pointer_head_checkpoint_sha256 = None

    def _prune_layers(self, keep: int) -> None:
        layers = self.adapter.model.model.layers
        total = len(layers)
        indices = retained_layer_indices(total, keep)
        self.adapter.model.model.layers = self.adapter.torch.nn.ModuleList([layers[i] for i in indices])
        self.adapter.model.config.num_hidden_layers = keep
        text_config = getattr(self.adapter.model.config, "text_config", None)
        if text_config is not None:
            text_config.num_hidden_layers = keep
        self.retained_layer_indices = indices

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        original_size = image.size
        prepared = image.convert("RGB")
        preprocessing = self.config.get("input_preprocessing", "fixed_bicubic")
        if preprocessing == "aspect_preserving_thumbnail_lanczos":
            prepared.thumbnail((self.width, self.height), Image.Resampling.LANCZOS)
        elif preprocessing == "fixed_bicubic":
            prepared = prepared.resize((self.width, self.height), Image.Resampling.BICUBIC)
        else:
            raise ValueError(f"Unsupported GUI-Actor input preprocessing: {preprocessing!r}")
        result = self.adapter.predict(prepared, command)
        result["x"] = min(max(float(result["x"]), 0.0), math.nextafter(1.0, 0.0))
        result["y"] = min(max(float(result["y"]), 0.0), math.nextafter(1.0, 0.0))
        result["input_size"] = {"width": prepared.width, "height": prepared.height}
        result["original_size"] = {"width": original_size[0], "height": original_size[1]}
        if self.depth is not None:
            result["retained_layer_indices"] = self.retained_layer_indices
        return result


class CompactSpatialStudent:
    """ResNet-18 layer3 plus MiniLM with a trainable spatial matching head."""

    def __init__(self, config: dict[str, Any], variant: str = "compact-resnet18-minilm"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from torchvision.models import ResNet18_Weights, resnet18

        self.torch = torch
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu" and config.get("require_cuda", False):
            raise RuntimeError("Compact student was configured to require CUDA, but CUDA is unavailable")
        self.width = int(config.get("width", 768))
        self.height = int(config.get("height", 432))
        self.max_text_tokens = int(config.get("max_text_tokens", 48))
        vision = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.vision = torch.nn.Sequential(vision.conv1, vision.bn1, vision.relu, vision.maxpool, vision.layer1, vision.layer2, vision.layer3).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(config.get("text_id", "sentence-transformers/all-MiniLM-L6-v2"), revision=config.get("text_revision"))
        self.text = AutoModel.from_pretrained(config.get("text_id", "sentence-transformers/all-MiniLM-L6-v2"), revision=config.get("text_revision")).to(self.device).eval()
        if self.device.startswith("cuda"):
            self.vision.to(dtype=torch.float16)
            self.text.to(dtype=torch.float16)
        for module in (self.vision, self.text):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        self.visual_projection = torch.nn.Linear(258, 128).to(self.device)
        self.text_projection = torch.nn.Linear(int(self.text.config.hidden_size), 128).to(self.device)
        head_checkpoint = config.get("head_checkpoint")
        if head_checkpoint:
            checkpoint = torch.load(Path(head_checkpoint).expanduser(), map_location="cpu", weights_only=False)
            weights = checkpoint.get("state_dict", checkpoint)
            self.visual_projection.load_state_dict({"weight": weights["visual.weight"], "bias": weights["visual.bias"]})
            self.text_projection.load_state_dict({"weight": weights["text.weight"], "bias": weights["text.bias"]})
        weights = ResNet18_Weights.IMAGENET1K_V1
        encoder_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.mean = torch.tensor(weights.transforms().mean, device=self.device, dtype=encoder_dtype).view(1, 3, 1, 1)
        self.std = torch.tensor(weights.transforms().std, device=self.device, dtype=encoder_dtype).view(1, 3, 1, 1)
        self.model_id = "resnet18-layer3+all-MiniLM-L6-v2"
        self.revision = config.get("text_revision", "unresolved; record downloaded weight digest")
        self.variant = variant
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.quantization = "none"

    def score_features(self, visual: Any, text_embedding: Any) -> Any:
        torch = self.torch
        _, _, height, width = visual.shape
        ys = (torch.arange(height, device=visual.device, dtype=visual.dtype) + 0.5) / height
        xs = (torch.arange(width, device=visual.device, dtype=visual.dtype) + 0.5) / width
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        positions = torch.stack((xx, yy), dim=-1).reshape(1, height * width, 2).expand(visual.shape[0], -1, -1)
        cells = visual.flatten(2).transpose(1, 2)
        image_vec = torch.nn.functional.normalize(self.visual_projection(torch.cat((cells.float(), positions.float()), dim=-1)), dim=-1)
        text_vec = torch.nn.functional.normalize(self.text_projection(text_embedding.float()), dim=-1)
        return (image_vec * text_vec.unsqueeze(1)).sum(-1).reshape(-1, height, width) * 10.0

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        torch = self.torch
        started = time.perf_counter()
        image = image.convert("RGB").resize((self.width, self.height), Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(__import__("numpy").array(image)).to(self.device).permute(2, 0, 1).float().div_(255).unsqueeze(0)
        pixels = pixels.to(dtype=self.mean.dtype)
        pixels = (pixels - self.mean) / self.std
        text_inputs = self.tokenizer(command, return_tensors="pt", truncation=True, max_length=self.max_text_tokens).to(self.device)
        with torch.inference_mode():
            visual = self.vision(pixels)
            output = self.text(**text_inputs)
            mask = text_inputs["attention_mask"].unsqueeze(-1).to(output.last_hidden_state.dtype)
            text_embedding = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1)
        with torch.inference_mode():
            logits = self.score_features(visual, text_embedding)
            probabilities = torch.softmax(logits.float().flatten(1), dim=-1)
        index = int(probabilities.argmax(-1).item())
        grid_h, grid_w = logits.shape[-2:]
        x = (index % grid_w + 0.5) / grid_w
        y = (index // grid_w + 0.5) / grid_h
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        return {"x": x, "y": y, "raw": None, "patch_grid": {"width": grid_w, "height": grid_h}, "patch_scores": probabilities[0].cpu().tolist(), "dtype": "float32", "device": self.device, "timings_ms": {"decode_preprocess": 0.0, "model_forward": elapsed, "point_decode": 0.0}, "input_size": {"width": self.width, "height": self.height}}


def load_student(config: dict[str, Any], variant: str | None = None) -> GUIActorStudent | CompactSpatialStudent:
    name = variant or config.get("name", "phase2-student")
    if config.get("family") == "compact":
        return CompactSpatialStudent(config, name)
    if config.get("family") == "gui_actor":
        return GUIActorStudent(config, name)
    raise ValueError(f"Unsupported Phase 2 candidate family: {config.get('family')!r}")
