"""Resident-service adapter for the tested GUI-Actor original-index token path."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from PIL import Image

BASE_REVISION = "8f87b366d004425a9823502553e2097c71116ece"
SOURCE_REVISION = "23f27214d5043bc79dce3523af030364aadc4a0e"
BASE_WEIGHTS_SHA256 = "63c798ba4fe73c9a92c4d15fa58ca9739774d83bfcd7911d5d2c58310fbd9146"
BASE_CONFIG_SHA256 = "9257be0c7c2905e7c073f1e488815f4d707535db8ab3c5f5b38c6e790a0b2da4"
ADAPTED_CHECKPOINT_SHA256 = "98ab7474a275b40809edcb027a1aa3ed7bfadad6e70fedbbb6a03a997400175a"
KEEP_GROUPS = 299
TOTAL_GROUPS = 1196
CANVAS_SIZE = (1280, 720)
CHECKPOINT_METADATA = {
    "format": "phase3-spatial-ranking-recovery-v1",
    "condition": "labels-only",
    "seed": 690,
    "epoch": 3,
    "keep_groups": 359,
    "trainable_scope": "final_retained_vision_block+native_pointer_head",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_fixed25_config(config: dict[str, Any]) -> None:
    """Pure configuration gate used before importing/loading any model code."""
    if config.get("family") != "gui_actor_token_pruned":
        raise ValueError("fixed25 variants require family=gui_actor_token_pruned")
    if config.get("revision") != BASE_REVISION or config.get("source_revision") != SOURCE_REVISION:
        raise ValueError("fixed25 variant does not identify the pinned GUI-Actor model/source")
    if config.get("dtype") != "float16" or config.get("quantization") != "none":
        raise ValueError("fixed25 deployment requires the pinned full-depth FP16 base")
    if (config.get("width"), config.get("height")) != CANVAS_SIZE:
        raise ValueError("fixed25 deployment requires native 1280x720 inputs")
    if config.get("keep_groups") != KEEP_GROUPS or config.get("total_groups") != TOTAL_GROUPS:
        raise ValueError("fixed25 deployment must retain exactly 299/1196 original merge groups")
    if config.get("selector") != "grounding.token_pruning_forward.fast_select":
        raise ValueError("fixed25 deployment selector differs from the verified original-index selector")
    if config.get("expected_base_weights_sha256") != BASE_WEIGHTS_SHA256:
        raise ValueError("fixed25 base weight identity is not the pinned GUI-Actor checkpoint")
    if config.get("expected_base_config_sha256") != BASE_CONFIG_SHA256:
        raise ValueError("fixed25 base config identity is not the pinned GUI-Actor config")
    if not config.get("local_files_only", False):
        raise ValueError("deployment variants must load the already staged source and model cache offline")
    mode = config.get("deployment_mode")
    if mode == "original-fixed25":
        if config.get("adaptation_checkpoint") or config.get("expected_adaptation_sha256"):
            raise ValueError("original fixed25 must not load an adaptation checkpoint")
    elif mode == "adapted-fixed25":
        if config.get("expected_adaptation_sha256") != ADAPTED_CHECKPOINT_SHA256:
            raise ValueError("adapted fixed25 checkpoint SHA-256 differs from the approved epoch-3 anchor")
        if not config.get("adaptation_checkpoint"):
            raise ValueError("adapted fixed25 requires an explicit epoch-3 checkpoint path")
    else:
        raise ValueError(f"unsupported token-pruned deployment mode: {mode!r}")


def validate_adaptation_metadata(metadata: dict[str, Any]) -> None:
    for key, expected in CHECKPOINT_METADATA.items():
        if metadata.get(key) != expected:
            raise ValueError(f"adaptation checkpoint metadata mismatch for {key}")
    if "30.02%" not in str(metadata.get("budget", "")):
        raise ValueError("adaptation checkpoint is not the approved fixed30-trained anchor")
    if not isinstance(metadata.get("vision_block"), dict) or not isinstance(metadata.get("pointer_head"), dict):
        raise ValueError("adaptation checkpoint lacks the approved vision-block and pointer-head state")


class TokenPrunedGUIActorAdapter:
    """Thin service wrapper around the canonical pre-encoder fixed25 forward path."""

    def __init__(self, config: dict[str, Any], variant: str):
        config = dict(config)
        validate_fixed25_config(config)
        self.config = config
        self.variant = variant
        self.model_id = config["id"]
        self.revision = config["revision"]
        self.quantization = "none"
        self.dtype = "float16"
        self.keep_groups = KEEP_GROUPS
        self.selector_name = config["selector"]
        checkpoint_path = config.get("adaptation_checkpoint")
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve() if checkpoint_path else None

        # Fail on a missing or altered adapter before allocating the large base model.
        if self.checkpoint_path is not None:
            observed = sha256_file(self.checkpoint_path)
            if observed != config["expected_adaptation_sha256"]:
                raise RuntimeError(f"Adaptation checkpoint SHA-256 mismatch: {observed}")

        from grounding.token_pruning_forward import Trial, fast_select

        self._fast_select = fast_select
        self.trial = Trial(config, KEEP_GROUPS)
        self.model = self.trial.model
        self.adapter = self.trial.adapter
        if self.adapter.source_revision != SOURCE_REVISION:
            raise RuntimeError("Loaded GUI-Actor source revision differs from the deployment contract")
        if self.adapter.dtype != self.adapter.torch.float16 or len(self.model.visual.blocks) != 32 or len(self.model.model.layers) != 28:
            raise RuntimeError("Loaded model is not the pinned full-depth FP16 GUI-Actor base")
        if self.adapter.base_weights_sha256 != BASE_WEIGHTS_SHA256 or self.adapter.base_config_sha256 != BASE_CONFIG_SHA256:
            raise RuntimeError("Loaded model snapshot bytes do not match the deployment contract")

        if self.checkpoint_path is not None:
            saved = self.adapter.torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            validate_adaptation_metadata(saved)
            self.model.visual.blocks[-1].load_state_dict(saved["vision_block"], strict=True)
            self.model.multi_patch_pointer_head.load_state_dict(saved["pointer_head"], strict=True)
            self.model.visual.blocks[-1].half().eval()
            self.model.multi_patch_pointer_head.half().eval()
            del saved
            self.adaptation_sha256 = ADAPTED_CHECKPOINT_SHA256
        else:
            self.adaptation_sha256 = None

        self.device = self.adapter.device
        self.response_metadata = {
            "budget": "fixed25",
            "retained_merge_groups": KEEP_GROUPS,
            "total_merge_groups": TOTAL_GROUPS,
            "selector": self.selector_name,
            "base_weights_sha256": BASE_WEIGHTS_SHA256,
            "base_config_sha256": BASE_CONFIG_SHA256,
            "source_revision": SOURCE_REVISION,
            "adaptation_checkpoint_sha256": self.adaptation_sha256,
        }

    def predict(self, image: Image.Image, command: str) -> dict[str, Any]:
        image = image.convert("RGB")
        if image.size != CANVAS_SIZE:
            raise ValueError(f"fixed25 deployment requires native 1280x720 input, got {image.size}")
        if not command.strip():
            raise ValueError("command must not be blank")

        selector_started = time.perf_counter()
        selected, _facts = self._fast_select(image, KEEP_GROUPS)
        selector_ms = (time.perf_counter() - selector_started) * 1000
        if len(selected) != KEEP_GROUPS or selected != sorted(set(selected)):
            raise RuntimeError("fixed25 selector did not return 299 sorted, unique original IDs")

        before = {name: len(values) for name, values in self.trial.stages.items()}
        forward_started = time.perf_counter()
        result = self.trial._forward(image, command, selected)
        forward_ms = (time.perf_counter() - forward_started) * 1000
        stage_ms = {
            name: sum(values[before[name]:])
            for name, values in self.trial.stages.items()
        }
        execution = dict(self.trial.last_execution)
        expected_counts = {
            "vision_patch_tokens_executed": KEEP_GROUPS * 4,
            "vision_merge_groups_executed": KEEP_GROUPS,
            "language_visual_tokens_executed": KEEP_GROUPS,
            "pointer_head_visual_embeddings": KEEP_GROUPS,
        }
        for key, expected in expected_counts.items():
            if execution.get(key) != expected:
                raise RuntimeError(f"fixed25 execution count mismatch for {key}: {execution.get(key)} != {expected}")
        x, y = map(float, result["point"])
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < 1 and 0 <= y < 1):
            raise RuntimeError(f"native pointer decoder returned invalid point {(x, y)}")
        model_forward_ms = stage_ms["vision_encoder"] + stage_ms["language_prefill"] + stage_ms["pointer_head"]
        # Processor/image-token construction time is the residual before model stages.
        processor_ms = max(0.0, forward_ms - sum(stage_ms.values()))
        selected_sha = hashlib.sha256(
            json.dumps(selected, separators=(",", ":")).encode()
        ).hexdigest()
        return {
            "x": x,
            "y": y,
            "raw": "gui-actor-native-pointer-fixed25",
            "patch_grid": {"width": 46, "height": 26},
            "patch_scores": None,
            "dtype": "float16",
            "device": self.device,
            "selected_ids_sha256": selected_sha,
            "execution": execution,
            "timings_ms": {
                "decode_preprocess": processor_ms,
                "selector": selector_ms,
                "model_forward": model_forward_ms,
                "point_decode": stage_ms["point_decode"],
            },
        }
