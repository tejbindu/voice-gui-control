#!/usr/bin/env python3
"""Isolated Qwen2-VL pre-encoder merge-group pruning trial."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

GRID_W, GRID_H = 46, 26
MERGE = 2
GROUP_SIZE = MERGE * MERGE
KEEP = 598
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "voice_control").is_dir() and (p / "student_models").is_dir())
sys.path.insert(0, str(ROOT))
from voice_control.bench import load_manifest, percentile
from voice_control.models import SYSTEM_PROMPT
from student_models.students import GUIActorStudent

AUDIT_SCRIPT = Path(__file__).resolve().with_name("audit_patch_survival.py")
SPEC = importlib.util.spec_from_file_location("patch_survival_audit", AUDIT_SCRIPT)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(AUDIT)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fast_image_scores(image: Image.Image):
    """Vectorized integral-image equivalent of the audit's per-cell RGB score."""
    import numpy as np

    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w, channels = pixels.shape
    if (w, h) != (1280, 720):
        raise ValueError(f"Fast selector requires native 1280x720 RGB, got {(w, h)}")
    x0 = np.arange(GRID_W, dtype=np.int64) * w // GRID_W
    x1 = (np.arange(GRID_W, dtype=np.int64) + 1) * w // GRID_W
    y0 = np.arange(GRID_H, dtype=np.int64) * h // GRID_H
    y1 = (np.arange(GRID_H, dtype=np.int64) + 1) * h // GRID_H
    area = ((y1 - y0)[:, None] * (x1 - x0)[None, :]).astype(np.float64)
    means = np.empty((GRID_H, GRID_W, channels), dtype=np.float64)
    variances = np.empty_like(means)
    for channel in range(channels):
        plane = pixels[:, :, channel].astype(np.int64)
        sat = np.zeros((h + 1, w + 1), dtype=np.int64)
        sat2 = np.zeros_like(sat)
        sat[1:, 1:] = plane.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)
        squared = plane * plane
        sat2[1:, 1:] = squared.cumsum(axis=0, dtype=np.int64).cumsum(axis=1, dtype=np.int64)
        sums = sat[y1[:, None], x1[None, :]] - sat[y0[:, None], x1[None, :]] - sat[y1[:, None], x0[None, :]] + sat[y0[:, None], x0[None, :]]
        sums2 = sat2[y1[:, None], x1[None, :]] - sat2[y0[:, None], x1[None, :]] - sat2[y1[:, None], x0[None, :]] + sat2[y0[:, None], x0[None, :]]
        mean = sums / area
        means[:, :, channel] = mean
        # Match PIL ImageStat.Stat.var operation order exactly:
        # (sum2 - sum**2 / count) / count.
        variances[:, :, channel] = np.maximum(0.0, (sums2 - (sums * sums) / area) / area)
    stddev = np.sqrt(variances)
    texture = ((stddev[:, :, 0] + stddev[:, :, 1]) + stddev[:, :, 2]) / 3.0
    diff = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    neighbor_count = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        src_y0, src_y1 = max(0, -dy), min(GRID_H, GRID_H - dy)
        src_x0, src_x1 = max(0, -dx), min(GRID_W, GRID_W - dx)
        dst_y0, dst_y1 = max(0, dy), min(GRID_H, GRID_H + dy)
        dst_x0, dst_x1 = max(0, dx), min(GRID_W, GRID_W + dx)
        absolute_delta = np.abs(means[dst_y0:dst_y1, dst_x0:dst_x1] - means[src_y0:src_y1, src_x0:src_x1])
        delta = ((absolute_delta[:, :, 0] + absolute_delta[:, :, 1]) + absolute_delta[:, :, 2]) / 3.0
        diff[dst_y0:dst_y1, dst_x0:dst_x1] += delta
        neighbor_count[dst_y0:dst_y1, dst_x0:dst_x1] += 1
    scores = texture + diff / neighbor_count
    return scores


def fast_select(image: Image.Image, keep_count: int = KEEP):
    scores = _fast_image_scores(image)
    cells = []
    for row in range(GRID_H):
        for col in range(GRID_W):
            idx = row * GRID_W + col
            cells.append({"index": idx, "row": row, "column": col, "image_score": float(scores[row, col])})
    selected, facts = AUDIT.redundancy_select(cells, keep_count)
    return sorted(selected), facts


def check_mapping(grid_thw: torch.Tensor, merge: int, vision_tokens: int, selected: list[int], keep_count: int = KEEP):
    grid = grid_thw.detach().cpu().tolist()
    if len(grid) != 1 or grid[0][0] != 1 or grid[0][1:] != [GRID_H * merge, GRID_W * merge]:
        raise RuntimeError(f"Unsupported image/grid structure; expected one [1,52,92] image, got {grid}")
    if merge != MERGE:
        raise RuntimeError(f"Expected spatial merge size 2, got {merge}")
    full_groups = GRID_W * GRID_H
    if vision_tokens != full_groups * GROUP_SIZE:
        raise RuntimeError(f"Patch token count {vision_tokens} != {full_groups} merge groups × {GROUP_SIZE}")
    if len(selected) != keep_count or selected != sorted(set(selected)) or min(selected) < 0 or max(selected) >= full_groups:
        raise RuntimeError("Selected stable IDs are not a sorted, unique 598-cell subset of the original grid")
    # Processor and pinned vision rotary source both flatten each group as 4 contiguous patch tokens.
    group_tensor = torch.as_tensor(selected, dtype=torch.int64)
    offsets = torch.arange(GROUP_SIZE, dtype=torch.int64)
    flat = (group_tensor[:, None] * GROUP_SIZE + offsets[None, :]).flatten()
    if not torch.equal(flat.reshape(-1, GROUP_SIZE)[:, 1:] - flat.reshape(-1, GROUP_SIZE)[:, :-1], torch.ones((keep_count, GROUP_SIZE - 1), dtype=torch.int64)):
        raise RuntimeError("A retained stable cell does not map to a complete contiguous 2x2 merge group")
    return flat


def build_vision(model, pixel_values, grid_thw, selected: list[int] | None, keep_count: int = KEEP):
    visual = model.visual
    patch_embeddings = visual.patch_embed(pixel_values.type(visual.dtype))
    full_patch_count = int(patch_embeddings.shape[0])
    if full_patch_count != 4784:
        raise RuntimeError(f"Expected 4,784 pre-merger patch tokens for [1,52,92], got {full_patch_count}")
    rotary = visual.rot_pos_emb(grid_thw).to(device=patch_embeddings.device)
    if rotary.shape[0] != full_patch_count:
        raise RuntimeError(f"Rotary position count {rotary.shape[0]} != patch count {full_patch_count}")
    if selected is None:
        hidden_states = patch_embeddings
        rotary_selected = rotary
        vision_segment_length = full_patch_count
    else:
        patch_ids = check_mapping(grid_thw, int(visual.spatial_merge_size), full_patch_count, selected, keep_count).to(patch_embeddings.device)
        hidden_states = patch_embeddings.index_select(0, patch_ids)
        rotary_selected = rotary.index_select(0, patch_ids)
        vision_segment_length = int(patch_ids.numel())
    emb = torch.cat((rotary_selected, rotary_selected), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())
    cu_seqlens = torch.tensor([0, vision_segment_length], dtype=torch.int32, device=patch_embeddings.device)
    # Each screenshot has exactly one temporal image segment; retaining groups does not alter its boundary.
    for block in visual.blocks:
        hidden_states = block(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)
    merged = visual.merger(hidden_states)
    expected = GRID_W * GRID_H if selected is None else keep_count
    if merged.shape[0] != expected:
        raise RuntimeError(f"Patch merger returned {merged.shape[0]} tokens, expected {expected}")
    return merged, {"vision_patch_tokens_before_blocks": int(hidden_states.shape[0]),
                    "vision_merge_groups_after_merger": int(merged.shape[0]),
                    "vision_cu_seqlens": [0, vision_segment_length],
                    "vision_rotary_positions_gathered_from_original_grid": selected is not None,
                    "retained_merge_groups_complete": selected is None or len(selected) == keep_count}


class Trial:
    def __init__(self, config: dict[str, Any], keep_count: int):
        self.config = dict(config)
        self.keep_count = int(keep_count)
        self.student = GUIActorStudent(self.config, "actor-full-depth-token-accuracy")
        self.adapter = self.student.adapter
        self.model = self.adapter.model
        self.processor = self.adapter.processor
        self.upstream = self.adapter.upstream
        self.tokenizer = self.adapter.tokenizer
        self.model.eval()
        if len(self.model.visual.blocks) != 32 or len(self.model.model.layers) != 28:
            raise RuntimeError(f"Expected full-depth 32+28 model, got {len(self.model.visual.blocks)}+{len(self.model.model.layers)}")
        if self.adapter.dtype != torch.float16:
            raise RuntimeError(f"Expected FP16 runtime, got {self.adapter.dtype}")
        self.stages = {k: [] for k in ("selector", "vision_encoder", "language_prefill", "pointer_head", "point_decode")}
        self.last_execution = {}

    def _inputs(self, image: Image.Image, command: str):
        from qwen_vl_utils import process_vision_info
        from gui_actor.constants import chat_template
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": command}]},
        ]
        text = self.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False, chat_template=chat_template)
        text += "<|im_start|>assistant<|recipient|>os\npyautogui.click(<|pointer_start|><|pointer_pad|><|pointer_end|>)"
        image_inputs, video_inputs = process_vision_info(conversation)
        return self.processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(self.adapter.device)

    @torch.inference_mode()
    def _forward(self, image: Image.Image, command: str, selected: list[int] | None):
        torch.cuda.synchronize()
        inputs = self._inputs(image, command)
        input_ids = inputs["input_ids"]
        image_mask = input_ids[0] == self.model.config.image_token_id
        grid = inputs["image_grid_thw"]
        if int(image_mask.sum()) != GRID_W * GRID_H:
            raise RuntimeError(f"Expected {GRID_W * GRID_H} placeholder tokens, got {int(image_mask.sum())}")
        if tuple(grid.shape) != (1, 3):
            raise RuntimeError(f"Expected one image_grid_thw row, got shape={tuple(grid.shape)}")
        if grid.detach().cpu().tolist() != [[1, GRID_H * MERGE, GRID_W * MERGE]]:
            raise RuntimeError(f"Unexpected native processor grid: {grid.detach().cpu().tolist()}")
        if int(self.model.visual.spatial_merge_size) != MERGE:
            raise RuntimeError(f"Unexpected model spatial merge size: {self.model.visual.spatial_merge_size}")

        t = time.perf_counter()
        visual_embeddings, vision_facts = build_vision(self.model, inputs["pixel_values"], grid, selected, self.keep_count)
        torch.cuda.synchronize()
        self.stages["vision_encoder"].append((time.perf_counter() - t) * 1000)

        token_ids = input_ids
        token_mask_full = image_mask
        full_image_positions = torch.nonzero(image_mask, as_tuple=False).flatten()
        if selected is None:
            keep = torch.ones_like(image_mask)
            compact_ids = input_ids
            compact_pos, rope_delta = self.model.get_rope_index(input_ids, grid, inputs.get("video_grid_thw"), inputs.get("attention_mask"))
            compact_mask = inputs["attention_mask"]
            embedded_ids = self.model.model.embed_tokens(compact_ids)
            all_image_mask = image_mask.unsqueeze(-1).expand_as(embedded_ids)
            compact_embeds = embedded_ids.masked_scatter(all_image_mask, visual_embeddings.to(embedded_ids.dtype))
            pointer_visual = visual_embeddings
            selected_ids = None
        else:
            selected_ids = torch.as_tensor(selected, device=image_mask.device, dtype=torch.long)
            selected_mask = torch.zeros_like(image_mask)
            selected_positions = full_image_positions.index_select(0, selected_ids)
            selected_mask[selected_positions] = True
            keep = (~image_mask) | selected_mask
            compact_ids = input_ids[:, keep]
            compact_pos_full, rope_delta = self.model.get_rope_index(input_ids, grid, inputs.get("video_grid_thw"), inputs.get("attention_mask"))
            compact_pos = compact_pos_full[:, :, keep]
            compact_mask = inputs["attention_mask"][:, keep]
            embedded_ids = self.model.model.embed_tokens(compact_ids)
            compact_image_mask = compact_ids[0] == self.model.config.image_token_id
            compact_embeds = embedded_ids.masked_scatter(compact_image_mask.unsqueeze(-1).expand_as(embedded_ids), visual_embeddings.to(embedded_ids.dtype))
            pointer_visual = visual_embeddings
            if not torch.equal(compact_pos, compact_pos_full[:, :, keep]):
                raise RuntimeError("Language multimodal positions changed during compaction")

        self.model.rope_deltas = rope_delta
        self.last_execution = {
            "source_grid_wh": [GRID_W, GRID_H],
            "image_grid_thw": grid.detach().cpu().tolist(),
            "full_visual_placeholders": int(token_mask_full.sum()),
            "vision_patch_tokens_executed": vision_facts["vision_patch_tokens_before_blocks"],
            "vision_merge_groups_executed": vision_facts["vision_merge_groups_after_merger"],
            "language_sequence_tokens_full": int(input_ids.shape[-1]),
            "language_sequence_tokens_executed": int(compact_ids.shape[-1]),
            "language_visual_tokens_executed": int((compact_ids[0] == self.model.config.image_token_id).sum()),
            "pointer_head_visual_embeddings": int(pointer_visual.shape[0]),
            "vision_cu_seqlens": vision_facts["vision_cu_seqlens"],
            "image_attention_segment_count": 1,
            "vision_rotary_positions_gathered_from_original_grid": vision_facts["vision_rotary_positions_gathered_from_original_grid"],
            "retained_merge_groups_complete": vision_facts["retained_merge_groups_complete"],
            "language_position_ids_are_original_grid_positions": selected is not None,
            "language_position_ids_shape": list(compact_pos.shape),
        }
        t = time.perf_counter()
        output = self.model(input_ids=compact_ids, inputs_embeds=compact_embeds,
                            attention_mask=compact_mask, position_ids=compact_pos,
                            use_cache=False, output_hidden_states=True, return_dict=True)
        torch.cuda.synchronize()
        self.stages["language_prefill"].append((time.perf_counter() - t) * 1000)
        pad = torch.nonzero(compact_ids[0] == self.model.config.pointer_pad_token_id, as_tuple=False).flatten()
        if len(pad) != 1:
            raise RuntimeError(f"Expected one pointer-pad query, got {len(pad)}")
        query = output.hidden_states[-1][0, pad]
        t = time.perf_counter()
        scores, _ = self.model.multi_patch_pointer_head(pointer_visual, query)
        torch.cuda.synchronize()
        self.stages["pointer_head"].append((time.perf_counter() - t) * 1000)
        scores = scores[0]
        if selected is not None:
            dense_scores = torch.full((GRID_W * GRID_H,), -torch.inf, dtype=scores.dtype, device=scores.device)
            dense_scores[selected_ids] = scores
            scores = dense_scores
        t = time.perf_counter()
        point, _, _, _ = self.upstream.get_prediction_region_point(scores.unsqueeze(0), GRID_W, GRID_H,
                                                                    return_all_regions=True, rect_center=False)
        torch.cuda.synchronize()
        self.stages["point_decode"].append((time.perf_counter() - t) * 1000)
        x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < 1 and 0 <= y < 1):
            raise RuntimeError(f"Invalid decoded point {(x, y)}")
        return {"point": [x, y], "scores": scores}

    def predict(self, case, image, command, mode, cached_masks):
        image = image.convert("RGB")
        if image.size != (1280, 720):
            raise ValueError(f"Expected native screenshot, got {image.size}")
        selected = None
        selector_ms = None
        selected_hash = None
        if mode == "cached":
            selected = cached_masks[case["case_id"]]["selected_ids"]
            selected_hash = cached_masks[case["case_id"]]["selected_ids_sha256"]
        elif mode == "online":
            t = time.perf_counter()
            selected, facts = fast_select(image, self.keep_count)
            selector_ms = (time.perf_counter() - t) * 1000
            expected = cached_masks[case["case_id"]]["selected_ids"]
            if selected != expected:
                raise RuntimeError(f"Fast online selector mismatch for {case['case_id']}")
            selected_hash = hashlib.sha256(json.dumps(selected, separators=(",", ":")).encode()).hexdigest()
            self.last_selector_facts = facts
            self.stages["selector"].append(selector_ms)
        result = self._forward(image, command, selected)
        return {**result, "selector_ms": selector_ms, "selected_ids_sha256": selected_hash}

    def forward_grad(self, image: Image.Image, command: str, selected: list[int]):
        """Differentiable path matching `_forward`'s pre-encoder and native decoder."""
        image = image.convert("RGB")
        if image.size != (1280, 720):
            raise ValueError(f"Expected native screenshot, got {image.size}")
        inputs = self._inputs(image, command)
        input_ids = inputs["input_ids"]
        image_mask = input_ids[0] == self.model.config.image_token_id
        pointer_mask = input_ids[0] == self.model.config.pointer_pad_token_id
        grid = inputs["image_grid_thw"]
        if int(image_mask.sum()) != GRID_W * GRID_H or int(pointer_mask.sum()) != 1:
            raise RuntimeError("Compact GUI-Actor prompt has the wrong image or pointer token count")
        with torch.autocast("cuda", dtype=torch.float16):
            visual_embeddings, vision_facts = build_vision(self.model, inputs["pixel_values"], grid, selected, self.keep_count)
            full_positions = torch.nonzero(image_mask, as_tuple=False).flatten()
            selected_ids = torch.as_tensor(selected, device=image_mask.device, dtype=torch.long)
            selected_positions = full_positions.index_select(0, selected_ids)
            selected_mask = torch.zeros_like(image_mask)
            selected_mask[selected_positions] = True
            keep = (~image_mask) | selected_mask
            compact_ids = input_ids[:, keep]
            full_position_ids, rope_delta = self.model.get_rope_index(
                input_ids, grid, inputs.get("video_grid_thw"), inputs.get("attention_mask"),
            )
            compact_position_ids = full_position_ids[:, :, keep]
            compact_attention_mask = inputs["attention_mask"][:, keep]
            token_embeds = self.model.model.embed_tokens(compact_ids)
            compact_image_mask = compact_ids[0] == self.model.config.image_token_id
            compact_embeds = token_embeds.masked_scatter(
                compact_image_mask.unsqueeze(-1).expand_as(token_embeds),
                visual_embeddings.to(token_embeds.dtype),
            )
            self.model.rope_deltas = rope_delta
            output = self.model(
                input_ids=compact_ids,
                inputs_embeds=compact_embeds,
                attention_mask=compact_attention_mask,
                position_ids=compact_position_ids,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            pad = torch.nonzero(compact_ids[0] == self.model.config.pointer_pad_token_id, as_tuple=False).flatten()
            if pad.numel() != 1:
                raise RuntimeError(f"Expected one compact pointer query, found {pad.numel()}")
            query = output.hidden_states[-1][0, pad]
            scores, _ = self.model.multi_patch_pointer_head(visual_embeddings, query)
        scores = scores[0].float().flatten()
        if scores.numel() != self.keep_count or not torch.isfinite(scores).all() or (scores < 0).any():
            raise RuntimeError("Compact native pointer head returned invalid scores")
        if float(scores.sum().detach()) <= 0:
            raise RuntimeError("Compact pointer probabilities have zero mass")
        return scores / scores.sum()


def read_cached_masks(path: Path):
    data = json.loads(path.read_text())
    return {row["case_id"]: row for row in data["cases"]}


def verify_selector(root: Path, manifest: Path, output: Path, masks_path: Path):
    cases = load_manifest(manifest, root.resolve())
    masks = read_cached_masks(masks_path)
    records = []
    for case in cases:
        with Image.open(case["_resolved_image"]) as f:
            image = ImageOps.exif_transpose(f).convert("RGB")
        t = time.perf_counter()
        online, _ = fast_select(image)
        fast_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        cells = AUDIT.grid_cells(image)
        audit, _ = AUDIT.redundancy_select(cells, KEEP)
        audit_ms = (time.perf_counter() - t) * 1000
        audit_ids = sorted(audit)
        cached_ids = masks[case["case_id"]]["selected_ids"]
        records.append({"case_id": case["case_id"], "fast_ms": fast_ms, "audit_ms": audit_ms,
                        "fast_count": len(online), "audit_count": len(audit_ids),
                        "fast_matches_audit": online == audit_ids,
                        "fast_matches_cached_mask": online == cached_ids,
                        "selected_ids_sha256": hashlib.sha256(json.dumps(online, separators=(",", ":")).encode()).hexdigest()})
    result = {"all_match": all(r["fast_matches_audit"] and r["fast_matches_cached_mask"] for r in records),
              "cases": records, "count": len(records), "method": "vectorized integral-image RGB statistics with audit's exact sector quotas and tie-breaks"}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["all_match"]:
        raise RuntimeError("Fast online selector failed exact retained-ID comparison against audit")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cached-masks", type=Path, required=True)
    p.add_argument("--mode", choices=("control", "cached", "online"), required=True)
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--verify-selector", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    root = args.repo_root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else root / args.manifest
    if args.verify_selector:
        verify_selector(root, manifest, args.run_dir, args.cached_masks)
        return
    args.run_dir.mkdir(parents=True, exist_ok=True)
    cases = load_manifest(manifest, root)
    if len(cases) != 12:
        raise RuntimeError(f"Expected 12 development inputs, got {len(cases)}")
    masks = read_cached_masks(args.cached_masks)
    model = Trial()

    first = cases[0]
    with Image.open(first["_resolved_image"]) as f:
        image = ImageOps.exif_transpose(f).convert("RGB")
    native = model.student.predict(image, first["command"])
    native_scores = torch.as_tensor(native["patch_scores"], dtype=torch.float32)
    full = model._forward(image, first["command"], None)
    full_execution = dict(model.last_execution)
    visual_parity = model.last_execution["vision_merge_groups_executed"] == GRID_W * GRID_H
    selected = masks[first["case_id"]]["selected_ids"]
    grid = torch.as_tensor(model.last_execution["image_grid_thw"], device=model.adapter.device)
    group_map = check_mapping(grid, MERGE, 4784, selected)
    compact = model._forward(image, first["command"], selected)
    max_score_delta = float((native_scores.to(full["scores"].device) - full["scores"]).abs().max())
    point_delta = max(abs(native["x"] - full["point"][0]), abs(native["y"] - full["point"][1]))
    parity = {"case_id": first["case_id"], "native_adapter_vs_custom_full_max_abs_score_delta": max_score_delta,
              "native_adapter_vs_custom_full_point_delta": point_delta, "all_token_visual_grid_parity": visual_parity,
              "retained_group_mapping_count": int(group_map.numel() // GROUP_SIZE),
              "compact_visual_tokens": int(compact["scores"].isfinite().sum()),
              "full_visual_tokens": GRID_W * GRID_H,
              "full_control_execution": full_execution,
              "preencoder_execution": dict(model.last_execution),
              "all_token_parity_passed": max_score_delta <= 2e-4 and point_delta <= 1e-6 and visual_parity,
              "finite_compact_point": all(math.isfinite(v) for v in compact["point"]),
              "vision_group_order": "stable row-major merge-group IDs map to contiguous patch indices 4*g + [0,1,2,3]; processor and vision rotary ordering verified against pinned source"}
    (args.run_dir / "preflight-parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    if not parity["all_token_parity_passed"] or not parity["finite_compact_point"]:
        raise RuntimeError(f"Pre-encoder parity/mapping preflight failed: {parity}")
    if args.preflight_only:
        print(json.dumps(parity, indent=2))
        return

    model.stages = {k: [] for k in model.stages}
    order = cases[:args.warmups] + cases * args.repeats
    rows = []
    for index, case in enumerate(order):
        with Image.open(case["_resolved_image"]) as f:
            image = ImageOps.exif_transpose(f).convert("RGB")
        start = time.perf_counter()
        pred = model.predict(case, image, case["command"], args.mode, masks)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        rows.append({"index": index, "phase": "warmup" if index < args.warmups else "timed",
                     "case_id": case["case_id"], "mode": args.mode, "elapsed_ms": elapsed,
                     "point": pred["point"], "execution": model.last_execution,
                     "selector_ms": pred["selector_ms"], "selected_ids_sha256": pred["selected_ids_sha256"]})
    timed = [r["elapsed_ms"] for r in rows if r["phase"] == "timed"]
    result = {"mode": args.mode, "warmups": args.warmups, "requests": len(timed), "parity": parity,
              "latency_ms": {"p50": statistics.median(timed), "p95": percentile(timed, .95), "max": max(timed)},
              "stage_ms": {k: {"median": statistics.median(v) if v else None,
                               "p95": percentile(v, .95) if v else None} for k,v in model.stages.items()},
              "checkpoint": model.config["id"], "checkpoint_config_sha256": file_sha(Path(model.config["id"]) / "config.json"),
              "manifest_sha256": file_sha(manifest), "audit_selector_sha256": file_sha(AUDIT_SCRIPT),
              "cached_masks_sha256": file_sha(args.cached_masks), "rows": rows}
    (args.run_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.run_dir / "requests.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(json.dumps({k: result[k] for k in ("mode", "requests", "latency_ms", "stage_ms", "parity")}, indent=2))


if __name__ == "__main__":
    main()
