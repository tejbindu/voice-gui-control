"""Adapt the pinned GUI-Actor output to Accelerate's device dispatch."""

from dataclasses import dataclass
from functools import wraps

from torch import Tensor
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLCausalLMOutputWithPast

from gui_actor.modeling import (
    Qwen2VLForConditionalGenerationWithPointer,
    QwenVLwithVisionHeadOutputWithPast,
)


@dataclass
class _DispatchablePointerOutput(Qwen2VLCausalLMOutputWithPast):
    lm_loss: Tensor | None = None
    pointer_loss: Tensor | None = None
    pointer_scores: list[Tensor] | None = None


class DispatchableGUIActor(Qwen2VLForConditionalGenerationWithPointer):
    @wraps(Qwen2VLForConditionalGenerationWithPointer.forward)
    def forward(self, *args, **kwargs):
        output = super().forward(*args, **kwargs)
        if not isinstance(output, QwenVLwithVisionHeadOutputWithPast):
            return output

        # Accelerate rebuilds mapping outputs with type(output)(mapping).
        # Upstream binds that mapping to lm_loss, leaving logits and hidden_states empty.
        return _DispatchablePointerOutput(
            **output,
            lm_loss=output.lm_loss,
            pointer_loss=output.pointer_loss,
            pointer_scores=output.pointer_scores,
        )
