"""Fork: which device a loader node's text encoder runs on.

ComfyUI picks it in ``comfy.model_management.text_encoder_device`` (GPU when the
VRAM state allows, else CPU) at the moment ``comfy.sd.CLIP`` is built, and keeps
it in the model patcher from then on. Core's ``CLIPLoader`` can override that
with ``device="cpu"``, but ComfyUI-GGUF's loader takes no device at all, so the
choice is applied one level down, where both loaders end up: the two functions
``CLIP.__init__`` asks are replaced for the duration of the load.

This module must not import ``nodes.py``.
"""

from __future__ import annotations

import contextlib
import threading

import torch

import comfy.model_management

INPUT_NAME = "text_encoder_device"
DEFAULT = "default"
CHOICES = (DEFAULT, "cpu", "gpu")
TOOLTIP = (
    "Where the text encoder runs. default: ComfyUI decides (GPU unless VRAM is low). "
    "cpu: load and run in system RAM, slower but leaves the VRAM to the video model. "
    "gpu: run on the GPU even when ComfyUI would have picked the CPU."
)

# The replaced functions are process-wide, so two loads must not overlap.
_LOCK = threading.RLock()


def input_spec():
    """The combo to add to a loader node's optional inputs."""
    return (list(CHOICES), {"default": DEFAULT, "tooltip": TOOLTIP})


def normalize(device) -> str:
    value = str(device or DEFAULT).strip().lower()
    if value == "cuda":
        value = "gpu"
    return value if value in CHOICES else DEFAULT


@contextlib.contextmanager
def forced(device):
    """Make text encoders built inside the block use ``device``.

    "default" changes nothing. "cpu" is core's own ``device="cpu"``: the model is
    loaded to and kept on the CPU. "gpu" only moves the compute device; where the
    model waits between uses stays ComfyUI's decision.
    """
    choice = normalize(device)
    if choice == DEFAULT:
        yield
        return
    management = comfy.model_management
    with _LOCK:
        saved = (management.text_encoder_device, management.text_encoder_offload_device)
        if choice == "cpu":
            cpu = torch.device("cpu")
            management.text_encoder_device = lambda: cpu
            management.text_encoder_offload_device = lambda: cpu
        else:
            management.text_encoder_device = management.get_torch_device
        try:
            yield
        finally:
            management.text_encoder_device, management.text_encoder_offload_device = saved
