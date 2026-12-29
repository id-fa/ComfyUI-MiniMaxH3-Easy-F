"""Nodes this fork adds. Registered from __init__.py next to upstream's.

Imports nodes.py the way upstream's image_nodes.py does; nodes.py never imports
this module.
"""

from __future__ import annotations

import dataclasses
import logging
import os

import comfy.sd
import comfy.utils
import folder_paths

from . import audio_clean
from . import nodes as easy

# Duplicated in web/minimax_h3_easy_f_media.js (the input name pattern there
# does not count, but the order the inputs are walked in must match `pick`).
MAX_MEDIA_SWITCH_INPUTS = 5

# The menu category of every node in the pack: __init__.py puts it on upstream's
# classes too. Duplicated in web/minimax_h3_easy_ui.js (TEXT.category) and in
# h3_latent_upscaler.py, whose V3 schema cannot be patched from there.
CATEGORY = "H3-Easy-F"


class MiniMaxH3EasyMediaSwitch:
    CATEGORY = CATEGORY
    FUNCTION = "pick"
    RETURN_TYPES = (easy.MEDIA_BUNDLE_TYPE,)
    RETURN_NAMES = ("media_bundle",)
    DESCRIPTION = (
        "Pass on the first connected media bundle that holds any media. Muted or bypassed "
        "sources are skipped, so several Media Bridges or Media Loaders can stay wired and be "
        "chosen by bypassing their groups."
    )

    @classmethod
    def INPUT_TYPES(cls):
        # "*" rather than the bundle type on purpose: the frontend resolves a
        # bypassed Media Bridge by passing one of its own "*" inputs through, so
        # this node can be handed an IMAGE where a bundle was wired. A typed
        # input would fail validation for the whole prompt; an untyped one lets
        # `pick` ignore whatever is not a bundle.
        return {
            "required": {},
            "optional": {
                f"media_bundle_{index}": ("*",) for index in range(1, MAX_MEDIA_SWITCH_INPUTS + 1)
            },
        }

    def pick(self, **kwargs):
        # "First bundle with items", not "first bundle": the JS mirror of this
        # (`resolveMediaBundleSource`) resolves `@` mentions against the same
        # choice, and an active source with nothing in it must not win.
        for index in range(1, MAX_MEDIA_SWITCH_INPUTS + 1):
            value = kwargs.get(f"media_bundle_{index}")
            if isinstance(value, easy.MiniMaxH3MediaBundle) and value.items:
                return (value,)
        return (easy.MiniMaxH3MediaBundle(()),)


class _LoraBundle(easy.MiniMaxH3Bundle):
    """A bundle whose transformer is another bundle's with one LoRA on top.

    A subclass because every consumer checks ``isinstance(..., MiniMaxH3Bundle)``;
    the text encoder and the VAEs are the source's own objects. Only ``model_for``
    differs, and it asks the source every time: the source owns the lazy load and
    the FL2VA / REF2VA switch (a Loader) or the connected models (a Model Adapter).
    """

    @classmethod
    def over(cls, source, lora_name: str, strength: float):
        bundle = cls(**{
            field.name: getattr(source, field.name) for field in dataclasses.fields(easy.MiniMaxH3Bundle)
        })
        bundle._lora_source = source
        bundle._lora_name = lora_name
        bundle._lora_strength = strength
        bundle._lora_kind = ""
        bundle._lora_base = None
        bundle._lora_model = None
        return bundle

    def model_for(self, kind: str):
        kind = "ref2va" if kind == "ref2va" else "fl2va"
        with self._lock:
            if self._lora_kind != kind:
                # Let go before asking: a Loader frees the other transformer when
                # the role changes, and the patched clone would keep it alive.
                self._lora_base = None
                self._lora_model = None
            base = self._lora_source.model_for(kind)
            # The patched clone is kept, not rebuilt per run: a new clone has a new
            # patch id, and ComfyUI would re-patch the whole transformer for it.
            if self._lora_model is None or self._lora_base is not base:
                path = folder_paths.get_full_path_or_raise("loras", self._lora_name)
                lora = comfy.utils.load_torch_file(path, safe_load=True)
                self._lora_model = comfy.sd.load_lora_for_models(base, None, lora, self._lora_strength, 0)[0]
                self._lora_base = base
                logging.info(
                    "MiniMax H3 Easy: applied LoRA %s (strength %s) to the %s model",
                    self._lora_name, self._lora_strength, kind,
                )
            self._lora_kind = kind
            return self._lora_model


class MiniMaxH3EasyBundleLora:
    CATEGORY = CATEGORY
    FUNCTION = "apply"
    RETURN_TYPES = ("MINIMAX_H3_BUNDLE",)
    RETURN_NAMES = ("h3_bundle",)
    DESCRIPTION = (
        "Apply a LoRA to the transformer of a MiniMax H3 bundle, whichever of FL2VA / REF2VA the "
        "workflow ends up using. Model only: the text encoder is not patched. Chain several of "
        "these for several LoRAs."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "h3_bundle": ("MINIMAX_H3_BUNDLE",),
                "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip": "The LoRA file, from models/loras."}),
                "strength": ("FLOAT", {
                    "default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01,
                    "tooltip": "How strongly the LoRA changes the model. 0 passes the bundle through unchanged.",
                }),
            },
        }

    def apply(self, h3_bundle, lora_name, strength):
        if not isinstance(h3_bundle, easy.MiniMaxH3Bundle):
            raise ValueError("Connect a MiniMax H3 bundle (from the Loader or the Model Adapter).")
        strength = float(strength)
        if strength == 0:
            return (h3_bundle,)
        # Checked here so a missing file fails on this node, not on the main node
        # that asks for the model later.
        folder_paths.get_full_path_or_raise("loras", lora_name)
        return (_LoraBundle.over(h3_bundle, lora_name, strength),)


# Where MiniMaxH3EasyVoiceClean looks for its models, in this order. The first
# is the pack's own folder (models/audio_separation); the second is where other
# Mel-Band Roformer nodes keep theirs, and only files named like one are listed
# from it, because that folder is full of video and image models.
VOICE_MODEL_CATEGORY = "audio_separation"
VOICE_MODEL_SHARED_CATEGORY = "diffusion_models"

folder_paths.add_model_folder_path(
    VOICE_MODEL_CATEGORY, os.path.join(folder_paths.models_dir, VOICE_MODEL_CATEGORY),
)


def _voice_model_files(step):
    """The choices for one step: every file that could be its model.

    A known model is left out of the other two steps' lists, whether it is on
    disk or still to be fetched; a file the pack does not know is in all three.
    """
    files = []
    for category in (VOICE_MODEL_CATEGORY, VOICE_MODEL_SHARED_CATEGORY):
        if category not in folder_paths.folder_names_and_paths:
            continue
        for name in folder_paths.get_filename_list(category):
            if not name.lower().endswith(audio_clean.MODEL_EXTENSIONS):
                continue
            if category == VOICE_MODEL_SHARED_CATEGORY and "roformer" not in name.lower():
                continue
            if audio_clean.known_model_step(name) not in (None, step):
                continue
            if name not in files:
                files.append(name)
    # Listed whether or not they are on disk: choosing one that is not fetches it.
    # Not when a copy is already listed from a subfolder, or picking the bare
    # name would fetch a second one.
    on_disk = {os.path.basename(name.replace("\\", "/")) for name in files}
    files.extend(
        name for name in audio_clean.KNOWN_MODELS
        if audio_clean.KNOWN_MODEL_STEPS[name] == step and name not in on_disk
    )
    return files


def _voice_model_path(name, step):
    if not name or name == audio_clean.NO_MODEL:
        return None
    # The lists already keep this from being chosen; this is for a prompt that
    # did not come from them, and says what is wrong instead of running it.
    known_step = audio_clean.known_model_step(name)
    if known_step not in (None, step):
        raise ValueError(f"{name} is a {known_step} model and cannot be used as the {step} model.")
    for category in (VOICE_MODEL_CATEGORY, VOICE_MODEL_SHARED_CATEGORY):
        if category in folder_paths.folder_names_and_paths:
            path = folder_paths.get_full_path(category, name)
            if path:
                return path
    if name in audio_clean.KNOWN_MODELS:
        return audio_clean.fetch_known_model(name, folder_paths.get_folder_paths(VOICE_MODEL_CATEGORY)[0])
    raise ValueError(
        f"Voice clean model not found: {name}. Put it in models/{VOICE_MODEL_CATEGORY}."
    )


class MiniMaxH3EasyVoiceClean:
    CATEGORY = CATEGORY
    FUNCTION = "clean"
    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("audio", "removed")
    DESCRIPTION = (
        "Clean up a voice recording with Mel-Band Roformer models: separate the voice from music "
        "and sound effects, then remove reverb, then remove noise. Each step runs only when a model "
        "is chosen for it. Models go in models/audio_separation; the four listed by default are "
        "fetched there the first time one is used (0.4 to 0.9 GB each). The second output is what "
        "was taken out."
    )

    @classmethod
    def INPUT_TYPES(cls):
        def model(step, tooltip):
            return (
                [audio_clean.NO_MODEL] + _voice_model_files(step),
                {"default": audio_clean.NO_MODEL, "tooltip": tooltip},
            )

        return {
            "required": {
                "audio": ("AUDIO",),
                "separation_model": model(
                    "separation",
                    "Step 1: keeps the voice and removes music and other sounds. "
                    "A vocals Mel-Band Roformer, e.g. MelBandRoformer_fp16.safetensors."
                ),
                "dereverb_model": model(
                    "dereverb",
                    "Step 2: removes room reverb and echo. A dereverb Mel-Band Roformer."
                ),
                "denoise_model": model(
                    "denoise",
                    "Step 3: removes hiss and background noise. A denoise Mel-Band Roformer."
                ),
                "overlap": ("INT", {
                    "default": 4, "min": 2, "max": 8,
                    "tooltip": (
                        "How many eight-second chunks cover each moment of a long recording. "
                        "Higher is smoother across chunk borders and proportionally slower."
                    ),
                }),
            },
        }

    def clean(self, audio, separation_model, dereverb_model, denoise_model, overlap):
        # Resolved before anything is loaded, so a missing file fails at once.
        chosen = zip((separation_model, dereverb_model, denoise_model), audio_clean.STEPS)
        paths = [_voice_model_path(name, step) for name, step in chosen]
        return audio_clean.clean(audio, paths, overlap)


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3EasyMediaSwitch": MiniMaxH3EasyMediaSwitch,
    "MiniMaxH3EasyBundleLora": MiniMaxH3EasyBundleLora,
    "MiniMaxH3EasyVoiceClean": MiniMaxH3EasyVoiceClean,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3EasyMediaSwitch": "MiniMax H3 Easy Media Switch",
    "MiniMaxH3EasyBundleLora": "MiniMax H3 Easy LoRA",
    "MiniMaxH3EasyVoiceClean": "MiniMax H3 Easy Voice Clean",
}
