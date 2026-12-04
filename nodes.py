"""A compact MiniMax H3 entry point for ComfyUI.

The node intentionally keeps the graph contract small: one loader bundle, one
mode-aware conditioning node, and standard ComfyUI outputs for the sampler
chain. The browser extension supplies the ordered virtual media inputs.
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
import threading
import time
import base64
import asyncio
import contextlib
import io
import inspect
import hashlib
import hmac
import ipaddress
import json
import mimetypes
import secrets
import tempfile
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
import torchaudio
import requests

import comfy.model_management
import folder_paths
import node_helpers
import nodes
from comfy_extras import nodes_minimax_h3 as h3


MODE_IMAGE = "image"
MODE_REFERENCE = "reference"
KEYFRAME_FIRST = "first"
KEYFRAME_LAST = "last"
MEDIA_FIT_NONE = "none"
MEDIA_FIT_PAD = "pad"
MEDIA_FIT_PAD_BLUR = "pad_blur"
MEDIA_FITS = (MEDIA_FIT_NONE, MEDIA_FIT_PAD, MEDIA_FIT_PAD_BLUR)
MEDIA_ALIGN_CENTER = "center"
# id -> (horizontal, vertical) share of the free space that goes before the image.
MEDIA_ALIGNS = {
    "top_left": (0.0, 0.0),
    "top": (0.5, 0.0),
    "top_right": (1.0, 0.0),
    "left": (0.0, 0.5),
    MEDIA_ALIGN_CENTER: (0.5, 0.5),
    "right": (1.0, 0.5),
    "bottom_left": (0.0, 1.0),
    "bottom": (0.5, 1.0),
    "bottom_right": (1.0, 1.0),
}
# Blur of the stretched-edge padding, as a share of the widest padded band.
MEDIA_PAD_BLUR_RATIO = 0.25
MEDIA_PAD_BLUR_MIN_SIGMA = 4.0
MEDIA_PAD_BLUR_MAX_SIGMA = 48.0
REF_IMAGE_1K = "1k"
REF_IMAGE_15K = "1.5k"
REF_IMAGE_2K = "2k"
REF_IMAGE_MATCH = "match"
REF_IMAGE_ORIGINAL = "original"
REFERENCE_MENTION_FILENAME = "filename"
REFERENCE_MENTION_INDEX = "index"
NONE_MODEL = "none"
NONE_MODEL_DISPLAY_VALUES = (NONE_MODEL, "None", "无")
NONE_MODEL_ALIASES = {value.lower() for value in NONE_MODEL_DISPLAY_VALUES}
RESOLUTION_360 = "360P"
RESOLUTION_416 = "416P"
RESOLUTION_480 = "480P"
RESOLUTION_540 = "540P"
RESOLUTION_640 = "640P"
RESOLUTION_720 = "720P"
RESOLUTION_768 = "768P"
RESOLUTION_832 = "832P"
RESOLUTION_928 = "928P"
RESOLUTION_1024 = "1024P"
RESOLUTION_1080 = "1080P"
RESOLUTION_CUSTOM = "custom"
ASPECT_SQUARE = "1:1"
ASPECT_PHOTO_PORTRAIT = "2:3"
ASPECT_PHOTO = "3:2"
ASPECT_STANDARD_PORTRAIT = "3:4"
ASPECT_STANDARD = "4:3"
ASPECT_WIDESCREEN_PORTRAIT = "9:16"
ASPECT_WIDESCREEN = "16:9"
ASPECT_ULTRAWIDE = "21:9"
RESOLUTION_MEGAPIXELS = {
    RESOLUTION_360: 0.2,
    RESOLUTION_416: 0.3,
    RESOLUTION_480: 0.4,
    RESOLUTION_540: 0.5,
    RESOLUTION_640: 0.7,
    RESOLUTION_720: 0.9,
    RESOLUTION_768: 1.0,
    RESOLUTION_832: 1.2,
    RESOLUTION_928: 1.5,
    RESOLUTION_1024: 1.8,
    RESOLUTION_1080: 2.0,
}
RESOLUTIONS = (*RESOLUTION_MEGAPIXELS, RESOLUTION_CUSTOM)
REFERENCE_IMAGE_AREAS = {
    REF_IMAGE_1K: 1024 * 1024,
    REF_IMAGE_15K: 1536 * 1536,
    REF_IMAGE_2K: 2048 * 2048,
}
REFERENCE_SIZE_SEARCH_RADIUS = 16
ASPECT_RATIOS = {
    ASPECT_SQUARE: (1, 1),
    ASPECT_PHOTO_PORTRAIT: (2, 3),
    ASPECT_PHOTO: (3, 2),
    ASPECT_STANDARD_PORTRAIT: (3, 4),
    ASPECT_STANDARD: (4, 3),
    ASPECT_WIDESCREEN_PORTRAIT: (9, 16),
    ASPECT_WIDESCREEN: (16, 9),
    ASPECT_ULTRAWIDE: (21, 9),
}
ASPECT_SELECTOR_LABELS = {
    ASPECT_SQUARE: "1:1 (Square)",
    ASPECT_PHOTO_PORTRAIT: "2:3 (Portrait Photo)",
    ASPECT_PHOTO: "3:2 (Photo)",
    ASPECT_STANDARD_PORTRAIT: "3:4 (Portrait Standard)",
    ASPECT_STANDARD: "4:3 (Standard)",
    ASPECT_WIDESCREEN_PORTRAIT: "9:16 (Portrait Widescreen)",
    ASPECT_WIDESCREEN: "16:9 (Widescreen)",
    ASPECT_ULTRAWIDE: "21:9 (Ultrawide)",
}
MAX_MEDIA = 15
MAX_IMAGES = 9
MAX_VIDEOS = 3
MAX_AUDIOS = 3
MEDIA_BUNDLE_TYPE = "MINIMAX_H3_MEDIA_BUNDLE"
MAX_MEDIA_SWITCH_INPUTS = 5
MIN_SECONDS = 0.2
MAX_SECONDS = 30.0
PROMPT_GUIDES_DIR = os.path.join(os.path.dirname(__file__), "prompt_guides")
PROMPT_GUIDE_MANIFEST = os.path.join(PROMPT_GUIDES_DIR, "manifest.json")
# How long one HTTP request to the optimizer may take, as the default of the
# `http_timeout` setting: a reasoning model behind a slow endpoint, or a large
# set of references, can legitimately run past any fixed number, and the user
# is the one who knows how long their server needs. `requests` applies it to the
# connect and to each read separately, so it is "no bytes for this long", not a
# cap on the whole exchange.
PROMPT_OPTIMIZER_TIMEOUT_SECONDS = 600
PROMPT_OPTIMIZER_TIMEOUT_MIN_SECONDS = 10
PROMPT_OPTIMIZER_TIMEOUT_LIMIT_SECONDS = 7200
# Unloading is a management call to a server on the same machine, not a
# generation, so it gets a short timeout of its own.
PROMPT_OPTIMIZER_UNLOAD_TIMEOUT_SECONDS = 60
PROMPT_OPTIMIZER_MAX_OUTPUT_TOKENS = 50000
PROMPT_OPTIMIZER_MARKER_VERSION = 1
PROMPT_OPTIMIZER_CONFIG_VERSION = 3
# Every optimizer route wants this header, and only a page served by this
# ComfyUI can know its value: it is minted per process and handed out by
# GET prompt_optimizer_settings, which a cross-origin page cannot read. A custom
# header also makes the request non-simple, so a browser preflights it instead
# of just sending it. Duplicated in the JS.
OPTIMIZER_TOKEN_HEADER = "X-MiniMax-H3-Easy-Token"
_OPTIMIZER_ROUTE_TOKEN = secrets.token_urlsafe(32)
OPTIMIZER_FORMAT_OPENAI = "openai"
# OpenAI's Responses API. Same servers as `openai` but a different endpoint,
# payload and reply shape, which is why it is a format rather than a URL.
OPTIMIZER_FORMAT_RESPONSES = "responses"
OPTIMIZER_FORMAT_GEMINI = "gemini"
# Local text generation through a ComfyUI text encoder instead of an HTTP API:
# the one wired to the `optimizer_clip` input, or the `clip_model` file this pack
# loads on its own when nothing is wired.
OPTIMIZER_FORMAT_CLIP = "clip"
# Local text generation through a GGUF model loaded by llama-cpp-python.
OPTIMIZER_FORMAT_GGUF = "gguf"
OPTIMIZER_FORMATS = (
    OPTIMIZER_FORMAT_OPENAI,
    OPTIMIZER_FORMAT_RESPONSES,
    OPTIMIZER_FORMAT_GEMINI,
    OPTIMIZER_FORMAT_CLIP,
    OPTIMIZER_FORMAT_GGUF,
)
# The formats `_optimizer_http_json` can serve, i.e. everything that is a remote
# call rather than a model this process has to load.
OPTIMIZER_HTTP_FORMATS = (OPTIMIZER_FORMAT_OPENAI, OPTIMIZER_FORMAT_RESPONSES, OPTIMIZER_FORMAT_GEMINI)
OPTIMIZER_LOCAL_FORMATS = (OPTIMIZER_FORMAT_CLIP, OPTIMIZER_FORMAT_GGUF)
# The formats `_optimizer_remote_unload` has something to free for: the two
# OpenAI-shaped ones, because the servers people run locally behind them (LM
# Studio, Ollama) are the only ones with a management route. `gemini` is a cloud
# endpoint; `gguf` and a `clip_model` encoder free their own cache instead,
# through `gguf_unload_after` / `clip_unload_after`.
OPTIMIZER_REMOTE_UNLOAD_FORMATS = (OPTIMIZER_FORMAT_OPENAI, OPTIMIZER_FORMAT_RESPONSES)
PROMPT_OPTIMIZER_CLIP_MAX_LENGTH = 1024
PROMPT_OPTIMIZER_CLIP_MIN_LENGTH = 16
PROMPT_OPTIMIZER_CLIP_LENGTH_LIMIT = 32768
# Same directories ComfyUI-QwenVL-F scans, so a GGUF installed for one is found
# by the other.
OPTIMIZER_GGUF_DIRS = ("text_encoders", "LLM")
OPTIMIZER_GGUF_MMPROJ_AUTO = "auto"
OPTIMIZER_GGUF_MMPROJ_NONE = "none"
OPTIMIZER_GGUF_CONTEXT = 16384
OPTIMIZER_GGUF_CONTEXT_MIN = 512
OPTIMIZER_GGUF_CONTEXT_LIMIT = 1048576
OPTIMIZER_GGUF_GPU_LAYERS = -1
# Where the `clip_model` setting looks: a text encoder in ComfyUI's own
# safetensors format, loaded through `comfy.sd.load_clip`.
OPTIMIZER_CLIP_DIR = "text_encoders"
OPTIMIZER_CLIP_EXTENSIONS = (".safetensors", ".sft")
# Every reference image an optimizer sees is first shrunk to this area (never
# enlarged), whatever the backend and whichever path it runs from. It is not the
# node's Reference size: that one sizes what H3 conditions on, this one only
# bounds what a vision model has to read - comfy's Qwen preprocessor alone keeps
# up to 12.8 MP, several thousand vision tokens for one photo, and an HTTP
# server is sent the bytes whatever their size.
OPTIMIZER_IMAGE_MAX_PIXELS = 1024 * 1024
# Caps for the media handed to a local text encoder. Every still costs the
# encoder a block of soft tokens, so reference sets are trimmed rather than
# sent whole.
OPTIMIZER_CLIP_MAX_STILLS = 12
OPTIMIZER_CLIP_MAX_VIDEO_FRAMES = 8
OPTIMIZER_CLIP_DESCRIBE_LENGTH = 256
# Gemma has no switch for its reasoning — no `/no_think`, and its chat handler
# rejects `force_reasoning` — so the thought is generated whether it is wanted or
# not, out of the same budget as the description. 256 tokens is enough for one or
# the other, and a run that stops mid-thought yields *nothing*: the block never
# closes, so `_strip_optimizer_output` has no prompt to separate out. The
# headroom is spent on text that is thrown away, which is why only the models
# that cannot be told to skip it get it.
OPTIMIZER_DESCRIBE_THINKING_HEADROOM = 768
# Qwen3.8 turned the on/off switch into a depth: its template reads
# `reasoning_effort` and defaults to `xhigh`, which spends a describe pass'
# whole budget on the thought. `low` is the shallowest value it accepts ("none"
# is not one of them), so it is sent alongside `enable_thinking` rather than
# instead of it — a template that has never heard of the variable ignores it,
# and the same request has to keep working for the models that only read the
# older switch.
OPTIMIZER_REASONING_EFFORT = "low"
# Prepended to a GGUF's own chat template when this pack renders it itself. A
# top-level `set` shadows the render context, so the switches reach the template
# on every llama-cpp-python build - including 0.4.x, whose
# `create_chat_completion` has a fixed signature with no `chat_template_kwargs`
# at all, so the same values passed as an argument never got anywhere.
OPTIMIZER_GGUF_TEMPLATE_PREFIX = (
    "{%- set enable_thinking = false -%}"
    "{%- set reasoning_effort = " + json.dumps(OPTIMIZER_REASONING_EFFORT) + " -%}"
)
OPTIMIZER_CLIP_DESCRIBE_SYSTEM = (
    "You describe one reference asset for a video generation prompt.\n"
    "Report only what is actually present in the attached media: subject, appearance, clothing, pose, "
    "setting, lighting, colour and visual style; for video also motion, action and camera movement; "
    "for audio the sounds, voices, spoken language and music.\n"
    "Never guess, never invent, and never describe media you cannot perceive.\n"
    "Answer with one dense factual paragraph of at most 80 words. No headings, no lists, no commentary."
)
OPTIMIZER_CLIP_DESCRIBE_REQUESTS = {
    "image": "Describe this reference image.",
    "video": "Describe this reference video.",
    "audio": "Describe this reference audio clip.",
}
# A chat API has no video channel, so a reference video is described from
# stills instead.
OPTIMIZER_VIDEO_STILLS = 4
OPTIMIZER_VIDEO_STILL_MAX_SIDE = 768
# How many stills one reference video becomes. Candidates are taken at
# OPTIMIZER_VIDEO_SAMPLE_RATE fps; the first and the last frame are always kept,
# and the rest of the budget goes to the candidates that changed most from the
# one before them, so a held shot is not sent several times over while the cut
# in the middle of the clip goes unseen. Duplicated in the JS as
# OPTIMIZER_VIDEO_SAMPLES.
OPTIMIZER_VIDEO_SAMPLE_MIN = 2
OPTIMIZER_VIDEO_SAMPLE_MAX = 12
OPTIMIZER_VIDEO_SAMPLES: tuple[str, ...] = tuple(
    f"{count}frames" for count in range(OPTIMIZER_VIDEO_SAMPLE_MIN, OPTIMIZER_VIDEO_SAMPLE_MAX + 1)
)
OPTIMIZER_VIDEO_SAMPLE_DEFAULT = "4frames"
OPTIMIZER_VIDEO_SAMPLE_RATE = 1.0
# 1 fps over a long reference is a lot of decoding for frames that mostly get
# discarded, so the candidate set itself is capped and spread evenly beyond it.
OPTIMIZER_VIDEO_SAMPLE_MAX_CANDIDATES = 180
# Change is measured on a small grayscale thumbnail: what matters is that the
# composition moved, not that the encoder's noise did.
OPTIMIZER_VIDEO_SAMPLE_SCORE_SIDE = 48
# What is said about the attached stills when their timestamps are unknown.
OPTIMIZER_VIDEO_SAMPLE_ORDER = "in chronological order"
OPTIMIZER_VIDEO_STILLS_REQUEST = (
    "Describe this reference video. The {count} attached images are frames sampled from it "
    "{detail}. They are not separate references: describe the clip as a whole, including the "
    "action and camera movement the frames show."
)
# Appended to the text encoder's own video request, which sends the frames on a
# tokenizer channel rather than as message parts.
OPTIMIZER_CLIP_VIDEO_FRAMES_NOTE = "The attached frames are sampled {detail}."
OPTIMIZER_MEDIA_MAX_BYTES = 32 * 1024 * 1024
PROMPT_OPTIMIZER_EVENT = "minimax_h3_easy/prompt_optimized"
PROMPT_OPTIMIZER_CANCEL_LIMIT = 64
# Where an HTTP backend may be sent. The settings dialog types the URL, but the
# server only ever contacts an origin (`scheme://host:port`) on this list, and
# the list is hand-edited in prompt_optimizer.json: no route and no workflow can
# grow it. Without that, whoever reaches the settings route chooses where this
# process sends the API key, the prompt and the references, and gets the reply
# back - a server-side request forgery, which is what ComfyUI-LLM-Widget was
# flagged for on the Comfy Registry over the same shape of route. The default
# covers the local servers this is used with, on their default ports, and the
# two vendors the formats name.
OPTIMIZER_ALLOWED_API_URLS_KEY = "allowed_api_urls"
OPTIMIZER_DEFAULT_ALLOWED_API_URLS = (
    "http://localhost:1234",  # LM Studio
    "http://localhost:11434",  # Ollama
    "http://localhost:8080",  # llama.cpp server
    "http://localhost:8000",  # vLLM
    "https://api.openai.com",
    "https://generativelanguage.googleapis.com",
)
PROMPT_OPTIMIZER_CONFIG_DEFAULTS = {
    "version": PROMPT_OPTIMIZER_CONFIG_VERSION,
    "api_format": OPTIMIZER_FORMAT_OPENAI,
    "api_url": "",
    "api_key": "",
    "model": "",
    "read_media": False,
    "optimize_on_run": False,
    "remote_unload_after": False,
    "http_timeout": PROMPT_OPTIMIZER_TIMEOUT_SECONDS,
    "video_sample": OPTIMIZER_VIDEO_SAMPLE_DEFAULT,
    "local_max_length": PROMPT_OPTIMIZER_CLIP_MAX_LENGTH,
    "gguf_model": "",
    "gguf_mmproj": OPTIMIZER_GGUF_MMPROJ_AUTO,
    "gguf_context": OPTIMIZER_GGUF_CONTEXT,
    "gguf_gpu_layers": OPTIMIZER_GGUF_GPU_LAYERS,
    "gguf_unload_after": False,
    "gguf_describe_media": False,
    "clip_model": "",
    "clip_unload_after": False,
    # Extra Host names the routes answer to, for a reverse proxy on this machine.
    # Hand-edited only: the settings route never writes it.
    "allowed_hosts": [],
    # The origins an HTTP backend may be sent to. Hand-edited only, same reason.
    OPTIMIZER_ALLOWED_API_URLS_KEY: list(OPTIMIZER_DEFAULT_ALLOWED_API_URLS),
}


def _reference_aligned_size(image_w: int, image_h: int, scale: float) -> tuple[int, int]:
    """Choose H3-aligned dimensions near the scaled area without stretching refs."""
    multiple = h3.CANVAS_MULTIPLE
    scaled_w = max(float(multiple), image_w * scale)
    scaled_h = max(float(multiple), image_h * scale)
    target_area = scaled_w * scaled_h
    aspect = image_w / max(1, image_h)
    center_h_units = max(1, round(scaled_h / multiple))
    best = None

    for h_units in range(
        max(1, center_h_units - REFERENCE_SIZE_SEARCH_RADIUS),
        center_h_units + REFERENCE_SIZE_SEARCH_RADIUS + 1,
    ):
        ideal_w_units = h_units * aspect
        min_w_units = max(1, math.floor(ideal_w_units) - 2)
        max_w_units = max(min_w_units, math.ceil(ideal_w_units) + 2)
        for w_units in range(min_w_units, max_w_units + 1):
            target_w = w_units * multiple
            target_h = h_units * multiple
            ratio_error = abs((target_w / target_h) / aspect - 1.0)
            area_error = abs((target_w * target_h) / target_area - 1.0)
            score = ratio_error * 20.0 + area_error
            candidate = (score, ratio_error, area_error, target_w, target_h)
            if best is None or candidate < best:
                best = candidate

    return best[3], best[4]


def _original_reference_size(image_w: int, image_h: int) -> tuple[int, int]:
    """Keep original references unscaled, except for H3's required grid alignment."""
    multiple = h3.CANVAS_MULTIPLE
    target_w = (image_w // multiple) * multiple
    target_h = (image_h // multiple) * multiple
    if target_w >= multiple and target_h >= multiple:
        return target_w, target_h

    # A smaller-than-grid source cannot be crop-aligned. Scale it uniformly to
    # the smallest usable H3 size rather than rejecting an otherwise valid input.
    scale = max(multiple / max(1, image_w), multiple / max(1, image_h))
    return _reference_aligned_size(image_w, image_h, scale)


_PROMPT_OPTIMIZER_CONFIG_LOCK = threading.RLock()
REFERENCE_PLACEHOLDER_RE = re.compile(r"__MINIMAX_H3_REF_(\d+)__")
UNRESOLVED_REFERENCE_RE = re.compile(r"__MINIMAX_H3_UNRESOLVED_REF_[^_]+__")
MODEL_FILE_EXTENSIONS = {".safetensors", ".gguf"}


def _normalise_model_name(name: str) -> str:
    """Turn community naming variants into comparable tokens.

    MiniMax H3 files appear with underscores, dashes, camel case and sometimes
    only a role folder (for example ``FL2VA/model.safetensors``). Matching the
    normalised path rather than one exact filename keeps the loader useful for
    community quantisations without admitting every unrelated model.
    """
    value = str(name or "").replace("\\", "/").lower()
    value = re.sub(r"([a-z])([0-9])", r"\1 \2", value)
    value = re.sub(r"([0-9])([a-z])", r"\1 \2", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _model_tokens(name: str) -> set[str]:
    return set(_normalise_model_name(name).split())


def _is_minimax_h3_name(normalised: str, compact: str, tokens: set[str]) -> bool:
    """Require an explicit MiniMax H3 identity before matching shared roles."""
    return "minimaxh3" in compact or ("minimax" in tokens and "h3" in compact)


def _is_weight_file(name: str) -> bool:
    return os.path.splitext(str(name or ""))[1].lower() in MODEL_FILE_EXTENSIONS


def _is_gguf_file(name: str) -> bool:
    return str(name or "").lower().endswith(".gguf")


def _category_names(category: str) -> list[str]:
    """Read a ComfyUI filename category without assuming it exists."""
    try:
        return [str(name) for name in folder_paths.get_filename_list(category)]
    except Exception:
        return []


def _category_paths(category: str) -> list[str]:
    try:
        entry = folder_paths.folder_names_and_paths.get(category)
        if not entry:
            return []
        paths = entry[0]
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        return [os.fspath(path) for path in paths]
    except Exception:
        return []


def _filesystem_weight_names(categories: tuple[str, ...]) -> list[str]:
    """Find GGUF files even when ComfyUI has no GGUF extension category yet."""
    names: list[str] = []
    for category in categories:
        for base in _category_paths(category):
            if not os.path.isdir(base):
                continue
            try:
                for root, _dirs, files in os.walk(base):
                    for filename in files:
                        if os.path.splitext(filename)[1].lower() not in MODEL_FILE_EXTENSIONS:
                            continue
                        full_path = os.path.join(root, filename)
                        relative = os.path.relpath(full_path, base).replace(os.sep, "/")
                        names.append(relative)
            except OSError:
                continue
    return names


def _collect_weight_names(categories: tuple[str, ...]) -> list[str]:
    """Collect the current model filenames advertised by ComfyUI.

    Model folders can be refreshed while ComfyUI is running. Keeping this
    result cached made the Easy Loader retain the first snapshot for the
    lifetime of the process, so newly downloaded models did not appear even
    after ComfyUI refreshed its own filename lists.
    """
    names: list[str] = []
    seen: set[str] = set()
    for category in categories:
        for name in _category_names(category):
            if not _is_weight_file(name):
                continue
            key = name.replace("\\", "/")
            if key not in seen:
                seen.add(key)
                names.append(key)
    # The normal ComfyUI categories may not advertise .gguf until the optional
    # GGUF node is loaded, so supplement them from the actual model folders.
    for name in _filesystem_weight_names(categories):
        key = name.replace("\\", "/")
        if key not in seen:
            seen.add(key)
            names.append(key)
    return names


def _has_role(name: str, role: str) -> bool:
    normalised = _normalise_model_name(name)
    compact = normalised.replace(" ", "")
    tokens = set(normalised.split())
    if role == "fl2va":
        if "minimax" not in tokens and "h3" not in compact:
            return False
        if "ref2va" in compact or "ref2v" in compact:
            return False
        return "fl2va" in compact or "fl2v" in compact
    if role == "ref2va":
        if "minimax" not in tokens and "h3" not in compact:
            return False
        return "ref2va" in compact or "ref2v" in compact
    if role == "text_encoder":
        if ("qwen3vl" in compact or ("qwen3" in tokens and "vl" in tokens)) and (
            "32b" in tokens or "32" in tokens
        ):
            return True
        # Some community H3 exports omit "minimax_h3" from the encoder
        # filename but retain the characteristic INT8/ConvRot or NVFP4/AWQ
        # variant naming.
        if (
            "qwen3" in tokens
            and "vl" in tokens
            and ("32b" in tokens or "32" in tokens)
            and (("int8" in tokens and "convrot" in tokens) or ("nvfp4" in tokens and "awq" in tokens))
        ):
            return True
        # A few community exports use only text_encoder.safetensors, but keep
        # the match scoped to an H3-named path to avoid generic CLIP files.
        return "text encoder" in normalised and ("minimax" in tokens or "h3" in compact)
    if role == "video_vae":
        is_minimax_h3 = _is_minimax_h3_name(normalised, compact, tokens)
        is_video_vae = (
            ("video" in tokens and "vae" in tokens)
            or "videovae" in compact
            # Diffusers-style exports may use MiniMax-H3/vae/... without the
            # word "video". In H3, an unqualified VAE is the visual VAE.
            or ("vae" in tokens and "audio" not in tokens and "audiovae" not in compact)
        )
        return is_minimax_h3 and is_video_vae and "tae" not in tokens and "approx" not in tokens
    if role == "audio_vae":
        is_minimax_h3 = _is_minimax_h3_name(normalised, compact, tokens)
        is_audio_vae = (
            ("audio" in tokens and "vae" in tokens)
            or "audiovae" in compact
        )
        return is_minimax_h3 and is_audio_vae and "tae" not in tokens and "approx" not in tokens
    return False


def _sort_model_names(names: list[str]) -> list[str]:
    def sort_key(name: str) -> tuple[int, int, str]:
        normalised = _normalise_model_name(name)
        # Keep safetensors first for the native path, followed by GGUF. Within
        # each group use a deterministic name order for stable workflows.
        extension_rank = 1 if _is_gguf_file(name) else 0
        official_rank = 0 if "minimax" in normalised and "h3" in normalised else 1
        return extension_rank, official_rank, normalised

    return sorted(names, key=sort_key)


def _is_none_model(value: Any) -> bool:
    return str(value or "").strip().lower() in NONE_MODEL_ALIASES


def _read_prompt_guide_text(relative_path: str) -> str:
    path = os.path.realpath(os.path.join(PROMPT_GUIDES_DIR, str(relative_path or "")))
    root = os.path.realpath(PROMPT_GUIDES_DIR)
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        raise ValueError(f"Prompt guide file not found: {relative_path}")
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


@lru_cache(maxsize=1)
def _prompt_guide_manifest() -> dict[str, Any]:
    try:
        with open(PROMPT_GUIDE_MANIFEST, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _prompt_guide_bundle(scene_guide: str, mode: str, seconds: float, media_counts: Mapping[str, int]) -> str:
    manifest = _prompt_guide_manifest()
    general = manifest.get("general") if isinstance(manifest.get("general"), dict) else {}
    blocks = [
        "You are the MiniMax H3 Prompt Optimizer inside a ComfyUI node.",
        "Return only the final prompt text. Do not add explanations, markdown fences, titles, or commentary.",
        "Use the complete prompt guide text below. Preserve all official field names, section order, labels, timing notation, dialogue language, and reference tags.",
        f"Node context: mode={mode}; duration_seconds={float(seconds):.2f}; media_counts={dict(media_counts)}.",
    ]
    if general.get("path"):
        blocks.append("=== H3 GENERAL PROMPT GUIDE ===\n" + _read_prompt_guide_text(str(general["path"])))
    if general.get("base_reference") and mode != MODE_REFERENCE:
        blocks.append("=== H3 BASE REFERENCE GUIDE ===\n" + _read_prompt_guide_text(str(general["base_reference"])))
    if general.get("ref_reference") and mode == MODE_REFERENCE:
        blocks.append("=== H3 FULL-REFERENCE GUIDE ===\n" + _read_prompt_guide_text(str(general["ref_reference"])))
    if scene_guide and scene_guide != "none":
        for item in manifest.get("scene_guides") or []:
            if isinstance(item, dict) and str(item.get("id")) == scene_guide and item.get("path"):
                scene_path = str(item["path"])
                blocks.append("=== SELECTED SCENE PROMPT GUIDE ===\n" + _read_prompt_guide_text(scene_path))
                reference_dir = os.path.join(PROMPT_GUIDES_DIR, os.path.dirname(scene_path), "references")
                if os.path.isdir(reference_dir):
                    for root, _dirs, filenames in os.walk(reference_dir):
                        for filename in sorted(filenames):
                            if os.path.splitext(filename)[1].lower() not in {".md", ".txt"}:
                                continue
                            relative = os.path.relpath(os.path.join(root, filename), PROMPT_GUIDES_DIR).replace(os.sep, "/")
                            blocks.append(f"=== SELECTED SCENE REFERENCE: {relative} ===\n" + _read_prompt_guide_text(relative))
                break
    return "\n\n".join(blocks)


def _prompt_optimizer_config_path() -> str:
    return os.path.join(os.path.dirname(os.path.realpath(__file__)), "prompt_optimizer.json")


def _normalize_prompt_optimizer_config(value: Mapping[str, Any] | None) -> dict[str, Any]:
    source = value if isinstance(value, Mapping) else {}
    api_format = str(source.get("api_format") or OPTIMIZER_FORMAT_OPENAI).strip().lower()
    if api_format not in OPTIMIZER_FORMATS:
        api_format = OPTIMIZER_FORMAT_OPENAI
    read_media = source.get("read_media", False)
    if isinstance(read_media, str):
        read_media = read_media.strip().lower() in {"1", "true", "yes", "on"}
    optimize_on_run = source.get("optimize_on_run", False)
    if isinstance(optimize_on_run, str):
        optimize_on_run = optimize_on_run.strip().lower() in {"1", "true", "yes", "on"}
    video_sample = str(source.get("video_sample") or "").strip().lower()
    if video_sample not in OPTIMIZER_VIDEO_SAMPLES:
        video_sample = OPTIMIZER_VIDEO_SAMPLE_DEFAULT

    def integer(key: str, fallback: int, low: int, high: int, *legacy: str) -> int:
        raw = source.get(key)
        for name in legacy:
            if raw is None:
                raw = source.get(name)
        try:
            value = int(float(fallback if raw is None else raw))
        except (TypeError, ValueError):
            value = fallback
        return min(high, max(low, value))

    # "clip_max_length" is the name this setting shipped under before the GGUF
    # format shared it.
    local_max_length = integer(
        "local_max_length", PROMPT_OPTIMIZER_CLIP_MAX_LENGTH,
        PROMPT_OPTIMIZER_CLIP_MIN_LENGTH, PROMPT_OPTIMIZER_CLIP_LENGTH_LIMIT, "clip_max_length",
    )
    http_timeout = integer(
        "http_timeout", PROMPT_OPTIMIZER_TIMEOUT_SECONDS,
        PROMPT_OPTIMIZER_TIMEOUT_MIN_SECONDS, PROMPT_OPTIMIZER_TIMEOUT_LIMIT_SECONDS,
    )
    mmproj = str(source.get("gguf_mmproj") or OPTIMIZER_GGUF_MMPROJ_AUTO).strip() or OPTIMIZER_GGUF_MMPROJ_AUTO
    unload = source.get("gguf_unload_after", False)
    if isinstance(unload, str):
        unload = unload.strip().lower() in {"1", "true", "yes", "on"}
    describe = source.get("gguf_describe_media", False)
    if isinstance(describe, str):
        describe = describe.strip().lower() in {"1", "true", "yes", "on"}
    remote_unload = source.get("remote_unload_after", False)
    if isinstance(remote_unload, str):
        remote_unload = remote_unload.strip().lower() in {"1", "true", "yes", "on"}
    clip_unload = source.get("clip_unload_after", False)
    if isinstance(clip_unload, str):
        clip_unload = clip_unload.strip().lower() in {"1", "true", "yes", "on"}
    hosts = source.get("allowed_hosts")
    destinations = source.get(OPTIMIZER_ALLOWED_API_URLS_KEY)
    if not isinstance(destinations, (list, tuple)):
        # The key is missing from a file written before it existed: the default
        # list. An empty list, on the other hand, is the owner saying "nothing".
        destinations = OPTIMIZER_DEFAULT_ALLOWED_API_URLS
    return {
        "version": PROMPT_OPTIMIZER_CONFIG_VERSION,
        "api_format": api_format,
        "api_url": str(source.get("api_url") or "").strip(),
        "api_key": str(source.get("api_key") or ""),
        "model": str(source.get("model") or "").strip(),
        "read_media": bool(read_media),
        "optimize_on_run": bool(optimize_on_run),
        "remote_unload_after": bool(remote_unload),
        "http_timeout": http_timeout,
        "video_sample": video_sample,
        "local_max_length": local_max_length,
        "gguf_model": str(source.get("gguf_model") or "").strip(),
        "gguf_mmproj": mmproj,
        "gguf_context": integer("gguf_context", OPTIMIZER_GGUF_CONTEXT, OPTIMIZER_GGUF_CONTEXT_MIN, OPTIMIZER_GGUF_CONTEXT_LIMIT),
        "gguf_gpu_layers": integer("gguf_gpu_layers", OPTIMIZER_GGUF_GPU_LAYERS, -1, 1024),
        "gguf_unload_after": bool(unload),
        "gguf_describe_media": bool(describe),
        "clip_model": str(source.get("clip_model") or "").strip(),
        "clip_unload_after": bool(clip_unload),
        "allowed_hosts": [
            str(host).strip().lower() for host in (hosts if isinstance(hosts, (list, tuple)) else [])
            if str(host).strip()
        ],
        OPTIMIZER_ALLOWED_API_URLS_KEY: _optimizer_allowed_origins(destinations),
    }


def _prompt_optimizer_api_key_required(api_format: str) -> bool:
    return str(api_format or "openai").strip().lower() == "gemini"


def _prompt_optimizer_settings_complete(api_url: str, api_key: str, model: str, api_format: str) -> bool:
    return bool(
        str(api_url or "").strip()
        and str(model or "").strip()
        and (str(api_key or "").strip() or not _prompt_optimizer_api_key_required(api_format))
    )


def _read_prompt_optimizer_config() -> dict[str, Any]:
    path = _prompt_optimizer_config_path()
    with _PROMPT_OPTIMIZER_CONFIG_LOCK:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError):
            payload = PROMPT_OPTIMIZER_CONFIG_DEFAULTS
    return _normalize_prompt_optimizer_config(payload)


def _write_prompt_optimizer_config(value: Mapping[str, Any] | None) -> dict[str, Any]:
    normalized = _normalize_prompt_optimizer_config(value)
    path = _prompt_optimizer_config_path()
    directory = os.path.dirname(path)
    temporary_path = ""
    with _PROMPT_OPTIMIZER_CONFIG_LOCK:
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=directory,
                prefix=".prompt_optimizer.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = handle.name
                json.dump(normalized, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temporary_path, path)
        finally:
            if temporary_path and os.path.exists(temporary_path):
                try:
                    os.remove(temporary_path)
                except OSError:
                    pass
    return normalized


def _public_prompt_optimizer_config(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The settings as the editor may see them.

    The API key goes in and never comes back out: the dialog only needs to know
    that one is stored. `allowed_hosts` is not the editor's business at all.
    `allowed_api_urls` is not secret and goes through, so the dialog can show
    under the URL field where a request may be sent - but it is display only;
    `_update_prompt_optimizer_config` never takes it from a request.
    """
    public = {key: value for key, value in settings.items() if key != "allowed_hosts"}
    public["api_key_set"] = bool(str(public.get("api_key") or "").strip())
    public["api_key"] = ""
    return public


def _update_prompt_optimizer_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Apply what the settings dialog sent, which is less than the whole file."""
    with _PROMPT_OPTIMIZER_CONFIG_LOCK:
        stored = _read_prompt_optimizer_config()
        merged = dict(payload)
        # What decides who may call the routes, and where they may send this
        # process, cannot be settable through one.
        merged["allowed_hosts"] = stored["allowed_hosts"]
        merged[OPTIMIZER_ALLOWED_API_URLS_KEY] = stored[OPTIMIZER_ALLOWED_API_URLS_KEY]
        # The dialog never had the key, so an untouched field means "as it was".
        keep = payload.get("api_key_keep", False)
        if isinstance(keep, str):
            keep = keep.strip().lower() in {"1", "true", "yes", "on"}
        if bool(keep):
            merged["api_key"] = stored["api_key"]
        normalized = _normalize_prompt_optimizer_config(merged)
        # Refuse the URL at save time so the dialog says why, not the next ✦.
        # Only for the formats that use it: a stale URL under gguf or clip is
        # nobody's problem and must not block saving the rest.
        if normalized["api_format"] in OPTIMIZER_HTTP_FORMATS and normalized["api_url"]:
            problem = _optimizer_destination_problem(_normalize_optimizer_base_url(normalized["api_url"]), normalized)
            if problem:
                raise ValueError(problem)
        return _write_prompt_optimizer_config(normalized)


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _optimizer_request_problem(request, token: bool = True) -> str:
    """Why this request may not use the optimizer routes, or "" when it may.

    These routes write the settings file, spend the API key and read media off
    the disk, and ComfyUI has no login, so "the editor page sent this" is the
    only authority there is. Three things establish it:

    - the page is same-origin: no cross-site fetch metadata, and an `Origin`
      that names the host it was sent to. ComfyUI has a middleware for this,
      but only for loopback, and not at all under `--enable-cors-header`;
    - the `Host` of a connection from this machine is an address or
      `localhost`. A DNS name there is what a rebinding page looks like: it is
      same-origin with itself, so the first check and the token both pass it;
    - the request carries the per-process token (every route but the one that
      hands it out).
    """
    headers = request.headers
    if str(headers.get("Sec-Fetch-Site") or "").lower() == "cross-site":
        return "Cross-site requests are not accepted"
    host = urllib.parse.urlsplit("//" + str(headers.get("Host") or "").strip().lower())
    origin_header = str(headers.get("Origin") or "").strip().lower()
    if origin_header:
        origin = urllib.parse.urlsplit(origin_header)
        same = bool(origin.hostname) and origin.hostname == host.hostname
        try:
            # A proxy may drop the port on one side, so it only counts when both have one.
            if same and origin.port is not None and host.port is not None:
                same = origin.port == host.port
        except ValueError:
            same = False
        if not same:
            return "The request's Origin does not match its Host"
    hostname = host.hostname or ""
    remote = str(getattr(request, "remote", "") or "")
    local_peer = _is_ip_literal(remote) and ipaddress.ip_address(remote).is_loopback
    if local_peer and hostname != "localhost" and not _is_ip_literal(hostname):
        if hostname not in _read_prompt_optimizer_config()["allowed_hosts"]:
            return (
                f"Host '{hostname}' is not accepted from this machine. If ComfyUI is behind a local "
                'reverse proxy, add it to "allowed_hosts" in prompt_optimizer.json.'
            )
    sent = str(headers.get(OPTIMIZER_TOKEN_HEADER) or "").encode("utf-8", errors="replace")
    if token and not hmac.compare_digest(sent, _OPTIMIZER_ROUTE_TOKEN.encode("utf-8")):
        return "Missing or stale token. Reload the page."
    return ""


# --------------------------------------------------------------------------- #
# Outbound destinations
# --------------------------------------------------------------------------- #


# DNS labels, with the underscore some internal names carry; an IDN arrives punycoded.
_OPTIMIZER_HOSTNAME_RE = re.compile(
    r"[a-z0-9_](?:[a-z0-9_-]*[a-z0-9_])?(?:\.[a-z0-9_](?:[a-z0-9_-]*[a-z0-9_])?)*\.?"
)


def _optimizer_url_origin(url: str) -> str:
    """`scheme://host:port` of a URL, in the one spelling the allowlist compares.

    Lowercased, the default port written out, an IPv6 literal bracketed, and
    every loopback address - `127.0.0.1`, `::1`, `localhost` - spelled
    `localhost`, so the list does not need three entries per local server.
    """
    parts = urllib.parse.urlsplit(str(url or "").strip())
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Only http and https URLs are accepted, not '{scheme or url}'")
    host = (parts.hostname or "").lower()
    if not host:
        raise ValueError(f"The URL '{url}' has no host")
    if not _is_ip_literal(host) and not _OPTIMIZER_HOSTNAME_RE.fullmatch(host):
        raise ValueError(f"The URL '{url}' has an invalid host")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"The URL '{url}' has an invalid port") from exc
    port = port or (443 if scheme == "https" else 80)
    if _is_ip_literal(host):
        address = ipaddress.ip_address(host)
        if address.is_loopback:
            host = "localhost"
        elif address.is_link_local or address.is_unspecified or address.is_multicast:
            # Cloud metadata services live on link-local addresses, and nothing
            # that answers a chat request does. Not even the allowlist can
            # name these.
            raise ValueError(f"'{host}' is not an address an API server can have")
        elif address.version == 6:
            host = f"[{host}]"
    return f"{scheme}://{host}:{port}"


def _optimizer_allowed_origins(entries: Sequence[Any]) -> list[str]:
    """The allowlist as origins, keeping the order and dropping what is not a URL.

    An entry may be a bare `host:port` or carry a path (`.../v1`): only its
    origin matters, and it is completed the same way the API URL is.
    """
    origins: list[str] = []
    for entry in entries:
        text = str(entry or "").strip()
        if not text:
            continue
        try:
            origin = _optimizer_url_origin(_normalize_optimizer_base_url(text))
        except ValueError as exc:
            logging.warning("MiniMax H3 Easy: ignoring '%s' in %s: %s", text, OPTIMIZER_ALLOWED_API_URLS_KEY, exc)
            continue
        if origin not in origins:
            origins.append(origin)
    return origins


def _optimizer_destination_problem(url: str, settings: Mapping[str, Any] | None = None) -> str:
    """Why this process may not send a request to `url`, or "" when it may."""
    try:
        origin = _optimizer_url_origin(url)
    except ValueError as exc:
        return str(exc)
    if settings is not None and isinstance(settings.get(OPTIMIZER_ALLOWED_API_URLS_KEY), list):
        allowed = settings[OPTIMIZER_ALLOWED_API_URLS_KEY]
    else:
        # A partial settings dict (`_optimizer_auto_remote_unload` builds one
        # from the request's arguments) means "whatever the file says".
        allowed = _read_prompt_optimizer_config()[OPTIMIZER_ALLOWED_API_URLS_KEY]
    if origin in allowed:
        return ""
    listed = ", ".join(allowed) if allowed else "none"
    return (
        f"{origin} is not an allowed API destination. Add it to \"{OPTIMIZER_ALLOWED_API_URLS_KEY}\" in "
        f"prompt_optimizer.json (next to nodes.py; only that file can change the list). Allowed now: {listed}"
    )


def _optimizer_http_request(method: str, url: str, timeout_seconds: float, **kwargs: Any) -> requests.Response:
    """The one way out. Every outbound request is checked here, whatever built it.

    The destination is checked against the URL asked for, so a 3xx is an error
    rather than a hop: following it would send the same headers - the API key
    among them - wherever the server pointed. `requests` follows redirects by
    default, hence `allow_redirects=False` and the explicit status check.
    """
    problem = _optimizer_destination_problem(url)
    if problem:
        raise ValueError(problem)
    response = requests.request(
        method, url, timeout=max(1.0, float(timeout_seconds)), allow_redirects=False, **kwargs,
    )
    if 300 <= response.status_code < 400:
        target = response.headers.get("Location") or "?"
        response.close()
        raise RuntimeError(
            f"The server redirected to {target}, and redirects are not followed: a request is only sent to "
            "the destination that was checked against the allowlist"
        )
    return response


_OPTIMIZER_KNOWN_ENDPOINT_SUFFIXES = (
    "/v1/chat/completions",
    "/chat/completions",
    "/v1/responses",
    "/responses",
)
_OPTIMIZER_GEMINI_ENDPOINT_RE = re.compile(
    r"/(v1beta|v1)/models/[^/?:#]+?:(generateContent|streamGenerateContent)$",
    flags=re.I,
)


def _normalize_optimizer_base_url(api_url: str) -> str:
    base = str(api_url or "").strip()
    if not base:
        raise ValueError("Prompt optimization API URL is required")
    if not re.match(r"^[a-z][a-z0-9+.-]*://", base, flags=re.I):
        # A bare `host:port` gets the scheme its host implies: a local server
        # speaks plain HTTP, anything out on the internet is HTTPS. Any other
        # scheme is kept as written and refused by `_optimizer_url_origin`.
        host = (urllib.parse.urlsplit("//" + base).hostname or "").lower()
        local = host == "localhost" or (
            _is_ip_literal(host) and (ipaddress.ip_address(host).is_loopback or ipaddress.ip_address(host).is_private)
        )
        base = ("http://" if local else "https://") + base
    parsed = urllib.parse.urlsplit(base)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), parsed.query, ""))


def _optimizer_endpoint_kind(value: str) -> str:
    lower = urllib.parse.urlsplit(str(value or "")).path.rstrip("/").lower()
    if lower.endswith("/chat/completions"):
        return "chat"
    if lower.endswith("/responses"):
        return "responses"
    if _OPTIMIZER_GEMINI_ENDPOINT_RE.search(lower):
        return "gemini"
    return ""


def _normalize_gemini_model_id(model: str) -> str:
    """Accept a bare model ID, ``models/<id>``, or a full Gemini model URL."""
    raw = urllib.parse.unquote(str(model or "").strip())
    if not raw:
        raise ValueError("Prompt optimization model is required")
    if "://" in raw:
        raw = urllib.parse.urlsplit(raw).path
    raw = raw.split("?", 1)[0].split("#", 1)[0].strip().strip("/")
    match = re.search(r"(?:^|/)models/([^/:]+)(?::[A-Za-z]+)?$", raw, flags=re.I)
    if match:
        raw = match.group(1)
    else:
        if raw.lower().startswith("models/"):
            raw = raw[7:]
        raw = raw.rsplit("/", 1)[-1]
        raw = re.sub(r":(?:generateContent|streamGenerateContent)$", "", raw, flags=re.I)
    raw = raw.strip()
    if not raw:
        raise ValueError("Prompt optimization model is required")
    return raw


def _gemini_url_with_query(url: str, query: str) -> str:
    # ``alt=sse`` belongs to streamGenerateContent and would corrupt the JSON
    # response expected from generateContent. Preserve other proxy parameters.
    pairs = [(key, value) for key, value in urllib.parse.parse_qsl(query, keep_blank_values=True) if key.lower() != "alt"]
    encoded = urllib.parse.urlencode(pairs)
    return url + (f"?{encoded}" if encoded else "")


def _normalize_gemini_optimizer_url(api_url: str, model: str) -> str:
    base = _normalize_optimizer_base_url(api_url)
    parsed = urllib.parse.urlsplit(base)
    clean = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))
    lower = clean.lower()
    model_id = urllib.parse.quote(_normalize_gemini_model_id(model), safe=".-_")

    endpoint_match = _OPTIMIZER_GEMINI_ENDPOINT_RE.search(lower)
    if endpoint_match and lower.endswith(endpoint_match.group(0)):
        version = endpoint_match.group(1)
        clean = clean[: endpoint_match.start()].rstrip("/")
        url = f"{clean}/{version}/models/{model_id}:generateContent"
        return _gemini_url_with_query(url, parsed.query)

    if lower.endswith("/v1beta/models") or lower.endswith("/v1/models"):
        url = f"{clean}/{model_id}:generateContent"
    elif lower.endswith("/v1beta") or lower.endswith("/v1"):
        url = f"{clean}/models/{model_id}:generateContent"
    elif lower.endswith("/models"):
        url = f"{clean}/{model_id}:generateContent"
    else:
        url = f"{clean}/v1beta/models/{model_id}:generateContent"
    return _gemini_url_with_query(url, parsed.query)


def _strip_optimizer_endpoint(base: str) -> str:
    lower = base.lower()
    for suffix in _OPTIMIZER_KNOWN_ENDPOINT_SUFFIXES:
        if lower.endswith(suffix):
            return base[: len(base) - len(suffix)].rstrip("/")
    match = _OPTIMIZER_GEMINI_ENDPOINT_RE.search(lower)
    if match and lower.endswith(match.group(0)):
        return base[: match.start()].rstrip("/")
    return base


def _optimizer_url_with_query(url: str, query: str) -> str:
    return url + (f"?{query}" if query else "")


def _optimizer_server_root(api_url: str) -> str:
    """The server's own root, below the OpenAI-compatible path.

    LM Studio's and Ollama's management routes sit *next to* `/v1`, not under
    it, so the configured chat URL has to be walked back to the host. A path
    prefix in front of it — a reverse proxy — is kept, because the management
    routes live behind that prefix too.
    """
    parsed = urllib.parse.urlsplit(_strip_optimizer_endpoint(_normalize_optimizer_base_url(api_url)))
    base = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))
    lower = base.lower()
    for suffix in ("/api/v1", "/api/v0", "/v1beta", "/v1"):
        if lower.endswith(suffix):
            return base[: len(base) - len(suffix)].rstrip("/")
    return base


def _normalize_optimizer_url(api_url: str, api_format: str, model: str) -> str:
    if api_format == "gemini":
        return _normalize_gemini_optimizer_url(api_url, model)
    base = _normalize_optimizer_base_url(api_url)
    parsed = urllib.parse.urlsplit(base)
    clean = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))
    endpoint = "/v1/responses" if api_format == "responses" else "/v1/chat/completions"
    base_kind = _optimizer_endpoint_kind(clean)
    endpoint_kind = _optimizer_endpoint_kind(endpoint)
    if base_kind == endpoint_kind == "chat":
        return _optimizer_url_with_query(clean, parsed.query)
    if base_kind == endpoint_kind == "responses":
        return _optimizer_url_with_query(clean, parsed.query)
    base = _strip_optimizer_endpoint(clean)
    if base.lower().endswith("/v1") and endpoint.lower().startswith("/v1/"):
        endpoint = endpoint[3:]
    return _optimizer_url_with_query(base + endpoint, parsed.query)


_OPTIMIZER_RESPONSES_REASONING_ITEM_TYPES = frozenset({"reasoning"})
_OPTIMIZER_RESPONSES_REASONING_PART_TYPES = frozenset({"reasoning_text", "reasoning", "summary_text"})


def _optimizer_responses_text(data: Any) -> str:
    """The answer text of a Responses API reply, without the model's reasoning.

    A reasoning model answers with a ``reasoning`` output item ahead of the
    ``message`` item, and some servers (vLLM, llama.cpp, LM Studio) also render
    the thought as a ``reasoning_text`` part *inside* the message's ``content``
    next to the ``output_text`` part. Both are the thought, not the prompt, so
    only ``output_text`` parts (and untyped ``text`` parts, for servers that
    omit the type) are read; a ``reasoning_text`` part is skipped by its type,
    not by its content, because nothing in the text itself marks where the
    thought ends.
    """
    if not isinstance(data, Mapping):
        return ""
    direct = data.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct
    output = data.get("output")
    chunks: list[str] = []
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, Mapping):
                continue
            if item.get("type") in _OPTIMIZER_RESPONSES_REASONING_ITEM_TYPES:
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                part_type = part.get("type")
                if part_type in _OPTIMIZER_RESPONSES_REASONING_PART_TYPES:
                    continue
                if part_type is not None and part_type != "output_text":
                    continue
                value = part.get("text")
                if isinstance(value, str):
                    chunks.append(value)
                elif isinstance(value, Mapping) and isinstance(value.get("value"), str):
                    chunks.append(value["value"])
    if chunks:
        return "".join(chunks)
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], Mapping) else {}
        content = message.get("content", "") if isinstance(message, Mapping) else ""
        if isinstance(content, str):
            return content
    return ""


def _optimizer_log(message: str, *args: Any) -> None:
    """Progress lines for a step that can take minutes and shows no UI."""
    logging.info("MiniMax H3 Easy: " + message, *args)


class _OptimizerCancelled(Exception):
    """The editor asked for this optimization to stop."""


class _OptimizerThinkingOverflow(RuntimeError):
    """The whole token budget went into a thought that never closed.

    Separate from a plain failure because it is the one error a bigger budget
    fixes: the describe pass retries the asset with the thinking headroom
    instead of dropping its description.
    """


_OPTIMIZER_CANCEL_LOCK = threading.RLock()
_OPTIMIZER_CANCELLED: list[str] = []


def _optimizer_cancel(request_id: str) -> bool:
    """Mark an in-flight optimization as cancelled.

    The id list is capped because a cancel that arrives after its request has
    already finished has nothing left to clear it.
    """
    request_id = str(request_id or "").strip()
    if not request_id:
        return False
    with _OPTIMIZER_CANCEL_LOCK:
        if request_id not in _OPTIMIZER_CANCELLED:
            _OPTIMIZER_CANCELLED.append(request_id)
        del _OPTIMIZER_CANCELLED[:-PROMPT_OPTIMIZER_CANCEL_LIMIT]
    return True


def _optimizer_is_cancelled(request_id: str) -> bool:
    request_id = str(request_id or "").strip()
    if not request_id:
        return False
    with _OPTIMIZER_CANCEL_LOCK:
        return request_id in _OPTIMIZER_CANCELLED


def _optimizer_forget_cancel(request_id: str) -> None:
    request_id = str(request_id or "").strip()
    with _OPTIMIZER_CANCEL_LOCK:
        while request_id in _OPTIMIZER_CANCELLED:
            _OPTIMIZER_CANCELLED.remove(request_id)


def _optimizer_raise_if_cancelled(request_id: str) -> None:
    if _optimizer_is_cancelled(request_id):
        raise _OptimizerCancelled("Prompt optimization was cancelled")


def _optimizer_thinking_off_payload(api_format: str) -> dict[str, Any]:
    """The extra request fields that switch a reasoning model's thinking off.

    There is no standard field for this. `chat_template_kwargs.enable_thinking`
    is what llama.cpp's server, vLLM, SGLang, LM Studio and Ollama all read for
    the Qwen family, and Gemini uses a zero thinking budget. Both are kept in a
    *separate* dict so the request can be retried without them: an endpoint that
    rejects unknown fields (OpenAI itself does) must still answer.
    """
    if api_format == OPTIMIZER_FORMAT_GEMINI:
        return {"generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}}
    if api_format == OPTIMIZER_FORMAT_RESPONSES:
        # Nothing to send. `chat_template_kwargs` is a chat-completions extension
        # that the Responses API does not accept, and the Responses API keeps a
        # model's reasoning in `reasoning` output items or `reasoning_text`
        # content parts, which `_optimizer_responses_text` skips by type.
        # Sending the chat switch here would only cost every request a
        # rejected first attempt.
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": OPTIMIZER_REASONING_EFFORT}}


def _optimizer_merge_payload(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


# LM Studio's OpenAI-compatible server answers this to an `image_url` whose data
# URL it will not decode. It is not about base64 at all: the reference *is* a
# base64 data URL, but the server only decodes JPEG and PNG and says this for
# WebP (lmstudio-bug-tracker #1752). ComfyUI inputs are often WebP, so the
# request is retried once with every image transcoded to JPEG.
_OPTIMIZER_IMAGE_REJECTED_RE = re.compile(r"must be a base ?64[ -]encoded image", flags=re.I)
OPTIMIZER_IMAGE_RETRY_JPEG_QUALITY = 90


def _optimizer_image_fit(width: int, height: int) -> tuple[int, int] | None:
    """The size an image is shrunk to for the optimizer, or None when it already fits.

    One uniform factor for both axes, rounded down so the area never ends up
    above `OPTIMIZER_IMAGE_MAX_PIXELS`.
    """
    width, height = int(width), int(height)
    area = width * height
    if area <= OPTIMIZER_IMAGE_MAX_PIXELS or width < 1 or height < 1:
        return None
    scale = math.sqrt(OPTIMIZER_IMAGE_MAX_PIXELS / float(area))
    return max(1, int(width * scale)), max(1, int(height * scale))


def _optimizer_rgb_image(image):
    """`image` as RGB, a transparent one flattened onto white.

    JPEG has no alpha, and `convert("RGB")` alone would put the subject of a
    cut-out reference on black.
    """
    from PIL import Image

    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        flattened = Image.new("RGB", image.size, (255, 255, 255))
        flattened.paste(image.convert("RGBA"), mask=image.convert("RGBA").split()[-1])
        return flattened
    return image.convert("RGB")


def _optimizer_resized_image_bytes(path: str) -> bytes | None:
    """The image file shrunk to `OPTIMIZER_IMAGE_MAX_PIXELS` as JPEG bytes.

    None when the file already fits or cannot be read as an image, and the
    caller then sends the file as it is: a re-encode is lossy, so it is only
    paid for when the pixels are being thrown away anyway.
    """
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as source:
            # Checked on the stored size, which a 90-degree EXIF turn does not
            # change the area of, so a file that fits is never decoded at all.
            if _optimizer_image_fit(source.width, source.height) is None:
                return None
            # Re-saving drops the EXIF block, so the orientation it carried has
            # to be applied to the pixels or a portrait photo arrives sideways.
            image = _optimizer_rgb_image(ImageOps.exif_transpose(source))
        original = image.size
        image = image.resize(_optimizer_image_fit(*original) or original, Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=OPTIMIZER_IMAGE_RETRY_JPEG_QUALITY)
    except Exception as exc:
        logging.warning(
            "MiniMax H3 Easy: could not resize %s for the prompt optimizer (%s); sending it as it is.",
            os.path.basename(path), exc,
        )
        return None
    _optimizer_log(
        "resized %s from %dx%d to %dx%d for the optimizer",
        os.path.basename(path), original[0], original[1], image.width, image.height,
    )
    return buffer.getvalue()


def _optimizer_fit_image_tensor(image):
    """A `[B, H, W, C]` image tensor shrunk to `OPTIMIZER_IMAGE_MAX_PIXELS`."""
    size = _optimizer_image_fit(int(image.shape[2]), int(image.shape[1]))
    if size is None:
        return image
    return h3._resize(image, size[0], size[1], "disabled")


def _optimizer_jpeg_data_url(url: str) -> str | None:
    """`url` re-encoded as a JPEG data URL, or None when it already is one or cannot be read."""
    text = str(url or "")
    if not text.startswith("data:") or "," not in text:
        return None
    header, encoded = text.split(",", 1)
    if ";base64" not in header:
        return None
    if header[5:].split(";", 1)[0].strip().lower() in ("image/jpeg", "image/jpg"):
        return None
    try:
        from PIL import Image

        image = Image.open(io.BytesIO(base64.b64decode(encoded)))
        image.load()
        image = _optimizer_rgb_image(image)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=OPTIMIZER_IMAGE_RETRY_JPEG_QUALITY)
    except Exception as exc:
        logging.warning("MiniMax H3 Easy: could not re-encode a reference image as JPEG (%s).", exc)
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _optimizer_payload_with_jpeg_images(payload: Any) -> tuple[Any, int]:
    """A copy of the payload with every image part transcoded to JPEG, and how many changed.

    Walks the two OpenAI shapes alike: chat completions carries
    `{"type": "image_url", "image_url": {"url": ...}}`, the Responses API
    `{"type": "input_image", "image_url": "..."}`. Parts already in JPEG are
    left as they are, so a zero count means a retry would send the same bytes.
    """
    if isinstance(payload, list):
        items = [_optimizer_payload_with_jpeg_images(item) for item in payload]
        return [item for item, _ in items], sum(count for _, count in items)
    if not isinstance(payload, Mapping):
        return payload, 0
    kind = payload.get("type")
    if kind == "image_url" and isinstance(payload.get("image_url"), Mapping):
        replaced = _optimizer_jpeg_data_url(str(payload["image_url"].get("url") or ""))
        if replaced is None:
            return dict(payload), 0
        return {**payload, "image_url": {**payload["image_url"], "url": replaced}}, 1
    if kind == "input_image" and isinstance(payload.get("image_url"), str):
        replaced = _optimizer_jpeg_data_url(payload["image_url"])
        if replaced is None:
            return dict(payload), 0
        return {**payload, "image_url": replaced}, 1
    result: dict[str, Any] = {}
    total = 0
    for key, value in payload.items():
        result[key], count = _optimizer_payload_with_jpeg_images(value)
        total += count
    return result, total


def _optimizer_http_timeout(settings: Mapping[str, Any]) -> float:
    """The configured request timeout, clamped like the normalizer clamps it."""
    try:
        value = float(settings.get("http_timeout") or PROMPT_OPTIMIZER_TIMEOUT_SECONDS)
    except (TypeError, ValueError):
        value = float(PROMPT_OPTIMIZER_TIMEOUT_SECONDS)
    return float(min(PROMPT_OPTIMIZER_TIMEOUT_LIMIT_SECONDS, max(PROMPT_OPTIMIZER_TIMEOUT_MIN_SECONDS, value)))


def _optimizer_http_post(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    extra: Mapping[str, Any],
    timeout_seconds: float = PROMPT_OPTIMIZER_TIMEOUT_SECONDS,
) -> Any:
    """POST the payload, retrying without `extra` if the endpoint rejects it.

    The thinking switches are the only optional fields, and a server that has
    never heard of them answers 400 rather than ignoring them. Dropping them and
    trying again is better than failing outright — `_strip_optimizer_output` is
    still there to catch a tagged reasoning block.

    The other retry is for the image format: a 400 matching
    `_OPTIMIZER_IMAGE_REJECTED_RE` means the server would not decode a
    reference (LM Studio and WebP), so the images are transcoded to JPEG once
    and the attempts start over from the current one. A payload whose images
    were already JPEG is not resent; the error is raised with the explanation.
    """

    def plan(base: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        return ([_optimizer_merge_payload(base, extra)] if extra else []) + [base]

    attempts = plan(payload)
    transcoded = False
    last: Exception | None = None
    index = 0
    while index < len(attempts):
        body = attempts[index]
        index += 1
        try:
            response = _optimizer_http_request("POST", url, timeout_seconds, json=body, headers=dict(headers))
        except requests.Timeout as exc:
            # Name the setting: "Read timed out" alone does not say that the
            # limit is this pack's and can be raised.
            raise RuntimeError(
                f"Prompt optimization request timed out after {int(timeout_seconds)} s with no answer from the "
                "server. Raise \"Request timeout\" in the prompt optimization settings if the model needs longer."
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Prompt optimization request failed: {exc}") from exc
        # The status is read rather than raised on, because the retry below has
        # to see the code that `raise_for_status` would have hidden inside the
        # exception.
        if response.status_code >= 400:
            detail = response.text or ""
            last = RuntimeError(f"Prompt optimization API error ({response.status_code}): {detail[:1000]}")
            if response.status_code == 400 and _OPTIMIZER_IMAGE_REJECTED_RE.search(detail):
                if not transcoded:
                    payload, changed = _optimizer_payload_with_jpeg_images(payload)
                    if changed:
                        transcoded = True
                        _optimizer_log(
                            "the endpoint rejected a reference image's format; re-encoding %d image(s) as JPEG "
                            "and retrying",
                            changed,
                        )
                        # The same thinking-switch sequence again, from the step
                        # that failed: the switch was not what was rejected.
                        attempts = plan(payload)[index - 1:]
                        index = 0
                        continue
                raise RuntimeError(
                    f"{last} - the server accepts only JPEG or PNG reference images"
                    + (" and rejected them even after they were re-encoded as JPEG" if transcoded else "")
                ) from None
            if index < len(attempts) and response.status_code in {400, 404, 422}:
                _optimizer_log(
                    "the endpoint rejected the thinking-off fields (%d); retrying without them", response.status_code,
                )
                continue
            raise last
        try:
            return response.json()
        except ValueError as exc:
            raise RuntimeError("Prompt optimization API returned invalid JSON") from exc
    raise last or RuntimeError("Prompt optimization request failed")


def _optimizer_http_json(
    api_url: str,
    api_key: str,
    model: str,
    api_format: str,
    system_prompt: str,
    user_prompt: str,
    media_parts: list[dict[str, Any]] | None = None,
    timeout_seconds: float = PROMPT_OPTIMIZER_TIMEOUT_SECONDS,
    unload_after: bool = False,
) -> str:
    url = _normalize_optimizer_url(api_url, api_format, model)
    api_key = str(api_key or "").strip()
    media_parts = list(media_parts or [])
    started = time.perf_counter()
    _optimizer_log(
        "optimizing the prompt via %s (model=%s, guide=%d chars, prompt=%d chars, media parts=%d)",
        api_format, model or "?", len(system_prompt), len(user_prompt), len(media_parts),
    )
    if api_format == "gemini":
        if not api_key:
            raise ValueError("Prompt optimization API key is required for Gemini Native")
        headers = {"Content-Type": "application/json", "Accept": "application/json", "x-goog-api-key": api_key}
        # Some Gemini-compatible channels accept the native payload and return
        # candidates but silently ignore systemInstruction. Keep the complete
        # Prompt Guide and the user's source prompt in the same user text part,
        # matching the node's previously verified working Gemini request.
        instruction_and_prompt = (
            system_prompt
            + "\n\n=== USER PROMPT TO OPTIMIZE ===\n"
            + user_prompt
            + "\n\nFollow the Prompt Guide above and return only the final rewritten MiniMax H3 prompt."
        )
        parts = [{"text": instruction_and_prompt}] + media_parts
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.35, "maxOutputTokens": PROMPT_OPTIMIZER_MAX_OUTPUT_TOKENS},
        }
    elif api_format == "responses":
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        user_content: list[dict[str, Any]] = [{"type": "input_text", "text": user_prompt}]
        user_content.extend(media_parts)
        payload = {
            "model": model,
            "instructions": system_prompt,
            "input": [{"role": "user", "content": user_content}],
            "store": False,
            "stream": False,
            "temperature": 0.35,
            "max_output_tokens": PROMPT_OPTIMIZER_MAX_OUTPUT_TOKENS,
        }
    else:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        content: str | list[dict[str, Any]]
        if media_parts:
            content = [{"type": "text", "text": user_prompt}, *media_parts]
        else:
            content = user_prompt
        payload = {"model": model, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}], "stream": False, "temperature": 0.35, "max_tokens": PROMPT_OPTIMIZER_MAX_OUTPUT_TOKENS}
    try:
        data = _optimizer_http_post(
            url, headers, payload, _optimizer_thinking_off_payload(api_format), timeout_seconds=timeout_seconds,
        )
    finally:
        # In `finally` rather than after the answer: a request that failed can
        # still have left the model resident, and this setting exists to get the
        # VRAM back before the workflow runs.
        if unload_after:
            _optimizer_auto_remote_unload(api_url, api_key, model, api_format)
    if api_format == "gemini":
        candidates = data.get("candidates") if isinstance(data, dict) else None
        if not isinstance(candidates, list) or not candidates:
            feedback = data.get("promptFeedback") if isinstance(data, dict) else None
            reason = feedback.get("blockReason") if isinstance(feedback, dict) else None
            detail = f": {reason}" if reason else ""
            raise RuntimeError(f"Gemini API returned no candidates{detail}")
        candidate = candidates[0] if isinstance(candidates[0], dict) else {}
        parts = candidate.get("content", {}).get("parts", []) if isinstance(candidate.get("content"), dict) else []
        text = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict) and part.get("text") is not None)
        if not text.strip():
            finish_reason = candidate.get("finishReason") or candidate.get("finish_reason") or "unknown"
            raise RuntimeError(f"Gemini API returned no text (finish reason: {finish_reason})")
    elif api_format == "responses":
        text = _optimizer_responses_text(data)
    else:
        content = ((data.get("choices") or [{}])[0].get("message", {}) or {}).get("content", "")
        text = content if isinstance(content, str) else "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    # The HTTP formats used to skip this entirely, so a reasoning block reached
    # the H3 prompt verbatim even though the switches above ask for none.
    text = _strip_optimizer_output(text)
    if not text:
        raise RuntimeError("Prompt optimization API returned an empty response")
    _optimizer_log("prompt optimization finished in %.1fs (%d chars)", time.perf_counter() - started, len(text))
    return text


def _optimizer_asset_path(asset: Mapping[str, Any]) -> str | None:
    filename = str(asset.get("filename") or "").strip()
    if not filename or os.path.isabs(filename):
        return None
    storage = str(asset.get("storage") or "input").lower()
    roots = {
        "input": folder_paths.get_input_directory(),
        "output": folder_paths.get_output_directory(),
        "temp": folder_paths.get_temp_directory(),
    }
    root = os.path.realpath(roots.get(storage, roots["input"]))
    subfolder = str(asset.get("subfolder") or "").replace("\\", "/").strip("/")
    candidate = os.path.realpath(os.path.join(root, subfolder, filename))
    if candidate != root and not candidate.startswith(root + os.sep):
        return None
    return candidate if os.path.isfile(candidate) else None


def _optimizer_inline_part(mime: str, encoded: str, api_format: str) -> dict[str, Any]:
    """One base64 asset in whatever shape this format expects.

    The three HTTP formats spell the same thing three ways, and both the
    whole-file path and the sampled-video path have to produce it, so the
    spelling lives here rather than at either call site. Only Gemini takes a
    mime other than an image one: the two OpenAI shapes have no part for video
    or audio, so their callers only ever reach this with a still.
    """
    if api_format == OPTIMIZER_FORMAT_GEMINI:
        return {"inlineData": {"mimeType": mime, "data": encoded}}
    data_url = f"data:{mime};base64,{encoded}"
    if api_format == OPTIMIZER_FORMAT_RESPONSES:
        return {"type": "input_image", "image_url": data_url}
    return {"type": "image_url", "image_url": {"url": data_url}}


def _optimizer_video_sample_count(sample: str) -> int:
    """How many stills one reference video becomes.

    The setting is a plain frame budget; anything unrecognised (including the
    rate ids this setting shipped with) falls back to the default rather than to
    zero frames, because a video the optimizer cannot see is the one outcome
    worth avoiding.
    """
    value = str(sample or "").strip().lower()
    if value not in OPTIMIZER_VIDEO_SAMPLES:
        value = OPTIMIZER_VIDEO_SAMPLE_DEFAULT
    match = re.match(r"(\d+)", value)
    count = int(match.group(1)) if match else OPTIMIZER_VIDEO_STILLS
    return min(OPTIMIZER_VIDEO_SAMPLE_MAX, max(OPTIMIZER_VIDEO_SAMPLE_MIN, count))


def _optimizer_video_sample_times(duration: float, minimum: int = 2) -> list[float]:
    """Candidate seek points across a clip of `duration` seconds.

    One per second, first and last included. The last one is nudged just inside
    the clip because seeking to the exact end lands past the final frame. A clip
    too short to yield `minimum` candidates at that rate is sampled faster
    instead: a 4 second reference must still be able to fill a 12 frame budget.
    """
    if duration <= 0:
        return []
    end = max(0.0, duration - 0.05)
    count = min(
        OPTIMIZER_VIDEO_SAMPLE_MAX_CANDIDATES,
        max(2, minimum, int(duration * OPTIMIZER_VIDEO_SAMPLE_RATE) + 1),
    )
    if end <= 0:
        return [0.0]
    step = end / float(count - 1)
    return [step * index for index in range(count)]


def _optimizer_video_candidate_indices(total: int, fps: float, minimum: int = 2) -> list[int]:
    """The same candidate set as `_optimizer_video_sample_times`, by frame index.

    Used where the frames are already decoded, so the clip is addressed by index
    instead of by seek time.
    """
    if total <= 0:
        return []
    step = max(1, int(round(float(fps or 24.0) / OPTIMIZER_VIDEO_SAMPLE_RATE)))
    if minimum > 1:
        step = max(1, min(step, total // max(1, minimum - 1)))
    indices = list(range(0, total, step))
    if indices[-1] != total - 1:
        indices.append(total - 1)
    limit = OPTIMIZER_VIDEO_SAMPLE_MAX_CANDIDATES
    if len(indices) > limit:
        stride = len(indices) / float(limit)
        thinned = [indices[min(len(indices) - 1, int(index * stride))] for index in range(limit)]
        thinned[-1] = indices[-1]
        indices = sorted(set(thinned))
    return indices


def _select_change_frames(scores: Sequence[float], count: int) -> list[int]:
    """Choose `count` candidates: both ends, then wherever the picture moved.

    A reference clip is judged by where it starts and where it ends, so those two
    are never given up. What is left of the budget goes to the candidates that
    differ most from the frame before them: that is where the cut, the gesture or
    the camera move is, and it is what an evenly spaced sample keeps missing on a
    clip that holds still and then does one thing.
    """
    total = len(scores)
    if total <= count:
        return list(range(total))
    if count <= 1:
        return [0] if total else []
    chosen = {0, total - 1}
    for index in sorted(range(1, total - 1), key=lambda position: (-scores[position], position)):
        if len(chosen) >= count:
            break
        chosen.add(index)
    return sorted(chosen)


def _optimizer_video_sample_detail(times: Sequence[float], duration: float = 0.0) -> str:
    """Where in the clip the attached stills came from.

    "In chronological order" was enough while the sampling was even. The change
    based selection deliberately is not, so the timestamps have to be stated:
    otherwise a held shot followed by a cut reads as four steady seconds, and
    the model describes motion that is not there — or misses the speed of the
    motion that is.
    """
    stamps = " / ".join(f"{float(value):.1f}s" for value in times if value is not None)
    if not stamps:
        return OPTIMIZER_VIDEO_SAMPLE_ORDER
    clip = f" of a {duration:.1f}s clip" if duration > 0 else ""
    return (
        f"at {stamps}{clip}. The spacing is uneven, so read the timestamps rather than "
        "assuming a constant interval"
    )


def _optimizer_still_change_scores(thumbnails: Sequence[Any]) -> list[float]:
    """Mean absolute difference from the previous candidate, per candidate.

    Pillow ships with ComfyUI and already holds the decoded frame, so the score
    needs no extra dependency; the first candidate has nothing to compare
    against and is forced in by `_select_change_frames` anyway.
    """
    scores = [0.0]
    try:
        from PIL import ImageChops, ImageStat
    except ImportError:
        return scores + [0.0] * max(0, len(thumbnails) - 1)
    for previous, current in zip(thumbnails, thumbnails[1:]):
        try:
            scores.append(float(ImageStat.Stat(ImageChops.difference(previous, current)).mean[0]))
        except Exception:
            scores.append(0.0)
    return scores


def _optimizer_media_items(
    resources: list[Mapping[str, Any]],
    api_format: str,
    sample: str = OPTIMIZER_VIDEO_SAMPLE_DEFAULT,
) -> list[dict[str, Any]]:
    """Resolve the editor's media list into taggable request parts.

    Every readable asset is kept, including the ones this format cannot carry:
    their `parts` is empty so a caller can say what it skipped instead of
    quietly dropping the reference. `tag` is the same `<Picture N>` the prompt
    uses. A video that cannot be sent whole becomes `sampled` stills, which is
    the only way it reaches a chat-completions API at all.
    """
    items: list[dict[str, Any]] = []
    ordinals: dict[str, int] = {}
    for resource in resources[:MAX_MEDIA]:
        asset = resource.get("asset") if isinstance(resource.get("asset"), Mapping) else {}
        path = _optimizer_asset_path(asset)
        media_type = str(resource.get("type") or "").lower()
        if not path or media_type not in {"image", "video", "audio"}:
            continue
        ordinals[media_type] = ordinals.get(media_type, 0) + 1
        tag = str(resource.get("tag") or "").strip() or f"{media_type} {ordinals[media_type]}"
        parts: list[dict[str, Any]] = []
        try:
            # An image above OPTIMIZER_IMAGE_MAX_PIXELS is shrunk before it is
            # embedded, which also takes it out of the file-size cap below.
            resized = _optimizer_resized_image_bytes(path) if media_type == "image" else None
            if resized is not None:
                parts = [_optimizer_inline_part("image/jpeg", base64.b64encode(resized).decode("ascii"), api_format)]
            # Only whole-file embedding is size-capped. The item survives either
            # way, so an oversized video can still be sampled into stills.
            elif os.path.getsize(path) <= OPTIMIZER_MEDIA_MAX_BYTES:
                mime = mimetypes.guess_type(path)[0] or {"image": "image/jpeg", "video": "video/mp4", "audio": "audio/wav"}[media_type]
                if api_format == OPTIMIZER_FORMAT_GEMINI or media_type == "image":
                    with open(path, "rb") as handle:
                        encoded = base64.b64encode(handle.read()).decode("ascii")
                    parts = [_optimizer_inline_part(mime, encoded, api_format)]
        except (OSError, ValueError):
            parts = []
        sampled = not parts and media_type == "video"
        times: list[float] = []
        duration = 0.0
        if sampled:
            parts, times, duration = _optimizer_video_still_parts(path, sample=sample, api_format=api_format)
            sampled = bool(parts)
        items.append({
            "tag": tag, "type": media_type, "path": path, "parts": parts,
            "sampled": sampled, "times": times, "duration": duration,
        })
    return items


def _optimizer_media_manifest(items: Sequence[Mapping[str, Any]]) -> str:
    """Name what each attached part actually is.

    Without this the model receives an unlabelled pile of images and has to
    guess which reference each one belongs to — and a sampled video looks like
    several unrelated pictures rather than one clip.
    """
    lines = []
    for item in items:
        parts = item.get("parts") or []
        if not parts:
            continue
        if item.get("sampled"):
            detail = _optimizer_video_sample_detail(item.get("times") or [], float(item.get("duration") or 0.0))
            lines.append(
                f"- {item['tag']}: {len(parts)} still frames from one video clip, sampled {detail}. "
                "They are that single video reference, not separate images."
            )
        else:
            lines.append(f"- {item['tag']}: 1 {item['type']}")
    if not lines:
        return ""
    return "Attached media parts, in order:\n" + "\n".join(lines)


def _optimizer_video_still(frame, max_side: int) -> tuple[bytes, Any] | None:
    """One decoded frame as JPEG bytes plus the thumbnail its change is scored on.

    Candidates are encoded as they are decoded rather than kept as images: at
    one per second a long reference would otherwise hold a few hundred full-size
    bitmaps in memory only to throw most of them away.
    """
    try:
        image = frame.to_image().convert("RGB")
        longest = max(image.width, image.height)
        if longest > max_side:
            scale = max_side / longest
            image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        side = OPTIMIZER_VIDEO_SAMPLE_SCORE_SIDE
        thumbnail = image.convert("L").resize((side, side))
    except Exception as exc:
        logging.warning("MiniMax H3 Easy: could not encode a sampled frame (%s).", exc)
        return None
    return buffer.getvalue(), thumbnail


def _optimizer_video_still_parts(
    path: str,
    sample: str = OPTIMIZER_VIDEO_SAMPLE_DEFAULT,
    max_side: int = OPTIMIZER_VIDEO_STILL_MAX_SIDE,
    api_format: str = OPTIMIZER_FORMAT_OPENAI,
) -> tuple[list[dict[str, Any]], list[float], float]:
    """Sample a video file into the stills that stand in for it.

    A chat completion has no video channel, so this is the only way a reference
    video reaches the optimizer. Candidates are taken at one per second — seeked
    rather than decoded in full, since a reference clip can be long — and the
    `sample` budget is then spent on the first frame, the last frame and the
    biggest changes in between. Files whose duration is unknown (or that refuse
    to seek) fall back to a strided sequential decode.

    Returns the parts, the timestamp of each one and the clip's duration. The
    times are part of the answer rather than a detail of it: the frames are
    deliberately not evenly spaced, so a caller that cannot say where they came
    from leaves the model guessing at everything between them.
    """
    empty: tuple[list[dict[str, Any]], list[float], float] = ([], [], 0.0)
    if not path:
        return empty
    try:
        import av
    except ImportError:
        logging.warning("MiniMax H3 Easy: PyAV is unavailable, so reference videos cannot be sampled.")
        return empty
    count = _optimizer_video_sample_count(sample)
    candidates: list[tuple[bytes, Any, float]] = []
    try:
        with av.open(path) as container:
            streams = container.streams.video
            if not streams:
                return empty
            stream = streams[0]
            stream.thread_type = "AUTO"
            duration = 0.0
            if stream.duration and stream.time_base:
                duration = float(stream.duration * stream.time_base)
            elif container.duration:
                duration = float(container.duration) / float(av.time_base)
            if duration > 0 and stream.time_base:
                for seconds in _optimizer_video_sample_times(duration, count):
                    try:
                        # Seeking lands on the keyframe before the target, so the
                        # decode is carried forward to the frame actually asked
                        # for: a candidate set that silently collapses onto one
                        # keyframe per GOP has no changes left to measure.
                        target = int(seconds / stream.time_base)
                        container.seek(target, stream=stream)
                        frame = None
                        for decoded in container.decode(stream):
                            frame = decoded
                            if decoded.pts is None or decoded.pts >= target:
                                break
                    except Exception:
                        frame = None
                    if frame is None:
                        continue
                    still = _optimizer_video_still(frame, max_side)
                    if still is not None:
                        # The frame's own timestamp rather than the one asked
                        # for: the decode stops at the first frame at or past
                        # the target, which is not exactly it.
                        actual = float(frame.pts * stream.time_base) if frame.pts is not None else seconds
                        candidates.append((still[0], still[1], actual))
            if not candidates:
                container.seek(0)
                rate = float(stream.average_rate or 0) or 24.0
                stride = max(1, int(round(rate / OPTIMIZER_VIDEO_SAMPLE_RATE)))
                for index, frame in enumerate(container.decode(stream)):
                    if index % stride:
                        continue
                    still = _optimizer_video_still(frame, max_side)
                    if still is not None:
                        candidates.append((still[0], still[1], index / rate))
                    if len(candidates) >= OPTIMIZER_VIDEO_SAMPLE_MAX_CANDIDATES:
                        break
    except Exception as exc:
        logging.warning("MiniMax H3 Easy: could not sample %s for the prompt optimizer (%s).", os.path.basename(path), exc)
        return empty
    if not candidates:
        return empty
    scores = _optimizer_still_change_scores([thumbnail for _, thumbnail, _ in candidates])
    chosen = _select_change_frames(scores, count)
    parts = [
        _optimizer_inline_part("image/jpeg", base64.b64encode(candidates[index][0]).decode("ascii"), api_format)
        for index in chosen
    ]
    times = [candidates[index][2] for index in chosen]
    if parts:
        _optimizer_log(
            "sampled %d of %d candidate frames from %s (%s)",
            len(parts), len(candidates), os.path.basename(path),
            " / ".join(f"{value:.1f}s" for value in times),
        )
    return parts, times, duration


def _optimizer_media_parts(
    resources: list[Mapping[str, Any]],
    api_format: str,
    sample: str = OPTIMIZER_VIDEO_SAMPLE_DEFAULT,
) -> list[dict[str, Any]]:
    return [part for item in _optimizer_media_items(resources, api_format, sample) for part in item["parts"]]


def _media_counts_from_kwargs(kwargs: Mapping[str, Any]) -> dict[str, int]:
    counts = {"image": 0, "video": 0, "audio": 0}
    for index in range(1, MAX_MEDIA + 1):
        kind = str(kwargs.get(f"media_type_{index}") or "").lower()
        if kind in counts and kwargs.get(f"media_{index}") is not None:
            counts[kind] += 1
    direct = kwargs.get("media")
    if direct is not None:
        counts[_infer_media_type(direct)] += 1
    return counts


def _optimizer_system_prompt(
    scene_guide: str,
    mode: str,
    seconds: float,
    media_counts: Mapping[str, int],
    attached_media_count: int = 0,
    described_media_count: int = 0,
    attached_manifest: str = "",
) -> str:
    prompt = _prompt_guide_bundle(scene_guide, mode, seconds, media_counts)
    actual_count = max(0, int(attached_media_count or 0))
    described_count = max(0, int(described_media_count or 0))
    if described_count:
        # The media itself was perceived in a separate pass; this request only
        # carries the resulting descriptions.
        return prompt + (
            "\n\n=== MEDIA EVIDENCE RULE ===\n"
            f"Descriptions of {described_count} connected media are listed under CONNECTED MEDIA below. "
            "You produced them yourself from the actual connected media, so treat them as observed evidence for the tags they name. "
            "Do not invent any detail beyond those descriptions and the user's prompt. "
            "For a media tag with no description, preserve the tag and infer only from the user's text and explicit instructions, never from an imagined asset."
        )
    if actual_count:
        manifest = f"{attached_manifest.strip()}\n" if attached_manifest.strip() else ""
        prompt += (
            "\n\n=== MEDIA EVIDENCE RULE ===\n"
            f"Actual media references attached to this request: {actual_count}.\n"
            f"{manifest}"
            "The presence of a media part in the request does not prove that you can perceive it. "
            "Use visual, video, or audio details only when they are directly observable to your model in the attached media parts. "
            "If your model or API does not support the media modality, treat that media as unavailable. "
            "Do not invent or confidently describe details for any referenced media that is not actually attached. "
            "For a media tag without corresponding attached evidence, preserve the tag and infer only from the original user prompt and explicit instructions, never from an imagined asset."
        )
    else:
        prompt += (
            "\n\n=== MEDIA EVIDENCE RULE ===\n"
            "No actual media file was attached to this request. Do not invent, hallucinate, or confidently describe the content of any image, video, or audio reference. "
            "Preserve media reference tags when needed, but infer only from the original user prompt and explicit instructions. Never fabricate a subject, appearance, action, setting, sound, or other media detail."
        )
    return prompt


_OPTIMIZER_THINK_TAGS = "think|thinking|reasoning|thought|analysis"
# Greedy on purpose: everything up to and including the LAST closing tag goes.
# The opening tag is optional because most Qwen-family chat templates *pre-open*
# `<think>` in the assistant turn, so what the model actually returns starts with
# bare reasoning prose and the only tag in the string is the closing one.
# Requiring the opening tag let that whole reasoning block into the H3 prompt.
_OPTIMIZER_THINK_CLOSE_RE = re.compile(rf"\A.*</(?:{_OPTIMIZER_THINK_TAGS})>", flags=re.I | re.S)
_OPTIMIZER_OPEN_THINK_RE = re.compile(rf"\A\s*<(?:{_OPTIMIZER_THINK_TAGS})>", flags=re.I)
# Channel markers instead of tags. gpt-oss writes Harmony's `<|channel|>`, but the
# pipes move: Gemma 4 opens with `<|channel>thought` and closes with `<channel|>`,
# so every spelling of the same marker has to be accepted.
_OPTIMIZER_CHANNEL_MARK = r"<\|?channel\|?>"
_OPTIMIZER_MESSAGE_MARK = r"<\|?message\|?>"
# Both are greedy: the prompt is whatever follows the LAST marker.
_OPTIMIZER_FINAL_CHANNEL_RE = re.compile(
    rf"\A.*{_OPTIMIZER_CHANNEL_MARK}\s*final\s*{_OPTIMIZER_MESSAGE_MARK}", flags=re.I | re.S
)
# A thinking channel that is closed by a bare marker, with no `final` role and no
# `<|message|>` after it — the prompt simply starts there.
_OPTIMIZER_THOUGHT_CHANNEL_RE = re.compile(
    rf"\A.*{_OPTIMIZER_CHANNEL_MARK}\s*(?:{_OPTIMIZER_THINK_TAGS})\b.*"
    rf"{_OPTIMIZER_CHANNEL_MARK}\s*(?:{_OPTIMIZER_MESSAGE_MARK})?",
    flags=re.I | re.S,
)
_OPTIMIZER_OPEN_CHANNEL_RE = re.compile(
    rf"\A\s*{_OPTIMIZER_CHANNEL_MARK}\s*(?:{_OPTIMIZER_THINK_TAGS})\b", flags=re.I
)
_OPTIMIZER_TRAILING_TOKEN_RE = re.compile(r"<\|(?:return|end|endoftext|im_end)\|>\s*\Z", flags=re.I)


def _opens_with_thinking(text: Any) -> bool:
    """Whether the text begins inside a reasoning block.

    On a value `_strip_optimizer_output` has already worked through, this means
    the block was never closed: the model was still thinking when it ran out of
    tokens, so there is no prompt anywhere in it.
    """
    value = str(text or "").strip()
    return bool(_OPTIMIZER_OPEN_THINK_RE.match(value) or _OPTIMIZER_OPEN_CHANNEL_RE.match(value))


def _strip_optimizer_output(text: Any) -> str:
    """Reduce a model's answer to the prompt text itself.

    Reasoning models emit a thinking block before the answer, and it must never
    reach the H3 prompt. Thinking is switched off per format where the backend
    allows it; this is the backstop for models that ignore that, or whose chat
    template opens the block for them so only its closing tag is ever emitted.

    Untagged reasoning cannot be removed here — nothing marks where it ends — so
    the switches in the request are what actually has to work.
    """
    value = str(text or "").strip()
    value = _OPTIMIZER_FINAL_CHANNEL_RE.sub("", value).strip()
    value = _OPTIMIZER_THOUGHT_CHANNEL_RE.sub("", value).strip()
    value = _OPTIMIZER_TRAILING_TOKEN_RE.sub("", value).strip()
    value = _OPTIMIZER_THINK_CLOSE_RE.sub("", value).strip()
    if _OPTIMIZER_OPEN_THINK_RE.match(value) or _OPTIMIZER_OPEN_CHANNEL_RE.match(value):
        # An unterminated block means the answer was cut off mid-thought, so
        # there is no prompt in here at all.
        return ""
    value = re.sub(r"^```(?:[a-zA-Z]*)\s*", "", value)
    value = re.sub(r"\s*```$", "", value)
    return value.strip()


def _tokenizer_accepts(clip, name: str) -> bool:
    """True when the tokenizer declares `name` as a real parameter.

    Every tokenizer also takes **kwargs, so an unsupported media argument is
    silently dropped instead of raising. Checking the signature is what keeps
    `video=` away from an encoder that would ignore it.
    """
    try:
        return name in inspect.signature(clip.tokenizer.tokenize_with_weights).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def _tensor_change_scores(frames, indices: Sequence[int]) -> list[float]:
    """Mean absolute difference between consecutive candidates of a frame batch.

    The tensor is already in memory here, so the thumbnail is taken by striding
    rather than by resizing.
    """
    try:
        small = frames[list(indices)][..., :3].float()
        step_h = max(1, int(small.shape[1]) // OPTIMIZER_VIDEO_SAMPLE_SCORE_SIDE)
        step_w = max(1, int(small.shape[2]) // OPTIMIZER_VIDEO_SAMPLE_SCORE_SIDE)
        small = small[:, ::step_h, ::step_w, :]
        diff = (small[1:] - small[:-1]).abs().mean(dim=(1, 2, 3))
        return [0.0] + [float(value) for value in diff]
    except Exception:
        return [0.0] * len(indices)


def _sample_frames(frames, fps: float, limit: int):
    """Thin a decoded frame batch to `limit` frames, the same way the file path does.

    Candidates at one per second, then the first frame, the last frame and the
    biggest changes in between. Returns the frames and the second each of them
    sits at, because that selection is not evenly spaced and the encoder is told
    so in words.
    """
    rate = float(fps or 24.0)
    try:
        count = int(frames.shape[0])
    except (AttributeError, IndexError, TypeError):
        return frames, []
    if count <= limit:
        return frames, [index / rate for index in range(count)]
    indices = _optimizer_video_candidate_indices(count, rate, limit)
    if len(indices) > limit:
        chosen = _select_change_frames(_tensor_change_scores(frames, indices), limit)
        indices = [indices[position] for position in chosen]
    return frames[indices], [index / rate for index in indices]


def _stack_stills(stills: list) -> Any:
    """Pack per-image tensors into the single batch an `image=` tokenizer wants.

    Such a tokenizer derives one resize target from the batch shape, so images
    that do not already match the first one are stretched to it. Tokenizers
    that accept an `images=` list keep their original sizes instead.
    """
    first = stills[0][..., :3]
    if len(stills) == 1:
        return first
    height, width = int(first.shape[1]), int(first.shape[2])
    normalized = [first]
    for image in stills[1:]:
        image = image[..., :3]
        if int(image.shape[1]) != height or int(image.shape[2]) != width:
            image = h3._resize(image, width, height, "disabled")
        normalized.append(image)
    return torch.cat(normalized, dim=0)


def _optimizer_clip_still_media(clip, stills: list) -> dict[str, Any]:
    """Stills on whichever image argument this tokenizer declares, or {} for none."""
    if not stills:
        return {}
    if _tokenizer_accepts(clip, "images"):
        return {"images": [image[..., :3] for image in stills]}
    if _tokenizer_accepts(clip, "image"):
        return {"image": _stack_stills(stills)}
    return {}


def _optimizer_clip_media(
    clip,
    items: list[_MediaInput],
    sample: str = OPTIMIZER_VIDEO_SAMPLE_DEFAULT,
) -> tuple[dict[str, Any], int, str]:
    """Map connected media onto the tokenizer arguments the encoder supports.

    Returns the tokenizer kwargs, how many media parts were actually attached so
    the system prompt's evidence rule can state the truth, and where in the clip
    a sampled video's frames came from — the encoder has no way to work that out
    from an unevenly thinned batch. `sample` is the same setting the chat formats
    sample stills with, but the encoder's own caps still apply on top of it:
    unlike an HTTP request, this runs in the same VRAM as the H3 model.
    """
    stills = [
        _optimizer_fit_image_tensor(item.value[:1])
        for item in items
        if item.media_type == "image" and isinstance(item.value, torch.Tensor) and item.value.ndim == 4
    ]
    videos = []
    soundtracks = []
    for item in items:
        if item.media_type != "video":
            continue
        try:
            frames, soundtrack, fps = _video_parts(item.value)
        except ValueError:
            continue
        # The frames are already decoded here, so the candidate set can be taken
        # by index instead of by seeking.
        videos.append((frames, float(fps or 24.0)))
        if soundtrack is not None:
            soundtracks.append(soundtrack)

    media: dict[str, Any] = {}
    attached = 0
    timeline = ""
    # The dedicated video channel replaces the image channel on the encoders
    # that have one, so it is only used when no reference image would be lost.
    if not stills and len(videos) == 1 and _tokenizer_accepts(clip, "video"):
        frames, fps = videos[0]
        wanted = min(OPTIMIZER_CLIP_MAX_VIDEO_FRAMES, _optimizer_video_sample_count(sample))
        picked, times = _sample_frames(frames, fps, wanted)
        media["video"] = picked[..., :3]
        # The frames are already thinned, so keep every one of them. This is a
        # positional hint for the encoder, not the truth about the spacing —
        # that is what `timeline` tells the model in words.
        media["fps"] = 1.0
        timeline = _optimizer_video_sample_detail(times, float(frames.shape[0]) / max(1e-6, float(fps or 24.0)))
        attached += 1
    else:
        for frames, fps in videos:
            sampled, times = _sample_frames(frames, fps, _optimizer_video_sample_count(sample))
            if len(videos) == 1:
                timeline = _optimizer_video_sample_detail(
                    times, float(frames.shape[0]) / max(1e-6, float(fps or 24.0)),
                )
            stills.extend(sampled[index:index + 1] for index in range(int(sampled.shape[0])))
        if stills:
            dropped = max(0, len(stills) - OPTIMIZER_CLIP_MAX_STILLS)
            if dropped:
                logging.warning(
                    "MiniMax H3 Easy: sending %d of %d stills to the optimizer text encoder.",
                    OPTIMIZER_CLIP_MAX_STILLS, len(stills),
                )
            stills = stills[:OPTIMIZER_CLIP_MAX_STILLS]
            channel = _optimizer_clip_still_media(clip, stills)
            media.update(channel)
            attached += len(stills) if channel else 0

    if _tokenizer_accepts(clip, "audio"):
        clips = [item.value for item in items if item.media_type == "audio" and isinstance(item.value, Mapping) and "waveform" in item.value]
        clips.extend(track for track in soundtracks if isinstance(track, Mapping) and "waveform" in track)
        if clips:
            # Every encoder with an audio channel takes a single clip.
            media["audio"] = clips[0]
            attached += 1
    return media, attached, timeline


def _optimizer_clip_tokens(clip, text: str, media: Mapping[str, Any] | None = None):
    extra = dict(media or {})
    try:
        return clip.tokenize(text, skip_template=False, min_length=1, thinking=False, **extra)
    except TypeError:
        # Older ComfyUI builds expose a narrower tokenize signature.
        try:
            return clip.tokenize(text, **extra)
        except TypeError:
            if extra:
                logging.warning("MiniMax H3 Easy: this text encoder rejected the attached media; optimizing from text only.")
            return clip.tokenize(text)


def _optimizer_clip_after_generate() -> None:
    """What the executor does after every node, for a `generate` that was not one.

    A Qwen3 encoder decodes through per-layer CUDA graphs that
    `comfy.model_prefetch` captures on the first decode step and replays for as
    long as the layer's weights sit in the same VRAM block. Nothing else is
    compared, so the *second* `generate()` on a loaded model replays graphs that
    write into the first call's KV cache — freed by then — and the scatter into
    it dies with a device-side assert that takes the whole process down.
    `execution.py` drops the graphs in the `finally` of each node; this pack
    calls `generate` several times per node (one describe pass per asset, then
    the final pass) and from the editor route, so it drops them itself after
    every call. Cheap when there is nothing to drop.
    """
    try:
        import comfy.model_prefetch
    except Exception:
        return
    cleanup = getattr(comfy.model_prefetch, "cleanup_prefetch_queues", None)
    if cleanup is None:
        return
    try:
        cleanup()
    except Exception as exc:
        logging.warning("MiniMax H3 Easy: could not drop the text encoder's decode graphs (%s).", exc)


def _optimizer_clip_generate(
    clip,
    system_prompt: str,
    user_prompt: str,
    max_length: int,
    media: Mapping[str, Any] | None = None,
    context: str = "",
) -> str:
    """Rewrite a prompt with the text encoder connected to `optimizer_clip`.

    This mirrors ComfyUI's built-in Generate Text node: tokenize, generate,
    decode. Only encoders whose model implements text generation (Gemma and
    similar LLM-backed encoders) support this; a plain CLIP raises instead of
    silently returning nothing. Sampling is disabled so re-running a workflow
    with an unchanged prompt returns the same text.
    """
    if clip is None:
        raise ValueError("Connect a text encoder to the optimizer CLIP input")
    if not hasattr(clip, "generate") or not hasattr(clip, "decode"):
        raise ValueError(
            "This ComfyUI build cannot generate text from a CLIP input. "
            "Update ComfyUI, or select an HTTP API format in the prompt optimization settings."
        )
    sections = [system_prompt]
    if context.strip():
        sections.append(f"=== CONNECTED MEDIA ===\n{context.strip()}")
    sections.append(f"=== USER PROMPT ===\n{user_prompt}")
    tokens = _optimizer_clip_tokens(clip, "\n\n".join(sections), media)
    length = min(PROMPT_OPTIMIZER_CLIP_LENGTH_LIMIT, max(PROMPT_OPTIMIZER_CLIP_MIN_LENGTH, int(max_length)))
    try:
        generated = clip.generate(
            tokens,
            do_sample=False,
            max_length=length,
            temperature=1.0,
            top_k=50,
            top_p=0.95,
            min_p=0.0,
            repetition_penalty=1.0,
            presence_penalty=0.0,
            seed=0,
        )
    except TypeError:
        generated = clip.generate(tokens, max_length=length)
    except (AttributeError, NotImplementedError) as exc:
        raise ValueError(
            "The connected text encoder cannot generate text. Use an LLM-backed encoder "
            f"such as Gemma, or select an HTTP API format instead ({type(exc).__name__}: {exc})."
        ) from exc
    finally:
        _optimizer_clip_after_generate()
    result = _strip_optimizer_output(clip.decode(generated))
    if not result:
        raise ValueError("The connected text encoder returned an empty prompt")
    return result


def _optimizer_media_label(item: _MediaInput, labels: Mapping[int, str] | None, ordinals: dict[str, int]) -> str:
    """Name a reference the way the prompt itself names it.

    Reference mode passes the resolved H3 tags, so a description can be tied to
    the exact `<Picture N>` the prompt mentions. Image mode has no tags, so the
    keyframe role is used instead, and anything unlabelled falls back to a
    per-type ordinal.
    """
    label = str((labels or {}).get(item.input_index) or "").strip()
    if label:
        return label
    ordinals[item.media_type] = ordinals.get(item.media_type, 0) + 1
    return f"{item.media_type} {ordinals[item.media_type]}"


def _optimizer_clip_descriptions(
    clip,
    items: list[_MediaInput],
    labels: Mapping[int, str] | None,
    max_length: int,
    sample: str = OPTIMIZER_VIDEO_SAMPLE_DEFAULT,
) -> tuple[str, int]:
    """Describe every connected media on its own, then return one text block.

    One pass per asset avoids each encoder's single-slot media limits: no
    stretching unrelated images into a shared batch, no video channel that
    shadows the reference images, and no audio clip lost because only one fits.
    The final optimization then runs on text alone.
    """
    lines = []
    ordinals: dict[str, int] = {}
    length = min(int(max_length), OPTIMIZER_CLIP_DESCRIBE_LENGTH)
    describable = [item for item in items if item.media_type in OPTIMIZER_CLIP_DESCRIBE_REQUESTS]
    if not describable:
        return "", 0
    started = time.perf_counter()
    _optimizer_log("describing %d connected media with the text encoder", len(describable))
    for index, item in enumerate(describable, start=1):
        request = OPTIMIZER_CLIP_DESCRIBE_REQUESTS[item.media_type]
        label = _optimizer_media_label(item, labels, ordinals)
        media, attached, timeline = _optimizer_clip_media(clip, [item], sample)
        if timeline:
            request = f"{request} {OPTIMIZER_CLIP_VIDEO_FRAMES_NOTE.format(detail=timeline)}"
        if not attached:
            # The encoder has no channel for this modality; saying nothing is
            # better than letting the prompt writer imagine the content.
            _optimizer_log("  %s (%d/%d): skipped, this encoder has no %s channel", label, index, len(describable), item.media_type)
            continue
        _optimizer_log("  %s (%d/%d): describing the %s...", label, index, len(describable), item.media_type)
        step = time.perf_counter()
        try:
            description = _optimizer_clip_generate(clip, OPTIMIZER_CLIP_DESCRIBE_SYSTEM, request, length, media)
        except ValueError as exc:
            logging.warning("MiniMax H3 Easy: could not describe %s for the prompt optimizer (%s).", label, exc)
            continue
        _optimizer_log("  %s (%d/%d): %.1fs, %d chars", label, index, len(describable), time.perf_counter() - step, len(description))
        lines.append(f"{label}: {description}")
    _optimizer_log("described %d of %d connected media in %.1fs", len(lines), len(describable), time.perf_counter() - started)
    return "\n".join(lines), len(lines)


_OPTIMIZER_CLIP_LOCK = threading.RLock()
_OPTIMIZER_CLIP_STATE: dict[str, Any] = {"path": None, "clip": None}
# Same reason as _OPTIMIZER_GGUF_BUSY: the unload button must not take the
# weights from under a run.
_OPTIMIZER_CLIP_BUSY = 0
# The request id of the editor-route run that is generating right now, so the
# cancel route can tell whether comfy's interrupt flag would stop *our* run.
_OPTIMIZER_CLIP_ACTIVE_REQUEST = ""


def _optimizer_clip_hold(delta: int) -> None:
    global _OPTIMIZER_CLIP_BUSY
    with _OPTIMIZER_CLIP_LOCK:
        _OPTIMIZER_CLIP_BUSY = max(0, _OPTIMIZER_CLIP_BUSY + delta)


def _optimizer_clip_set_active(request_id: str) -> None:
    global _OPTIMIZER_CLIP_ACTIVE_REQUEST
    with _OPTIMIZER_CLIP_LOCK:
        _OPTIMIZER_CLIP_ACTIVE_REQUEST = str(request_id or "")


def _optimizer_clip_interrupt(request_id: str) -> bool:
    """Stop the editor-route text encoder run `request_id` through comfy's own interrupt.

    Every op the encoder runs calls `throw_exception_if_processing_interrupted`,
    so this stops the generation at the next kernel — the progress-bar hook only
    hears from `ProgressBar` every 0.5 % of the budget, which at a few seconds a
    token is minutes. The flag is global, so it is only raised while no workflow
    is executing (the route refused to start next to one, but one may have been
    queued since) — a workflow resets it at its own start anyway.
    """
    with _OPTIMIZER_CLIP_LOCK:
        if not request_id or request_id != _OPTIMIZER_CLIP_ACTIVE_REQUEST:
            return False
    if _optimizer_clip_workflow_running():
        return False
    comfy.model_management.interrupt_current_processing(True)
    return True


def _optimizer_clip_catalog() -> list[str]:
    """The safetensors text encoders ComfyUI lists, by their loader names."""
    return sorted(
        name for name in _category_names(OPTIMIZER_CLIP_DIR)
        if name.lower().endswith(OPTIMIZER_CLIP_EXTENSIONS)
    )


def _optimizer_clip_release() -> None:
    with _OPTIMIZER_CLIP_LOCK:
        clip = _OPTIMIZER_CLIP_STATE.get("clip")
        _OPTIMIZER_CLIP_STATE["clip"] = None
        _OPTIMIZER_CLIP_STATE["path"] = None
    if clip is None:
        return
    try:
        # Dropping the reference alone leaves the weights on the GPU until
        # comfy next collects its loaded-model list.
        comfy.model_management.unload_model_and_clones(clip.patcher)
        del clip
        comfy.model_management.soft_empty_cache()
    except Exception as exc:
        logging.warning("MiniMax H3 Easy: could not unload the optimizer text encoder cleanly (%s).", exc)


def _optimizer_clip_unload_now() -> str:
    """`_optimizer_gguf_unload_now` for this backend: `busy`, `idle` or `unloaded`."""
    with _OPTIMIZER_CLIP_LOCK:
        if _OPTIMIZER_CLIP_BUSY > 0:
            return "busy"
        if _OPTIMIZER_CLIP_STATE.get("clip") is None:
            return "idle"
        _optimizer_clip_release()
    return "unloaded"


def _optimizer_clip_model(settings: Mapping[str, Any]):
    """Load (or reuse) the configured text encoder through comfy's own loader."""
    requested = str(settings.get("clip_model") or "").strip()
    if not requested:
        raise ValueError("Select a text encoder in the prompt optimization settings")
    path = folder_paths.get_full_path(OPTIMIZER_CLIP_DIR, requested)
    if not path:
        raise ValueError(f"Text encoder not found in models/{OPTIMIZER_CLIP_DIR}: {requested}")
    with _OPTIMIZER_CLIP_LOCK:
        if _OPTIMIZER_CLIP_STATE.get("clip") is not None and _OPTIMIZER_CLIP_STATE.get("path") == path:
            return _OPTIMIZER_CLIP_STATE["clip"]
    _optimizer_clip_release()

    import comfy.sd

    _optimizer_log("loading text encoder %s...", requested)
    started = time.perf_counter()
    # No clip type: the generic wrapper of each family is the one that generates.
    # A type would select an image model's conditioning variant of it instead —
    # which is also why this is not `_load_text_encoder`, whose "minimax" type is
    # what H3 conditions on.
    clip = comfy.sd.load_clip(
        ckpt_paths=[path], embedding_directory=folder_paths.get_folder_paths("embeddings"),
    )
    # Every comfy encoder wrapper has a `generate`; what a CLIP or T5 lacks is
    # the language model underneath for it to forward to.
    wrapper = clip.cond_stage_model
    inner = getattr(wrapper, str(getattr(wrapper, "clip", "")), wrapper)
    # A wrapper built some other way is left to fail in `generate` itself.
    transformer = getattr(inner, "transformer", None)
    if transformer is not None and not callable(getattr(transformer, "generate", None)):
        del clip, wrapper, inner, transformer
        raise ValueError(
            f"{requested} is a text encoder ComfyUI cannot generate text with. "
            "Pick an LLM-based one (Qwen3-VL, Qwen3.5, Gemma)."
        )
    _optimizer_log("text encoder loaded in %.1fs", time.perf_counter() - started)
    with _OPTIMIZER_CLIP_LOCK:
        _OPTIMIZER_CLIP_STATE["clip"] = clip
        _OPTIMIZER_CLIP_STATE["path"] = path
    return clip


def _optimizer_clip_part_tensors(parts: Sequence[Mapping[str, Any]]) -> list[Any]:
    """The request's image parts as the `[1, H, W, 3]` tensors comfy tokenizes.

    Going back through the encoded parts rather than around them keeps one media
    pipeline for the editor route: the sampling, the tags and the skip report
    are already decided by the time a backend is chosen.
    """
    import numpy
    from PIL import Image

    tensors = []
    for part in parts:
        url = str((part.get("image_url") or {}).get("url") or "")
        if not url.startswith("data:") or "," not in url:
            continue
        try:
            image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
        except Exception as exc:
            logging.warning("MiniMax H3 Easy: could not decode a connected image for the text encoder (%s).", exc)
            continue
        # Normally a no-op: `_optimizer_media_items` already shrank the file.
        size = _optimizer_image_fit(image.width, image.height)
        if size is not None:
            image = image.resize(size)
        tensors.append(torch.from_numpy(numpy.asarray(image).astype(numpy.float32) / 255.0).unsqueeze(0))
    return tensors


def _optimizer_clip_workflow_running() -> bool:
    try:
        from server import PromptServer

        queue = getattr(getattr(PromptServer, "instance", None), "prompt_queue", None)
        return bool(getattr(queue, "currently_running", None))
    except Exception:
        return False


@contextlib.contextmanager
def _optimizer_clip_cancel_hook(should_stop):
    """Make comfy's token loop stoppable from the editor.

    `generate` takes no callback, but it ticks a `ProgressBar`, and a progress
    bar calls the global hook. The server's hook is swapped for one that polls
    the cancel registry — on this thread only, so a workflow queued meanwhile
    keeps its progress. The server's own hook is not called for this run: it
    reports to whichever node executed last.
    """
    if should_stop is None:
        yield
        return
    import comfy.utils

    original = comfy.utils.PROGRESS_BAR_HOOK
    owner = threading.get_ident()

    def hook(value, total, preview=None, **kwargs):
        if threading.get_ident() != owner:
            return original(value, total, preview, **kwargs) if original is not None else None
        if should_stop():
            raise _OptimizerCancelled("Prompt optimization was cancelled")
        return None

    comfy.utils.PROGRESS_BAR_HOOK = hook
    try:
        yield
    finally:
        if comfy.utils.PROGRESS_BAR_HOOK is hook:
            comfy.utils.PROGRESS_BAR_HOOK = original


def _optimizer_clip_part_descriptions(
    clip,
    media_items: Sequence[Mapping[str, Any]],
    max_length: int,
    should_stop=None,
) -> tuple[str, int]:
    """`_optimizer_clip_descriptions` for the editor route, where media are files.

    Same one-pass-per-asset shape and the same labels, but the assets arrive as
    the request parts `_optimizer_media_items` built, so a video is the stills
    it was already sampled into and says so with their timestamps.
    """
    describable = [item for item in media_items if str(item.get("type")) in OPTIMIZER_CLIP_DESCRIBE_REQUESTS]
    if not describable:
        return "", 0
    lines = []
    length = min(int(max_length), OPTIMIZER_CLIP_DESCRIBE_LENGTH)
    started = time.perf_counter()
    _optimizer_log("describing %d connected media with the text encoder", len(describable))
    for index, item in enumerate(describable, start=1):
        if should_stop is not None and should_stop():
            raise _OptimizerCancelled("Prompt optimization was cancelled")
        media_type = str(item.get("type"))
        label = str(item.get("tag") or f"{media_type} {index}")
        stills = _optimizer_clip_part_tensors(item.get("parts") or [])[:OPTIMIZER_CLIP_MAX_STILLS]
        media = _optimizer_clip_still_media(clip, stills)
        if not media:
            # Saying nothing is better than letting the prompt writer imagine
            # the content.
            _optimizer_log("  %s (%d/%d): skipped, nothing of this %s can be shown to the encoder", label, index, len(describable), media_type)
            continue
        request = (
            OPTIMIZER_VIDEO_STILLS_REQUEST.format(
                count=len(stills),
                detail=_optimizer_video_sample_detail(item.get("times") or [], float(item.get("duration") or 0.0)),
            )
            if item.get("sampled") else OPTIMIZER_CLIP_DESCRIBE_REQUESTS[media_type]
        )
        _optimizer_log("  %s (%d/%d): describing the %s...", label, index, len(describable), media_type)
        step = time.perf_counter()
        try:
            description = _optimizer_clip_generate(clip, OPTIMIZER_CLIP_DESCRIBE_SYSTEM, request, length, media)
        except ValueError as exc:
            logging.warning("MiniMax H3 Easy: could not describe %s for the prompt optimizer (%s).", label, exc)
            continue
        _optimizer_log("  %s (%d/%d): %.1fs, %d chars", label, index, len(describable), time.perf_counter() - step, len(description))
        lines.append(f"{label}: {description}")
    _optimizer_log("described %d of %d connected media in %.1fs", len(lines), len(describable), time.perf_counter() - started)
    return "\n".join(lines), len(lines)


def _optimizer_clip_json(
    settings: Mapping[str, Any],
    scene_guide: str,
    mode: str,
    seconds: float,
    counts: Mapping[str, int],
    user_prompt: str,
    media_items: Sequence[Mapping[str, Any]],
    should_stop=None,
    request_id: str = "",
) -> str:
    """Optimize from the editor with the `clip_model` text encoder.

    The execution-time path (`MiniMaxH3Easy._clip_prompt_transform`) and this one
    share everything after the model: per-asset descriptions, then a text-only
    final pass through `_optimizer_clip_generate`.
    """
    # comfy's model management has no lock of its own: loading a model from
    # this thread while the executor is moving its own would race over the
    # same VRAM bookkeeping.
    if _optimizer_clip_workflow_running():
        raise ValueError("ComfyUI is running a workflow. Optimize again when it has finished.")
    # The Cancel button sets this flag even when nothing is running, and it then
    # stays up until the next workflow resets it — or until our first kernel
    # trips over it. Nothing is running (checked above), so it is stale.
    comfy.model_management.interrupt_current_processing(False)
    started = time.perf_counter()
    max_length = int(settings.get("local_max_length") or PROMPT_OPTIMIZER_CLIP_MAX_LENGTH)
    _optimizer_clip_set_active(request_id)
    try:
        # The executor runs nodes under inference_mode, and a model loaded under
        # one mode is not usable under the other, so both callers use it.
        with torch.inference_mode():
            clip = _optimizer_clip_model(settings)
            _optimizer_log(
                "optimizing the prompt with text encoder %s (mode=%s, guide=%s, media=%d)",
                str(settings.get("clip_model") or ""), mode, scene_guide, len(media_items),
            )
            with _optimizer_clip_cancel_hook(should_stop):
                described, count = _optimizer_clip_part_descriptions(clip, media_items, max_length, should_stop)
                system = _optimizer_system_prompt(scene_guide, mode, float(seconds), counts, 0, count)
                _optimizer_log("writing the final prompt (guide=%d chars, descriptions=%d)...", len(system), count)
                text = _optimizer_clip_generate(clip, system, user_prompt, max_length, None, described)
    except comfy.model_management.InterruptProcessingException as exc:
        # A BaseException, so the route's `except Exception` never sees it. Our
        # own stop button raises it through `_optimizer_clip_interrupt`; anything
        # else is ComfyUI's Cancel button pressed during the run.
        _optimizer_clip_release()
        if should_stop is not None and should_stop():
            raise _OptimizerCancelled("Prompt optimization was cancelled") from exc
        raise ValueError("ComfyUI's interrupt stopped the text encoder. Press ✦ again.") from exc
    except _OptimizerCancelled:
        # Stopping hands the VRAM back, like the GGUF format.
        _optimizer_clip_release()
        raise
    finally:
        _optimizer_clip_set_active("")
        if bool(settings.get("clip_unload_after")):
            _optimizer_clip_release()
    _optimizer_log("prompt optimization finished in %.1fs (%d chars)", time.perf_counter() - started, len(text))
    return text


def _optimizer_gguf_roots() -> list[str]:
    roots = []
    for name in OPTIMIZER_GGUF_DIRS:
        for path in _category_paths(name):
            if path and path not in roots:
                roots.append(path)
    return roots


def _is_mmproj_name(name: str) -> bool:
    return "mmproj" in os.path.basename(str(name or "")).lower()


def _optimizer_gguf_catalog() -> tuple[dict[str, str], dict[str, str]]:
    """Every .gguf under the text encoder / LLM folders, keyed by relative path.

    Deliberately the same folders ComfyUI-QwenVL-F scans, so a model installed
    for one is offered by the other. Vision projectors are split out by name.
    """
    models: dict[str, str] = {}
    projectors: dict[str, str] = {}
    for root in _optimizer_gguf_roots():
        for directory, _dirs, filenames in os.walk(root):
            for filename in filenames:
                if not filename.lower().endswith(".gguf"):
                    continue
                full = os.path.join(directory, filename)
                key = os.path.relpath(full, root).replace(os.sep, "/")
                target = projectors if _is_mmproj_name(filename) else models
                target.setdefault(key, full)
    return models, projectors


def _optimizer_gguf_lookup(catalog: Mapping[str, str], name: str) -> str:
    wanted = str(name or "").strip().replace("\\", "/")
    if not wanted:
        return ""
    if wanted in catalog:
        return catalog[wanted]
    lowered = wanted.lower()
    for key, path in catalog.items():
        if key.lower() == lowered or os.path.basename(key).lower() == lowered:
            return path
    return ""


def _optimizer_gguf_mmproj_path(model_path: str, requested: str, projectors: Mapping[str, str]) -> str:
    choice = str(requested or OPTIMIZER_GGUF_MMPROJ_AUTO).strip()
    if choice.lower() == OPTIMIZER_GGUF_MMPROJ_NONE:
        return ""
    if choice and choice.lower() != OPTIMIZER_GGUF_MMPROJ_AUTO:
        path = _optimizer_gguf_lookup(projectors, choice)
        if not path:
            raise ValueError(f"Vision projector not found: {choice}")
        return path
    # Auto: the first mmproj sitting next to the model.
    directory = os.path.dirname(model_path)
    for filename in sorted(os.listdir(directory) if os.path.isdir(directory) else []):
        if filename.lower().endswith(".gguf") and _is_mmproj_name(filename):
            return os.path.join(directory, filename)
    return ""


def _is_gemma_gguf_name(model_name: str) -> bool:
    return "gemma" in os.path.basename(str(model_name or "")).lower()


# Qwen3.5 and later pre-open `<think>` in the assistant turn unless the template
# is told `enable_thinking=false`. The Qwen3-VL handler's template has no such
# switch, so a 3.5 model rendered through it simply thinks - through the whole
# answer budget - which is how "qwen3.5" matching "qwen3" cost 8192 tokens of
# reasoning and no prompt. The dot is required: "qwen3-8b" is Qwen3.
# Prism ML's Ternary Bonsai models (`Ternary-Bonsai-2-27B-Q2_0.gguf`) are
# ternary quantizations of Qwen3.6 (the unnumbered Bonsai) and Qwen3.8 (Bonsai
# 2 / 2.5), all of them in this family, and their file names never say "qwen",
# so they fell through to the LLaVA handler and the thought leaked whole.
_OPTIMIZER_QWEN35_NAME_RE = re.compile(r"qwen3\.[5-9]|bonsai")


def _optimizer_gguf_handler_candidates(model_name: str) -> tuple[str, ...]:
    lowered = os.path.basename(model_name).lower().replace("_", "-")
    if "gemma" in lowered:
        return ("Gemma4ChatHandler", "Gemma3ChatHandler")
    if _OPTIMIZER_QWEN35_NAME_RE.search(lowered):
        return ("Qwen35ChatHandler", "Qwen3VLChatHandler", "Qwen25VLChatHandler")
    if "qwen3" in lowered:
        return ("Qwen3VLChatHandler", "Qwen25VLChatHandler")
    if "qwen" in lowered:
        return ("Qwen25VLChatHandler", "Qwen3VLChatHandler")
    if "minicpm" in lowered:
        return ("MiniCPMv26ChatHandler", "Llava15ChatHandler")
    return ("Llava16ChatHandler", "Llava15ChatHandler")


def _optimizer_gguf_handler_modules() -> list[Any]:
    """Where the installed llama-cpp-python keeps its vision chat handlers.

    0.4.x moved them to `llama_multimodal` and only re-exports them from
    `llama_chat_format`; older builds have them in `llama_chat_format` alone.
    """
    modules: list[Any] = []
    try:
        from llama_cpp import llama_multimodal

        modules.append(llama_multimodal)
    except Exception:
        pass
    from llama_cpp import llama_chat_format

    modules.append(llama_chat_format)
    return modules


def _optimizer_gguf_chat_handler(model_name: str, mmproj_path: str):
    """Pick the llama_cpp vision handler that matches the model family.

    Handler classes differ between llama-cpp-python builds and forks, so the
    candidates are tried in order and a missing one is simply skipped.

    A vision handler renders its *own* chat template, so nothing sent with the
    request (`chat_template_kwargs`, `/no_think`) can switch reasoning off on
    that path - only a constructor argument can. Whichever switch the class
    declares (`enable_thinking` on the 0.4.x handlers, `force_reasoning` on the
    older Qwen ones) is passed as False; a class that declares neither has no
    switch, and the describe pass then lives on its token headroom.
    """
    modules = _optimizer_gguf_handler_modules()
    for name in (*_optimizer_gguf_handler_candidates(model_name), "Llava15ChatHandler"):
        handler = next((getattr(module, name) for module in modules if getattr(module, name, None) is not None), None)
        if handler is None:
            continue
        try:
            params = inspect.signature(handler.__init__).parameters
        except (TypeError, ValueError):
            params = {}
        switches = {key: False for key in ("enable_thinking", "force_reasoning") if key in params}
        # `mmproj_path` is the 0.4.x name, `clip_model_path` the older one (still
        # accepted as an alias, with a deprecation line on stderr).
        attempts: list[dict[str, Any]] = [
            {"mmproj_path": mmproj_path, "verbose": False, **switches},
            {"clip_model_path": mmproj_path, "verbose": False, **switches},
        ]
        if switches:
            attempts.append({"clip_model_path": mmproj_path, "verbose": False})
        for kwargs in attempts:
            try:
                instance = handler(**kwargs)
            except TypeError:
                continue
            except Exception as exc:
                logging.warning("MiniMax H3 Easy: %s could not load the vision projector (%s).", name, exc)
                break
            used = [key for key in switches if key in kwargs]
            _optimizer_log(
                "vision chat handler %s (%s)",
                name, f"{used[0]}=False" if used else "no thinking switch in this build",
            )
            return instance
    return None


def _optimizer_gguf_template(llm) -> str:
    metadata = getattr(llm, "metadata", None)
    if not isinstance(metadata, Mapping):
        return ""
    return str(metadata.get("tokenizer.chat_template") or "")


def _optimizer_gguf_token_text(llm, token_id: Any) -> str:
    """The text of one special token, the way the chat template spells it."""
    try:
        token = int(token_id)
    except (TypeError, ValueError):
        return ""
    if token < 0:
        return ""
    getter = getattr(getattr(llm, "_model", None), "token_get_text", None)
    if callable(getter):
        try:
            return str(getter(token) or "")
        except Exception:
            pass
    # `special=False` renders a special token as nothing, so ask for it.
    for kwargs in ({"special": True}, {}):
        try:
            return llm.detokenize([token], **kwargs).decode("utf-8", errors="ignore")
        except Exception:
            continue
    return ""


def _optimizer_gguf_text_handler(llm):
    """A chat handler over the model's own template, with reasoning switched off.

    `create_chat_completion` renders the GGUF's `tokenizer.chat_template` through
    llama-cpp's `Jinja2ChatFormatter`, but on 0.4.x there is no argument that
    reaches the template with `enable_thinking=false`: the signature is fixed,
    `chat_template_kwargs` raises `TypeError`, and the retry without it left the
    switch off the wire entirely. So the same formatter is built here over the
    same template with `OPTIMIZER_GGUF_TEMPLATE_PREFIX` in front, which is a
    renderer-independent way to set the variables. It is the text-only route;
    turns that carry media still need the vision handler.
    """
    template = _optimizer_gguf_template(llm)
    if not template.strip():
        return None
    try:
        from llama_cpp import llama_chat_format

        formatter_cls = llama_chat_format.Jinja2ChatFormatter
        try:
            params = inspect.signature(formatter_cls.__init__).parameters
        except (TypeError, ValueError):
            params = {}
        eos_id = int(llm.token_eos())
        bos_id = int(llm.token_bos())
        kwargs: dict[str, Any] = {
            "template": OPTIMIZER_GGUF_TEMPLATE_PREFIX + template,
            "eos_token": _optimizer_gguf_token_text(llm, eos_id),
            "bos_token": _optimizer_gguf_token_text(llm, bos_id),
        }
        ids: dict[str, int] = {}
        for key, getter_name in (
            ("eot_token", "token_eot"), ("sep_token", "token_sep"), ("nl_token", "token_nl"), ("pad_token", "token_pad"),
        ):
            getter = getattr(llm, getter_name, None)
            if callable(getter):
                try:
                    ids[key] = int(getter())
                except Exception:
                    continue
        if "stop_token_ids" in params:
            stop_ids = [token for token in (eos_id, ids.get("eot_token", -1)) if token >= 0]
            if stop_ids:
                kwargs["stop_token_ids"] = stop_ids
        if "special_tokens_map" in params:
            special = {key: _optimizer_gguf_token_text(llm, token) for key, token in ids.items() if token >= 0}
            kwargs["special_tokens_map"] = {key: text for key, text in special.items() if text}
        return formatter_cls(**kwargs).to_chat_handler()
    except Exception as exc:
        logging.warning(
            "MiniMax H3 Easy: could not build the GGUF chat template with reasoning off (%s); "
            "falling back to llama-cpp's own rendering.", exc,
        )
        return None


def _optimizer_gguf_accepts_template_kwargs(llm) -> bool:
    """Whether this build's `create_chat_completion` takes `chat_template_kwargs`.

    Some 0.3.x forks do; 0.4.x does not (fixed signature, no `**kwargs`).
    Unknown means "send it and let the TypeError fallback decide".
    """
    try:
        return "chat_template_kwargs" in inspect.signature(llm.create_chat_completion).parameters
    except (TypeError, ValueError):
        return True


def _optimizer_gguf_request_has_media(request: Mapping[str, Any]) -> bool:
    for message in request.get("messages") or []:
        content = message.get("content") if isinstance(message, Mapping) else None
        if isinstance(content, list) and any(
            isinstance(part, Mapping) and str(part.get("type") or "text") != "text" for part in content
        ):
            return True
    return False


def _optimizer_api_request(url: str, headers: Mapping[str, str], payload: Any = None, method: str = "GET") -> Any:
    response = _optimizer_http_request(
        method,
        url,
        PROMPT_OPTIMIZER_UNLOAD_TIMEOUT_SECONDS,
        json=payload if payload is not None else None,
        headers=dict(headers),
    )
    # `raise_for_status` rather than a status check, because the one caller that
    # cares about the code (`_optimizer_unload_each`, for a 404) reads it off the
    # exception, and the two probes only ever ask whether this raised at all.
    response.raise_for_status()
    body = response.text or ""
    return json.loads(body) if body.strip() else {}


def _optimizer_lmstudio_instances(root: str, headers: Mapping[str, str]) -> list[tuple[str, str]] | None:
    """`(model key, instance id)` for everything the server has resident.

    None means the question could not be asked — an older LM Studio, a llama.cpp
    server, a cloud endpoint. The caller then tries the unload blind rather than
    giving up, because the error from that call is the informative one.
    """
    try:
        data = _optimizer_api_request(f"{root}/api/v1/models", headers)
    except Exception:
        return None
    models = data.get("models") if isinstance(data, Mapping) else None
    if not isinstance(models, list):
        return None
    loaded: list[tuple[str, str]] = []
    for entry in models:
        if not isinstance(entry, Mapping):
            continue
        key = str(entry.get("key") or entry.get("id") or "")
        for instance in entry.get("loaded_instances") or []:
            if isinstance(instance, Mapping) and instance.get("id"):
                loaded.append((key, str(instance["id"])))
    return loaded


def _optimizer_ollama_running(root: str, headers: Mapping[str, str]) -> list[str] | None:
    """The model names Ollama currently has in memory, or None if that is not it.

    `/api/ps` is Ollama's and `/api/v1/models` is LM Studio's; neither server has
    the other's route, so which one answers *is* the detection. Both are plain
    reads, so probing costs nothing but a local round trip.
    """
    try:
        data = _optimizer_api_request(f"{root}/api/ps", headers)
    except Exception:
        return None
    models = data.get("models") if isinstance(data, Mapping) else None
    if not isinstance(models, list):
        return None
    return [
        str(entry.get("model") or entry.get("name"))
        for entry in models
        if isinstance(entry, Mapping) and (entry.get("model") or entry.get("name"))
    ]


def _same_optimizer_model(configured: str, name: str) -> bool:
    """Whether a resident model is the configured one.

    The tag is optional on both sides: Ollama reports `llama3.2:latest` for what
    the settings call `llama3.2`, and LM Studio gives a second instance of a
    model the id `key:2`.
    """
    left = configured.strip().lower()
    right = str(name).strip().lower()
    if not left or not right:
        return False
    return left == right or right.startswith(f"{left}:") or left.startswith(f"{right}:")


def _optimizer_not_loaded(model: str, resident: Sequence[str]) -> tuple[int, str]:
    listed = ", ".join(sorted({str(name) for name in resident if name}))
    return 0, f"{model} is not loaded" + (f" (loaded: {listed})" if listed else "")


def _optimizer_unload_each(root: str, headers: Mapping[str, str], targets: Sequence[str], build) -> int:
    unloaded = 0
    for target in targets:
        url, payload = build(target)
        try:
            _optimizer_api_request(url, headers, payload, method="POST")
        except requests.HTTPError as exc:
            # The server listed this model moments ago, so a 404 now means it is
            # already gone — which is the wanted end state either way.
            status_code = exc.response.status_code if exc.response is not None else 0
            if status_code == 404:
                continue
            detail = exc.response.text if exc.response is not None else str(exc)
            raise RuntimeError(f"Unload failed ({status_code or 'unknown'}): {detail[:500]}") from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Request failed: {exc}") from exc
        _optimizer_log("unloaded %s from %s", target, root)
        unloaded += 1
    return unloaded


def _optimizer_remote_unload(settings: Mapping[str, Any]) -> tuple[int, str]:
    """Unload the configured model from whichever local server is behind the URL.

    Only local servers have anything to free, and the two that people actually
    run this against say so in their own way: LM Studio through
    `/api/v1/models/unload`, Ollama by asking for a generation with
    `keep_alive: 0`. Which is which is answered by the listing probes rather than
    by a setting — the two backends are the same OpenAI-compatible endpoint for
    every other purpose, and making the user declare the vendor for one button is
    not worth a sixth API format.
    """
    model = str(settings.get("model") or "").strip()
    root = _optimizer_server_root(str(settings.get("api_url") or ""))
    api_key = str(settings.get("api_key") or "")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if not model:
        raise ValueError("Set the model in the prompt optimization settings first")
    # The probes swallow every error to tell the servers apart, so a refused
    # destination would otherwise come out as "no unload endpoint".
    problem = _optimizer_destination_problem(root, settings)
    if problem:
        raise ValueError(problem)

    instances = _optimizer_lmstudio_instances(root, headers)
    if instances is not None:
        targets = [
            instance for key, instance in instances
            if _same_optimizer_model(model, instance) or _same_optimizer_model(model, key)
        ]
        if not targets:
            return _optimizer_not_loaded(model, [instance for _, instance in instances])
        return _optimizer_unload_each(
            root, headers, targets,
            lambda instance: (f"{root}/api/v1/models/unload", {"instance_id": instance}),
        ), ""

    running = _optimizer_ollama_running(root, headers)
    if running is not None:
        targets = [name for name in running if _same_optimizer_model(model, name)]
        if not targets:
            return _optimizer_not_loaded(model, running)
        # An empty prompt with keep_alive 0 is how Ollama is told to drop a
        # model; there is no dedicated route for it.
        return _optimizer_unload_each(
            root, headers, targets,
            lambda name: (f"{root}/api/generate", {"model": name, "keep_alive": 0}),
        ), ""

    raise RuntimeError(
        "This server has no unload endpoint. Freeing a model is LM Studio's "
        "(/api/v1/models/unload) or Ollama's (keep_alive 0); neither answered at "
        f"{root}, and plain OpenAI-compatible servers have nothing of the kind."
    )


def _optimizer_auto_remote_unload(api_url: str, api_key: str, model: str, api_format: str) -> None:
    """Free the server-side model after an optimization, best effort.

    `remote_unload_after` is the counterpart of `gguf_unload_after` for the two
    OpenAI-shaped formats: the same work the editor's `⏏` does, decided by the
    same probing rather than by a declared vendor, so one setting covers LM
    Studio and Ollama alike instead of an API format per server.

    Nothing here may fail the optimization — the answer is already in hand by
    the time this runs, and "this endpoint has no unload route" is the normal
    reply from a cloud server, not an error the user did anything about.
    """
    if str(api_format or "").strip().lower() not in OPTIMIZER_REMOTE_UNLOAD_FORMATS:
        return
    try:
        count, _ = _optimizer_remote_unload({"api_url": api_url, "api_key": api_key, "model": model})
    except Exception as exc:
        _optimizer_log("automatic unload skipped: %s", exc)
        return
    if count:
        _optimizer_log("model unloaded after optimization")


_OPTIMIZER_GGUF_LOCK = threading.RLock()
_OPTIMIZER_GGUF_STATE: dict[str, Any] = {
    "signature": None, "llm": None, "vision": False, "text_handler": None, "template_kwargs": True,
}
# How many runs are inside the local backend right now. The unload button can
# arrive from the editor at any moment, and closing a `Llama` that a worker
# thread is still generating with takes llama-cpp down with it.
_OPTIMIZER_GGUF_BUSY = 0


def _optimizer_gguf_hold(delta: int) -> None:
    global _OPTIMIZER_GGUF_BUSY
    with _OPTIMIZER_GGUF_LOCK:
        _OPTIMIZER_GGUF_BUSY = max(0, _OPTIMIZER_GGUF_BUSY + delta)


def _optimizer_gguf_release() -> None:
    with _OPTIMIZER_GGUF_LOCK:
        llm = _OPTIMIZER_GGUF_STATE.get("llm")
        _OPTIMIZER_GGUF_STATE["llm"] = None
        _OPTIMIZER_GGUF_STATE["signature"] = None
        _OPTIMIZER_GGUF_STATE["vision"] = False
        _OPTIMIZER_GGUF_STATE["text_handler"] = None
        _OPTIMIZER_GGUF_STATE["template_kwargs"] = True
    if llm is not None:
        try:
            llm.close()
        except Exception:
            pass
        del llm
        try:
            comfy.model_management.soft_empty_cache()
        except Exception:
            pass


def _optimizer_gguf_unload_now() -> str:
    """Free the cached model on request. Returns `busy`, `idle` or `unloaded`.

    The whole decision happens under the lock, `llm.close()` included: checking
    and then releasing would leave a window for a run to start in between and
    have its model closed underneath it. `_optimizer_gguf_hold` takes the same
    lock, so a run that starts here simply waits and then loads its own.
    """
    with _OPTIMIZER_GGUF_LOCK:
        if _OPTIMIZER_GGUF_BUSY > 0:
            return "busy"
        if _OPTIMIZER_GGUF_STATE.get("llm") is None:
            return "idle"
        _optimizer_gguf_release()
    return "unloaded"


def _optimizer_gguf_model(settings: Mapping[str, Any], want_vision: bool):
    """Load (or reuse) the configured GGUF through llama-cpp-python."""
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise ValueError(
            "llama-cpp-python is not installed. Install it in ComfyUI's Python environment "
            "to use the GGUF prompt optimizer."
        ) from exc

    models, projectors = _optimizer_gguf_catalog()
    requested = str(settings.get("gguf_model") or "").strip()
    if not requested:
        raise ValueError("Select a GGUF model in the prompt optimization settings")
    model_path = _optimizer_gguf_lookup(models, requested)
    if not model_path:
        roots = "\n".join(f"  - {path}" for path in _optimizer_gguf_roots()) or "  - (no model folder found)"
        raise ValueError(f"GGUF model not found: {requested}\nSearched:\n{roots}")
    mmproj_path = _optimizer_gguf_mmproj_path(model_path, settings.get("gguf_mmproj"), projectors) if want_vision else ""
    context = int(settings.get("gguf_context") or OPTIMIZER_GGUF_CONTEXT)
    gpu_layers = int(settings.get("gguf_gpu_layers", OPTIMIZER_GGUF_GPU_LAYERS))
    signature = (model_path, mmproj_path, context, gpu_layers)

    with _OPTIMIZER_GGUF_LOCK:
        if _OPTIMIZER_GGUF_STATE.get("llm") is not None and _OPTIMIZER_GGUF_STATE.get("signature") == signature:
            # The cached flag matters: a projector that failed to load leaves a
            # text-only model behind even though one was requested.
            return _OPTIMIZER_GGUF_STATE["llm"], bool(_OPTIMIZER_GGUF_STATE.get("vision"))
    _optimizer_gguf_release()

    handler = _optimizer_gguf_chat_handler(requested, mmproj_path) if mmproj_path else None
    kwargs: dict[str, Any] = {
        "model_path": model_path,
        "n_ctx": context,
        "n_gpu_layers": gpu_layers,
        "verbose": False,
    }
    if handler is not None:
        kwargs["chat_handler"] = handler
    _optimizer_log(
        "loading GGUF prompt optimizer %s (ctx=%d, gpu_layers=%d, vision=%s)...",
        os.path.basename(model_path), context, gpu_layers, bool(handler),
    )
    started = time.perf_counter()
    llm = Llama(**kwargs)
    text_handler = _optimizer_gguf_text_handler(llm)
    template_kwargs = _optimizer_gguf_accepts_template_kwargs(llm)
    _optimizer_log(
        "GGUF loaded in %.1fs (%s)",
        time.perf_counter() - started,
        "reasoning switched off in the model's chat template" if text_handler is not None
        else "no chat template in this file, so reasoning cannot be switched off from here",
    )
    with _OPTIMIZER_GGUF_LOCK:
        _OPTIMIZER_GGUF_STATE["llm"] = llm
        _OPTIMIZER_GGUF_STATE["signature"] = signature
        _OPTIMIZER_GGUF_STATE["vision"] = handler is not None
        _OPTIMIZER_GGUF_STATE["text_handler"] = text_handler
        _OPTIMIZER_GGUF_STATE["template_kwargs"] = template_kwargs
    return llm, handler is not None


def _optimizer_gguf_call(llm, request: Mapping[str, Any], **extra):
    """Call llama-cpp with the thinking switch on whichever path can carry it.

    A turn without media is rendered by `_optimizer_gguf_text_handler` - the
    model's own template with the switch set inside it - so it never depends on
    what `create_chat_completion` accepts. A turn with media has to go through
    the vision handler installed on the model, which renders its own template
    and was constructed with the switch when its class has one.

    `chat_template_kwargs` is sent only where the signature declares it; a
    build that takes it through `**kwargs` is caught by the `TypeError` retry.
    """
    request = dict(request)
    with _OPTIMIZER_GGUF_LOCK:
        cached = _OPTIMIZER_GGUF_STATE.get("llm") is llm
        text_handler = _OPTIMIZER_GGUF_STATE.get("text_handler") if cached else None
        template_kwargs = bool(_OPTIMIZER_GGUF_STATE.get("template_kwargs", True)) if cached else True
    if not template_kwargs:
        request.pop("chat_template_kwargs", None)
    if text_handler is not None and not _optimizer_gguf_request_has_media(request):
        return text_handler(llama=llm, **request, **extra)
    try:
        return llm.create_chat_completion(**request, **extra)
    except TypeError:
        if "chat_template_kwargs" not in request:
            raise
        _optimizer_log("this llama-cpp build does not accept chat_template_kwargs; retrying without it")
        fallback = {key: value for key, value in request.items() if key != "chat_template_kwargs"}
        return llm.create_chat_completion(**fallback, **extra)


def _optimizer_gguf_stream(llm, request: dict[str, Any], should_stop) -> str:
    """Generate token by token so a cancel lands within one token.

    llama-cpp's `stopping_criteria` exists on `create_completion` but not on
    `create_chat_completion`, so the chat API can only be interrupted by walking
    its stream and closing it. Prompt evaluation still runs to completion before
    the first token arrives; nothing in llama-cpp interrupts that.
    """
    pieces: list[str] = []
    tokens = 0
    started = time.perf_counter()
    stream = _optimizer_gguf_call(llm, request, stream=True)
    try:
        for chunk in stream:
            choice = ((chunk.get("choices") or [{}])[0]) if isinstance(chunk, Mapping) else {}
            delta = choice.get("delta") if isinstance(choice.get("delta"), Mapping) else choice.get("message")
            piece = (delta or {}).get("content") if isinstance(delta, Mapping) else None
            if piece:
                pieces.append(str(piece))
                tokens += 1
            if should_stop():
                raise _OptimizerCancelled("Prompt optimization was cancelled")
    finally:
        # Closing the generator unwinds llama-cpp's own sampling loop, which is
        # what actually frees the GPU when the user stops early.
        try:
            stream.close()
        except Exception:
            pass
    elapsed = time.perf_counter() - started
    _optimizer_log("generated %d tokens in %.1fs (%.1f tok/s)", tokens, elapsed, tokens / max(elapsed, 1e-6))
    return "".join(pieces)


def _optimizer_gguf_chat(
    llm,
    system_prompt: str,
    user_text: str,
    parts: list[dict[str, Any]],
    max_tokens: int,
    gemma: bool,
    should_stop=None,
) -> str:
    """One llama-cpp turn with reasoning off and cancellation wired in."""
    # Qwen switches reasoning off with an inline token; Gemma has no equivalent
    # and relies on the handler flag plus the output cleanup. The optimizer's
    # answer is used as the prompt verbatim, so a thinking block is never wanted.
    text = user_text if gemma else f"/no_think\n{user_text}"
    stop = ["<|turn>", "<|channel>", "<end_of_turn>", "<start_of_turn>"] if gemma else ["<|im_end|>", "<|im_start|>"]
    content: Any = [{"type": "text", "text": text}, *parts] if parts else text
    request = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "max_tokens": int(max_tokens),
        "temperature": 0.7,
        "top_p": 0.95,
        "seed": 0,
        "stop": stop,
        # Newer Qwen templates dropped the `/no_think` token for a template
        # variable. Only some builds take it as an argument; where they do not,
        # `_optimizer_gguf_call` drops it and the same values are set inside the
        # template instead (`OPTIMIZER_GGUF_TEMPLATE_PREFIX`).
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": OPTIMIZER_REASONING_EFFORT},
    }

    def finish(raw: Any) -> str:
        text = _strip_optimizer_output(raw)
        if not text and _opens_with_thinking(raw):
            # Distinguishable from "the model said nothing": the block is there,
            # it simply never closed. Naming it is the difference between a
            # setting the user can raise and an unexplained empty prompt.
            raise _OptimizerThinkingOverflow(
                f"The model spent all {int(max_tokens)} tokens reasoning and never reached an answer. "
                "Raise the local answer length, or use a model whose thinking can be switched off."
            )
        return text

    if should_stop is not None:
        return finish(_optimizer_gguf_stream(llm, request, should_stop))
    step = time.perf_counter()
    result = _optimizer_gguf_call(llm, request)
    generated = time.perf_counter() - step
    usage = result.get("usage") if isinstance(result, Mapping) else None
    tokens = (usage or {}).get("completion_tokens") if isinstance(usage, Mapping) else None
    if isinstance(tokens, int) and tokens > 0:
        _optimizer_log("generated %d tokens in %.1fs (%.1f tok/s)", tokens, generated, tokens / max(generated, 1e-6))
    else:
        _optimizer_log("generation finished in %.1fs", generated)
    choices = result.get("choices") if isinstance(result, Mapping) else None
    message = (choices or [{}])[0].get("message") if choices else None
    return finish((message or {}).get("content"))


def _optimizer_gguf_describe(
    settings: Mapping[str, Any],
    media_items: Sequence[Mapping[str, Any]],
    should_stop=None,
) -> tuple[str, int]:
    """Describe every attachable media on its own, then return one text block.

    Same reasoning as the text-encoder path, plus two benefits that matter for a
    local model: each pass carries one image and a two-line system prompt instead
    of the whole reference set behind the entire prompt guide, and cancellation
    is honoured between assets as well as during generation.
    """
    describable = [item for item in media_items if str(item.get("type")) in OPTIMIZER_CLIP_DESCRIBE_REQUESTS]
    if not describable:
        return "", 0
    llm, vision = _optimizer_gguf_model(settings, True)
    if not vision:
        logging.warning("MiniMax H3 Easy: no vision projector for this GGUF; optimizing from text only.")
        return "", 0
    gemma = _is_gemma_gguf_name(str(settings.get("gguf_model") or ""))
    length = min(int(settings.get("local_max_length") or PROMPT_OPTIMIZER_CLIP_MAX_LENGTH), OPTIMIZER_CLIP_DESCRIBE_LENGTH)
    if gemma:
        # The answer length caps the *prompt*, and this pass is not the prompt:
        # what the extra buys is room for a thought that is discarded either
        # way. Without it Gemma stops mid-thought and every description comes
        # back empty, which used to leave the final pass writing a prompt about
        # no media at all. The 0.4.x Gemma 4 handler takes `enable_thinking`
        # and is built with it off; older builds have no such switch, and the
        # headroom is what covers them.
        length += OPTIMIZER_DESCRIBE_THINKING_HEADROOM
    started = time.perf_counter()
    _optimizer_log(
        "describing %d connected media with the GGUF, one at a time (max_tokens=%d)", len(describable), length,
    )
    try:
        lines = _optimizer_gguf_describe_each(llm, describable, gemma, length, should_stop)
    except _OptimizerCancelled:
        _optimizer_gguf_release()
        raise
    _optimizer_log("described %d of %d connected media in %.1fs", len(lines), len(describable), time.perf_counter() - started)
    return "\n".join(lines), len(lines)


def _optimizer_gguf_describe_each(llm, describable, gemma: bool, length: int, should_stop) -> list[str]:
    lines: list[str] = []
    # The budget is raised for the rest of the run the first time a description
    # is lost to an unterminated thought. A vision chat handler renders its own
    # template, so nothing in the request reaches it; the switch is a
    # constructor argument where the class has one, and where it has none the
    # budget is all that is left. Paying for one discarded thought beats losing
    # every description.
    budget = length
    for index, item in enumerate(describable, start=1):
        if should_stop is not None and should_stop():
            raise _OptimizerCancelled("Prompt optimization was cancelled")
        media_type = str(item.get("type"))
        label = str(item.get("tag") or f"{media_type} {index}")
        parts = list(item.get("parts") or [])
        # llama-cpp has no video channel, so a clip arrives as ordered stills.
        request = (
            OPTIMIZER_VIDEO_STILLS_REQUEST.format(
                count=len(parts),
                detail=_optimizer_video_sample_detail(item.get("times") or [], float(item.get("duration") or 0.0)),
            )
            if item.get("sampled") else OPTIMIZER_CLIP_DESCRIBE_REQUESTS[media_type]
        )
        if not parts:
            # Saying nothing is better than letting the prompt writer imagine
            # the content.
            _optimizer_log("  %s (%d/%d): skipped, llama-cpp takes no %s", label, index, len(describable), media_type)
            continue
        _optimizer_log(
            "  %s (%d/%d): describing the %s from %d image%s...",
            label, index, len(describable), media_type, len(parts), "" if len(parts) == 1 else "s",
        )
        step = time.perf_counter()
        try:
            description = _optimizer_gguf_chat(
                llm, OPTIMIZER_CLIP_DESCRIBE_SYSTEM, request, parts, budget, gemma, should_stop,
            )
        except _OptimizerCancelled:
            raise
        except _OptimizerThinkingOverflow as exc:
            headroom = length + OPTIMIZER_DESCRIBE_THINKING_HEADROOM
            if budget >= headroom:
                logging.warning("MiniMax H3 Easy: could not describe %s for the prompt optimizer (%s).", label, exc)
                continue
            budget = headroom
            _optimizer_log(
                "  %s (%d/%d): the model kept thinking; retrying it and the rest with max_tokens=%d",
                label, index, len(describable), budget,
            )
            try:
                description = _optimizer_gguf_chat(
                    llm, OPTIMIZER_CLIP_DESCRIBE_SYSTEM, request, parts, budget, gemma, should_stop,
                )
            except _OptimizerCancelled:
                raise
            except Exception as retry_exc:
                logging.warning(
                    "MiniMax H3 Easy: could not describe %s for the prompt optimizer (%s).", label, retry_exc,
                )
                continue
        except Exception as exc:
            logging.warning("MiniMax H3 Easy: could not describe %s for the prompt optimizer (%s).", label, exc)
            continue
        if not description:
            _optimizer_log("  %s (%d/%d): skipped, the model returned nothing", label, index, len(describable))
            continue
        _optimizer_log("  %s (%d/%d): %.1fs, %d chars", label, index, len(describable), time.perf_counter() - step, len(description))
        lines.append(f"{label}: {description}")
    return lines


def _optimizer_gguf_json(
    settings: Mapping[str, Any],
    system_prompt: str,
    user_prompt: str,
    media_parts: list[dict[str, Any]] | None = None,
    should_stop=None,
    context: str = "",
    keep_vision: bool = False,
) -> str:
    """Run the prompt through a local GGUF and return the rewritten text."""
    images = [part for part in (media_parts or []) if part.get("type") == "image_url"]
    started = time.perf_counter()
    # Announced once the model resolves, so a misconfigured run reports the
    # problem instead of claiming to start. Loading has its own progress line.
    # keep_vision holds the projector in the signature after a describe pass, so
    # the text-only final pass reuses that model instead of reloading it.
    llm, vision = _optimizer_gguf_model(settings, bool(images) or keep_vision)
    _optimizer_log(
        "optimizing the prompt with GGUF %s (guide=%d chars, prompt=%d chars, images=%d, descriptions=%d chars)",
        str(settings.get("gguf_model") or ""), len(system_prompt), len(user_prompt), len(images), len(context),
    )
    if images and not vision:
        logging.warning("MiniMax H3 Easy: no vision projector for this GGUF; optimizing from text only.")
        images = []
    gemma = _is_gemma_gguf_name(str(settings.get("gguf_model") or ""))
    user_text = f"=== CONNECTED MEDIA ===\n{context.strip()}\n\n=== USER PROMPT ===\n{user_prompt}" if context.strip() else user_prompt
    max_tokens = int(settings.get("local_max_length") or PROMPT_OPTIMIZER_CLIP_MAX_LENGTH)
    _optimizer_log("generating (max_tokens=%d, images=%d)...", max_tokens, len(images))
    try:
        text = _optimizer_gguf_chat(llm, system_prompt, user_text, images, max_tokens, gemma, should_stop)
    except _OptimizerCancelled:
        # Stopping hands the VRAM back. Keeping a model resident for a
        # generation the user abandoned is the opposite of what they asked for.
        _optimizer_gguf_release()
        raise
    finally:
        if bool(settings.get("gguf_unload_after")):
            _optimizer_gguf_release()
    if not text:
        raise ValueError("The GGUF model returned an empty prompt")
    _optimizer_log("prompt optimization finished in %.1fs (%d chars)", time.perf_counter() - started, len(text))
    return text


def _notify_prompt_optimized(node_id: Any, prompt: str) -> None:
    """Mirror an execution-time optimization back into the node's editor.

    Best effort only: a headless or API run has no listener, and the prompt
    that was actually generated is already in the conditioning either way.
    """
    if node_id is None:
        return
    try:
        from server import PromptServer

        instance = getattr(PromptServer, "instance", None)
        if instance is None:
            return
        instance.send_sync(PROMPT_OPTIMIZER_EVENT, {"node_id": str(node_id), "prompt": str(prompt)})
    except Exception:
        pass


def _runtime_optimizer_resources(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError, ValueError):
            return []
    if not isinstance(value, list):
        return []
    return [item for item in value[:MAX_MEDIA] if isinstance(item, Mapping)]


def _runtime_optimizer_marker(value: Any) -> Mapping[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}
    return value if isinstance(value, Mapping) else {}


def _optimizer_sha256(value: str) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()


def _runtime_optimizer_resource_signature(
    resources: list[Mapping[str, Any]],
    items: list[_MediaInput],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    count = max(len(resources), len(items))
    for index in range(count):
        resource = resources[index] if index < len(resources) else {}
        item = items[index] if index < len(items) else None
        asset = resource.get("asset") if isinstance(resource.get("asset"), Mapping) else {}
        entry: dict[str, Any] = {
            "type": str(resource.get("type") or getattr(item, "media_type", "") or ""),
            "tag": str(resource.get("tag") or ""),
            "name": str(resource.get("name") or ""),
            "asset": {
                "filename": str(asset.get("filename") or ""),
                "subfolder": str(asset.get("subfolder") or ""),
                "storage": str(asset.get("storage") or ""),
            },
        }
        path = _optimizer_asset_path(asset) if asset else None
        if path:
            try:
                stat = os.stat(path)
                entry["file"] = {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
            except OSError:
                pass
        result.append(entry)
    return result


def _runtime_optimizer_context_hash(
    settings: Mapping[str, Any],
    mode: str,
    seconds: float,
    scene_guide: str,
    counts: Mapping[str, int],
    resources: list[Mapping[str, Any]],
    items: list[_MediaInput],
) -> str:
    guide_fingerprint = _optimizer_sha256(
        _optimizer_system_prompt(scene_guide, mode, seconds, counts, 0)
    )
    payload = {
        "version": PROMPT_OPTIMIZER_MARKER_VERSION,
        "guide": guide_fingerprint,
        "api_format": str(settings.get("api_format") or "openai").lower(),
        "api_url": str(settings.get("api_url") or "").strip(),
        "model": str(settings.get("model") or "").strip(),
        "read_media": bool(settings.get("read_media")),
        "resources": _runtime_optimizer_resource_signature(resources, items),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _optimizer_sha256(canonical)


def _runtime_optimizer_prompt(
    prompt: str,
    resources: list[Mapping[str, Any]],
    items: list[_MediaInput],
) -> str:
    fallback_counts = {"image": 0, "video": 0, "audio": 0}
    fallback_tags: list[str] = []
    tag_prefixes = {"image": "Picture", "video": "Video", "audio": "Audio"}
    for item in items:
        media_type = item.media_type if item.media_type in fallback_counts else "video"
        fallback_counts[media_type] += 1
        fallback_tags.append(f"<{tag_prefixes[media_type]} {fallback_counts[media_type]}>")

    def replace(match: re.Match) -> str:
        index = int(match.group(1)) - 1
        if 0 <= index < len(resources):
            tag = str(resources[index].get("tag") or "").strip()
            if tag:
                return tag
        if 0 <= index < len(fallback_tags):
            return fallback_tags[index]
        return match.group(0)

    return REFERENCE_PLACEHOLDER_RE.sub(replace, str(prompt or ""))


@dataclass(frozen=True)
class _RuntimePromptOptimization:
    prompt: str
    marker: Mapping[str, Any] | None = None


def _flag_on(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _optimize_prompt_on_run_gguf(
    settings: Mapping[str, Any],
    scene_guide: str,
    mode: str,
    seconds: float,
    counts: Mapping[str, int],
    prompt: str,
    resources: list[Mapping[str, Any]],
) -> str:
    """The editor route's GGUF branch, run synchronously from the executor.

    Same shape as `_prompt_optimize`: optional per-asset describe pass, the
    fallback to attached media when that pass produced nothing, one hold across
    both passes. ComfyUI's interrupt flag stands in for the editor's request id.
    """
    should_stop = comfy.model_management.processing_interrupted
    media_items = (
        _optimizer_media_items(resources, OPTIMIZER_FORMAT_OPENAI, str(settings.get("video_sample") or ""))
        if bool(settings.get("read_media")) else []
    )
    _optimizer_gguf_hold(1)
    try:
        describe = bool(settings.get("gguf_describe_media")) and bool(media_items)
        described, described_count = "", 0
        if describe:
            described, described_count = _optimizer_gguf_describe(settings, media_items, should_stop)
            if not described_count and any(item["parts"] for item in media_items):
                logging.warning(
                    "MiniMax H3 Easy: the describe pass produced no descriptions; "
                    "attaching the media to the prompt request instead."
                )
                describe = False
        attached = [] if describe else [item for item in media_items if item["parts"]]
        media_parts = [part for item in attached for part in item["parts"]]
        system = _optimizer_system_prompt(
            scene_guide, mode, seconds, counts, len(attached), described_count,
            _optimizer_media_manifest(attached),
        )
        return _optimizer_gguf_json(settings, system, prompt, media_parts, should_stop, described, describe)
    finally:
        _optimizer_gguf_hold(-1)


def _optimize_prompt_on_run(
    prompt: str,
    mode: str,
    seconds: float,
    scene_guide: str,
    items: list[_MediaInput],
    resource_payload: Any,
    marker_payload: Any,
    prompt_connected: bool,
    force: bool = False,
) -> _RuntimePromptOptimization:
    source_prompt = str(prompt or "")
    settings = _read_prompt_optimizer_config()
    # `force` is the node's own "force optimize on run" toggle: it arms this path
    # without the global `optimize_on_run` setting and ignores the marker below.
    if not (force or bool(settings.get("optimize_on_run"))) or not source_prompt.strip() or bool(prompt_connected):
        return _RuntimePromptOptimization(source_prompt)

    api_url = str(settings.get("api_url") or "").strip()
    api_key = str(settings.get("api_key") or "").strip()
    model = str(settings.get("model") or "").strip()
    api_format = str(settings.get("api_format") or OPTIMIZER_FORMAT_OPENAI).lower()
    # `gguf` normally optimizes from the editor route only; the force toggle is
    # the one thing that runs it here, through `_optimize_prompt_on_run_gguf`.
    local = force and api_format == OPTIMIZER_FORMAT_GGUF
    # Otherwise this path is HTTP-only. `clip` optimizes from inside `generate`
    # via `_clip_prompt_transform`, and handing a local format to
    # `_optimizer_http_json` would post the request to whatever URL happens to be
    # left in the shared settings.
    if not local and api_format not in OPTIMIZER_HTTP_FORMATS:
        return _RuntimePromptOptimization(source_prompt)
    if local and not str(settings.get("gguf_model") or "").strip():
        logging.warning(
            "MiniMax H3 Easy: force optimize on run is on, but no GGUF model is selected in the "
            "prompt optimization settings. Using the prompt as typed."
        )
        return _RuntimePromptOptimization(source_prompt)
    if not local and not _prompt_optimizer_settings_complete(api_url, api_key, model, api_format):
        if force:
            logging.warning(
                "MiniMax H3 Easy: force optimize on run is on, but the prompt optimization settings "
                "are incomplete. Using the prompt as typed."
            )
        return _RuntimePromptOptimization(source_prompt)

    counts = {"image": 0, "video": 0, "audio": 0}
    for item in items:
        if item.media_type in counts:
            counts[item.media_type] += 1

    try:
        resources = _runtime_optimizer_resources(resource_payload)
        context_hash = _runtime_optimizer_context_hash(
            settings,
            str(mode or MODE_IMAGE),
            float(seconds),
            str(scene_guide or "none"),
            counts,
            resources,
            items,
        )
        request_prompt = _runtime_optimizer_prompt(source_prompt, resources, items)
        marker = _runtime_optimizer_marker(marker_payload)
        if (
            not force
            and int(marker.get("version") or 0) == PROMPT_OPTIMIZER_MARKER_VERSION
            and str(marker.get("prompt_sha256") or "") == _optimizer_sha256(request_prompt)
            and str(marker.get("context_sha256") or "") == context_hash
        ):
            return _RuntimePromptOptimization(source_prompt)

        if force:
            _optimizer_log("force optimize on run: optimizing the prompt with the %s format", api_format)
        if local:
            optimized = _optimize_prompt_on_run_gguf(
                settings,
                str(scene_guide or "none"),
                str(mode or MODE_IMAGE),
                float(seconds),
                counts,
                request_prompt,
                resources,
            )
        else:
            media_parts = (
                _optimizer_media_parts(resources, api_format, str(settings.get("video_sample") or ""))
                if bool(settings.get("read_media")) else []
            )
            system = _optimizer_system_prompt(
                str(scene_guide or "none"),
                str(mode or MODE_IMAGE),
                float(seconds),
                counts,
                len(media_parts),
            )
            optimized = _optimizer_http_json(
                api_url,
                api_key,
                model,
                api_format,
                system,
                request_prompt,
                media_parts,
                timeout_seconds=_optimizer_http_timeout(settings),
                unload_after=bool(settings.get("remote_unload_after", False)),
            )
        cleaned = re.sub(r"^```(?:text)?\s*", "", str(optimized or ""), flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        if not cleaned:
            return _RuntimePromptOptimization(source_prompt)
        return _RuntimePromptOptimization(
            cleaned,
            {
                "version": PROMPT_OPTIMIZER_MARKER_VERSION,
                "prompt_sha256": _optimizer_sha256(_runtime_optimizer_prompt(cleaned, resources, items)),
                "context_sha256": context_hash,
            },
        )
    except _OptimizerCancelled:
        # ComfyUI's interrupt stopped the GGUF run. This thread is the worker, so
        # the model can be freed here, as a cancelled editor run frees it; then
        # the interrupt is re-raised so the workflow stops instead of generating.
        _optimizer_gguf_release()
        comfy.model_management.throw_exception_if_processing_interrupted()
        return _RuntimePromptOptimization(source_prompt)
    except Exception as exc:
        print(f"[MiniMax H3 Easy] Prompt optimization skipped; using the original prompt: {exc}")
        return _RuntimePromptOptimization(source_prompt)


class MiniMaxH3PromptOptimizer:
    CATEGORY = "MiniMax H3 Easy"
    FUNCTION = "optimize"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("optimized_prompt",)
    OUTPUT_NODE = True
    DESCRIPTION = "Optimize a MiniMax H3 prompt with the complete node-adapted Prompt Guide."

    @classmethod
    def INPUT_TYPES(cls):
        manifest = _prompt_guide_manifest()
        scene_items = manifest.get("scene_guides") if isinstance(manifest.get("scene_guides"), list) else []
        choices = [str(item.get("id")) for item in scene_items if isinstance(item, dict) and item.get("id")] or ["none"]
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "mode": ([MODE_IMAGE, MODE_REFERENCE], {"default": MODE_IMAGE}),
                "seconds": ("FLOAT", {"default": 5.0, "min": MIN_SECONDS, "max": MAX_SECONDS, "step": 0.1}),
                "scene_guide": (choices, {"default": "none"}),
                "api_format": (list(OPTIMIZER_HTTP_FORMATS), {"default": OPTIMIZER_FORMAT_OPENAI}),
                "api_url": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": "", "multiline": False, "password": True}),
                "model": ("STRING", {"default": ""}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def optimize(self, prompt, mode, seconds, scene_guide, api_format, api_url, api_key, model):
        api_format = str(api_format or "openai").strip().lower()
        if _prompt_optimizer_api_key_required(api_format) and not str(api_key or "").strip():
            raise ValueError("Prompt optimization API key is required for Gemini Native")
        if not str(model or "").strip():
            raise ValueError("Prompt optimization model is required")
        counts = {"image": 0, "video": 0, "audio": 0}
        system = _optimizer_system_prompt(str(scene_guide or "none"), str(mode or MODE_IMAGE), float(seconds), counts)
        return (_optimizer_http_json(str(api_url), str(api_key), str(model), api_format, system, str(prompt or "")),)


def _register_prompt_optimizer_route() -> bool:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return False
    routes = getattr(getattr(PromptServer, "instance", None), "routes", None)
    if routes is None or getattr(_register_prompt_optimizer_route, "_registered", False):
        return bool(getattr(_register_prompt_optimizer_route, "_registered", False))

    def refused(request, token: bool = True):
        """The 403 for a request `_optimizer_request_problem` turns away, else None."""
        problem = _optimizer_request_problem(request, token)
        if not problem:
            return None
        logging.warning("MiniMax H3 Easy: refused %s %s: %s", request.method, request.path, problem)
        return web.json_response({"ok": False, "forbidden": True, "error": problem}, status=403)

    @routes.get("/minimax_h3_easy/prompt_optimizer_settings")
    async def _prompt_optimizer_settings_get(request):
        # The one route without the token: this is where the editor gets it. A
        # page from anywhere else can send this request but not read the answer.
        denied = refused(request, token=False)
        if denied is not None:
            return denied
        return web.json_response({
            "ok": True,
            "settings": _public_prompt_optimizer_config(_read_prompt_optimizer_config()),
            "token": _OPTIMIZER_ROUTE_TOKEN,
        })

    @routes.get("/minimax_h3_easy/clip_models")
    async def _clip_models_get(request):
        denied = refused(request)
        if denied is not None:
            return denied
        try:
            return web.json_response({
                "ok": True,
                "models": await asyncio.to_thread(_optimizer_clip_catalog),
                "roots": _category_paths(OPTIMIZER_CLIP_DIR),
            })
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.get("/minimax_h3_easy/gguf_models")
    async def _gguf_models_get(request):
        denied = refused(request)
        if denied is not None:
            return denied
        try:
            models, projectors = await asyncio.to_thread(_optimizer_gguf_catalog)
            return web.json_response({
                "ok": True,
                "models": sorted(models),
                "mmproj": sorted(projectors),
                "roots": _optimizer_gguf_roots(),
            })
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.post("/minimax_h3_easy/prompt_optimizer_settings")
    async def _prompt_optimizer_settings_post(request):
        denied = refused(request)
        if denied is not None:
            return denied
        try:
            payload = await request.json()
            settings = await asyncio.to_thread(
                _update_prompt_optimizer_config, payload if isinstance(payload, dict) else {},
            )
            return web.json_response({"ok": True, "settings": _public_prompt_optimizer_config(settings)})
        except ValueError as exc:
            # A URL off the allowlist, or not a URL: the dialog shows the reason.
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.post("/minimax_h3_easy/prompt_optimizer_unload")
    async def _prompt_optimizer_unload(request):
        """Free the model the configured optimizer backend is holding.

        For `gguf` and a `clip_model` encoder that is this process's own cache;
        for the two OpenAI-shaped formats it is a request to LM Studio's or
        Ollama's own management route — the same servers answer both, so
        `responses` is included. Gemini is a cloud endpoint with nothing to
        free, and an encoder wired to `optimizer_clip` is the workflow's own
        model, which is not this route's to unload.
        """
        denied = refused(request)
        if denied is not None:
            return denied
        try:
            settings = _read_prompt_optimizer_config()
            api_format = str(settings.get("api_format") or OPTIMIZER_FORMAT_OPENAI).lower()
            if api_format in OPTIMIZER_LOCAL_FORMATS:
                # llm.close() blocks while the weights are freed, so it stays off
                # the event loop like every other model-touching call here.
                state = await asyncio.to_thread(
                    _optimizer_gguf_unload_now if api_format == OPTIMIZER_FORMAT_GGUF else _optimizer_clip_unload_now,
                )
                if state == "busy":
                    return web.json_response(
                        {"ok": False, "busy": True, "error": "A prompt optimization is still running"}, status=409,
                    )
                if state == "unloaded":
                    _optimizer_log("model unloaded")
                return web.json_response({"ok": True, "unloaded": state == "unloaded"})
            if api_format not in OPTIMIZER_REMOTE_UNLOAD_FORMATS:
                return web.json_response(
                    {"ok": False, "error": "This backend has no model to unload"}, status=400,
                )
            if not str(settings.get("api_url") or "").strip():
                return web.json_response({"ok": False, "error": "Set the API URL in the settings first"}, status=400)
            count, detail = await asyncio.to_thread(_optimizer_remote_unload, settings)
            return web.json_response({"ok": True, "unloaded": count > 0, "detail": detail})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.post("/minimax_h3_easy/prompt_optimize_cancel")
    async def _prompt_optimize_cancel(request):
        denied = refused(request)
        if denied is not None:
            return denied
        try:
            payload = await request.json()
            request_id = str((payload or {}).get("request_id") or "")
            if not _optimizer_cancel(request_id):
                return web.json_response({"ok": False, "error": "A request id is required"}, status=400)
            _optimizer_log("cancel requested for prompt optimization %s", request_id)
            # The GGUF loop polls the registry between tokens; a text encoder run
            # is stopped through comfy's interrupt, which its next op checks.
            if _optimizer_clip_interrupt(request_id):
                _optimizer_log("interrupting the text encoder")
            return web.json_response({"ok": True})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.post("/minimax_h3_easy/prompt_optimize")
    async def _prompt_optimize(request):
        denied = refused(request)
        if denied is not None:
            return denied
        request_id = ""
        try:
            payload = await request.json()
            request_id = str(payload.get("request_id") or "")
            prompt = str(payload.get("prompt") or "")
            settings = _read_prompt_optimizer_config()
            api_key = str(settings.get("api_key") or "")
            api_url = str(settings.get("api_url") or "")
            model = str(settings.get("model") or "")
            api_format = str(settings.get("api_format") or "openai").lower()
            mode = str(payload.get("mode") or MODE_IMAGE)
            scene_guide = str(payload.get("scene_guide") or "none")
            seconds = min(MAX_SECONDS, max(MIN_SECONDS, float(payload.get("seconds") or 5.0)))
            encoder = api_format == OPTIMIZER_FORMAT_CLIP
            if encoder and not str(settings.get("clip_model") or "").strip():
                # Without a `clip_model` the only encoder is the one wired to
                # `optimizer_clip`, and that object only exists while the graph
                # runs, so there is nothing an editor-time request could use.
                return web.json_response({
                    "ok": False,
                    "error": "The text encoder format optimizes the prompt when the workflow runs.",
                    "deferred": True,
                }, status=400)
            if api_format not in OPTIMIZER_FORMATS:
                return web.json_response({"ok": False, "error": "Unsupported API format"}, status=400)
            local = api_format == OPTIMIZER_FORMAT_GGUF
            if not prompt.strip():
                return web.json_response({"ok": False, "error": "Prompt optimization settings are incomplete"}, status=400)
            if local and not str(settings.get("gguf_model") or "").strip():
                return web.json_response({"ok": False, "error": "Select a GGUF model in the prompt optimization settings"}, status=400)
            if not local and not encoder and not _prompt_optimizer_settings_complete(api_url, api_key, model, api_format):
                return web.json_response({"ok": False, "error": "Prompt optimization settings are incomplete"}, status=400)
            if not local and not encoder:
                # `_optimizer_http_request` checks again before sending; this is
                # only so the answer is the real one, before the references are
                # read and encoded for nothing.
                try:
                    problem = _optimizer_destination_problem(
                        _normalize_optimizer_url(api_url, api_format, model), settings,
                    )
                except ValueError as exc:
                    problem = str(exc)
                if problem:
                    return web.json_response({"ok": False, "error": problem}, status=400)
            raw_counts = payload.get("media_counts") if isinstance(payload.get("media_counts"), dict) else {}
            counts = {kind: max(0, min(MAX_MEDIA, int(raw_counts.get(kind, 0) or 0))) for kind in ("image", "video", "audio")}
            resources = payload.get("resources") if isinstance(payload.get("resources"), list) else []
            # llama-cpp takes the same OpenAI-shaped image parts as the HTTP
            # chat-completions format, so the media builder is shared. The text
            # encoder decodes those parts back into tensors.
            parts_format = OPTIMIZER_FORMAT_OPENAI if local or encoder else api_format
            _optimizer_raise_if_cancelled(request_id)
            # Off the event loop: reading the references means whole files
            # base64'd and every video decoded and re-encoded frame by frame,
            # and a cancel that cannot be served until that finishes is not a
            # cancel. This is the window the stop button is pressed in most
            # often, because it is the one before anything appears to happen.
            media_items = (
                await asyncio.to_thread(
                    _optimizer_media_items, resources, parts_format, str(settings.get("video_sample") or ""),
                )
                if bool(settings.get("read_media")) else []
            )
            # The GGUF loop polls this, so cancelling actually stops the
            # generation instead of only freeing the editor.
            should_stop = (lambda: _optimizer_is_cancelled(request_id)) if request_id else None
            # Held for the whole local run, describe pass included, so an unload
            # pressed mid-generation is refused instead of freeing a model that
            # is still in use.
            if encoder:
                # The text encoder has its own shape — one describe pass per
                # asset, then a text-only final pass — so it does not share the
                # branch below, only the hold and the cancel plumbing.
                _optimizer_clip_hold(1)
                try:
                    result = await asyncio.to_thread(
                        _optimizer_clip_json, settings, scene_guide, mode, seconds, counts, prompt,
                        media_items, should_stop, request_id,
                    )
                finally:
                    _optimizer_clip_hold(-1)
                _optimizer_raise_if_cancelled(request_id)
                return web.json_response({"ok": True, "prompt": result})
            if local:
                _optimizer_gguf_hold(1)
            try:
                describe = local and bool(settings.get("gguf_describe_media")) and bool(media_items)
                described, described_count = "", 0
                _optimizer_raise_if_cancelled(request_id)
                if describe:
                    described, described_count = await asyncio.to_thread(
                        _optimizer_gguf_describe, settings, media_items, should_stop,
                    )
                    _optimizer_raise_if_cancelled(request_id)
                    if not described_count and any(item["parts"] for item in media_items):
                        # Every description failed. Carrying on would write the
                        # prompt with no media and no media rule, and the model
                        # would describe nothing at all — the one outcome this pack
                        # does not allow. Fall back to attaching the media to the
                        # request instead, which is slower to start but at least
                        # sees the images.
                        logging.warning(
                            "MiniMax H3 Easy: the describe pass produced no descriptions; "
                            "attaching the media to the prompt request instead."
                        )
                        describe = False
                attached = [] if describe else [item for item in media_items if item["parts"]]
                media_parts = [part for item in attached for part in item["parts"]]
                # Counted by reference, not by part: a sampled video is one
                # reference even though it arrives as several frames.
                system = _optimizer_system_prompt(
                    scene_guide, mode, seconds, counts, len(attached), described_count,
                    _optimizer_media_manifest(attached),
                )
                if local:
                    result = await asyncio.to_thread(
                        _optimizer_gguf_json, settings, system, prompt, media_parts,
                        should_stop, described, describe,
                    )
                else:
                    result = await asyncio.to_thread(
                        _optimizer_http_json, api_url, api_key, model, api_format, system, prompt, media_parts,
                        timeout_seconds=_optimizer_http_timeout(settings),
                        unload_after=bool(settings.get("remote_unload_after", False)),
                    )
            finally:
                if local:
                    _optimizer_gguf_hold(-1)
            # An HTTP request cannot be interrupted mid-flight, so a late cancel
            # is honoured by throwing the answer away.
            _optimizer_raise_if_cancelled(request_id)
            return web.json_response({"ok": True, "prompt": result})
        except _OptimizerCancelled as exc:
            # Nothing is running in a worker thread at this point, so freeing a
            # model the cancelled run had loaded is safe here.
            _optimizer_gguf_release()
            await asyncio.to_thread(_optimizer_clip_release)
            _optimizer_log("prompt optimization cancelled")
            return web.json_response({"ok": False, "cancelled": True, "error": str(exc)}, status=409)
        except asyncio.CancelledError:
            # The editor went away (tab closed, page reloaded). Stop the work
            # the same way an explicit cancel would. The model is *not* freed
            # from here: the worker thread outlives this handler and does it
            # itself once it sees the cancel.
            _optimizer_cancel(request_id)
            raise
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)
        finally:
            _optimizer_forget_cancel(request_id)

    _register_prompt_optimizer_route._registered = True
    return True


def _register_prompt_optimizer_route_when_ready() -> None:
    if _register_prompt_optimizer_route():
        return

    def wait_for_server() -> None:
        # ComfyUI creates PromptServer shortly after custom-node imports. Retry
        # for a bounded period without delaying node import.
        for _ in range(2400):
            if _register_prompt_optimizer_route():
                return
            threading.Event().wait(0.05)

    threading.Thread(target=wait_for_server, daemon=True, name="MiniMaxH3PromptOptimizerRoute").start()


def _role_choices(role: str, categories: tuple[str, ...], fallback: str) -> list[str]:
    names = _collect_weight_names(categories)
    selected = [name for name in names if _has_role(name, role)]
    return _sort_model_names(selected) or [fallback]


def _optional_role_choices(role: str, categories: tuple[str, ...]) -> list[str]:
    names = _collect_weight_names(categories)
    selected = _sort_model_names([name for name in names if _has_role(name, role)])
    # ComfyUI validates combo values before invoking the node. The frontend
    # localizes the sentinel to either "None" or "无", so all display values
    # must also be accepted by the server-side combo definition.
    return [*selected, *NONE_MODEL_DISPLAY_VALUES]


def _filtered_choices(category: str, needles: tuple[str, ...], fallback: str) -> list[str]:
    names = _collect_weight_names((category,))
    selected = [name for name in names if any(needle.lower() in _normalise_model_name(name).replace(" ", "") for needle in needles)]
    return _sort_model_names(selected) or [fallback]


def _model_choices() -> list[str]:
    return _optional_role_choices("fl2va", ("diffusion_models", "unet", "unet_gguf"))


def _ref_model_choices() -> list[str]:
    return _optional_role_choices("ref2va", ("diffusion_models", "unet", "unet_gguf"))


def _clip_choices() -> list[str]:
    return _role_choices("text_encoder", ("text_encoders", "clip", "clip_gguf"), "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")


def _vae_choices(needles: tuple[str, ...], fallback: str) -> list[str]:
    role = "video_vae" if any("video" in needle.lower() for needle in needles) else "audio_vae"
    return _role_choices(role, ("vae",), fallback)


@lru_cache(maxsize=16)
def _registered_node_class(*names: str):
    """Find an optional custom-node class without importing it unconditionally."""
    mappings = getattr(nodes, "NODE_CLASS_MAPPINGS", {})
    for name in names:
        node_class = mappings.get(name) if hasattr(mappings, "get") else None
        if node_class is not None:
            return node_class
        node_class = getattr(nodes, name, None)
        if node_class is not None:
            return node_class
    for module in tuple(sys.modules.values()):
        if module is None:
            continue
        for name in names:
            node_class = getattr(module, name, None)
            if node_class is not None:
                return node_class
    return None


def _load_gguf_unet(model_name: str):
    loader_class = _registered_node_class("UnetLoaderGGUF", "UNETLoaderGGUF", "UnetLoaderGGUFAdvanced")
    if loader_class is None:
        raise RuntimeError(
            "检测到 GGUF MiniMax H3 主模型，但当前 ComfyUI 未安装 GGUF 加载节点。"
            "请安装 ComfyUI-GGUF 后重启 ComfyUI。"
        )
    loader = loader_class()
    return loader.load_unet(model_name)[0]


def _load_text_encoder(text_encoder: str):
    if not _is_gguf_file(text_encoder):
        return nodes.CLIPLoader().load_clip(text_encoder, "minimax", "default")[0]

    loader_class = _registered_node_class("CLIPLoaderGGUF", "CLIPLoaderGGUFAdvanced")
    if loader_class is None:
        raise RuntimeError(
            "检测到 GGUF MiniMax H3 文本编码器，但当前 ComfyUI 未安装 GGUF 加载节点。"
            "请安装 ComfyUI-GGUF 后重启 ComfyUI。"
        )
    loader = loader_class()
    try:
        return loader.load_clip(text_encoder, "minimax")[0]
    except TypeError:
        return loader.load_clip(text_encoder, type="minimax")[0]


@dataclass
class MiniMaxH3Bundle:
    fl2va_model_name: str
    ref2va_model_name: str
    clip_name: str
    video_vae_name: str
    audio_vae_name: str
    clip: Any
    video_vae: Any
    audio_vae: Any
    fl2va_model_obj: Any = None
    ref2va_model_obj: Any = None

    def __post_init__(self) -> None:
        self._model = None
        self._model_kind = ""
        self._model_name = ""
        self._lock = threading.RLock()

    def _model_name_for(self, kind: str) -> str:
        """Return the preferred model, falling back to the other H3 model.

        FL2VA and REF2VA are exposed as separate choices when both are
        installed, but a user may intentionally install only one of them for
        testing. In that case, let the remaining transformer serve either
        generation path instead of rejecting the mode before execution.
        """
        requested_kind = "ref2va" if kind == "ref2va" else "fl2va"
        preferred = self.ref2va_model_name if requested_kind == "ref2va" else self.fl2va_model_name
        if not _is_none_model(preferred):
            return preferred

        fallback = self.fl2va_model_name if requested_kind == "ref2va" else self.ref2va_model_name
        if not _is_none_model(fallback):
            return fallback

        if requested_kind == "ref2va":
            raise ValueError("Reference Video mode requires at least one MiniMax H3 transformer model.")
        raise ValueError("Text-to-video and I2V or First/Last Frame mode require at least one MiniMax H3 transformer model.")

    def _model_object_for(self, kind: str):
        """Return an already-loaded transformer, falling back to the other role."""
        requested_kind = "ref2va" if kind == "ref2va" else "fl2va"
        preferred = self.ref2va_model_obj if requested_kind == "ref2va" else self.fl2va_model_obj
        if preferred is not None:
            return preferred
        fallback = self.fl2va_model_obj if requested_kind == "ref2va" else self.ref2va_model_obj
        return fallback

    def model_for(self, kind: str):
        kind = "ref2va" if kind == "ref2va" else "fl2va"
        with self._lock:
            supplied_model = self._model_object_for(kind)
            if supplied_model is not None:
                return supplied_model
            model_name = self._model_name_for(kind)
            if self._model is not None and self._model_name == model_name:
                return self._model

            if self._model is not None:
                self._model = None
                self._model_kind = ""
                self._model_name = ""
                comfy.model_management.soft_empty_cache()

            if _is_gguf_file(model_name):
                self._model = _load_gguf_unet(model_name)
            else:
                self._model, = nodes.UNETLoader().load_unet(model_name, "default")
            self._model_kind = kind
            self._model_name = model_name
            return self._model


@dataclass(frozen=True)
class _MiniMaxH3KeyframeSource:
    resolved_frame_index: int
    image: torch.Tensor
    # Carried so the second pass rebuilds the keyframe the way the first pass
    # framed it instead of falling back to a center crop.
    fit: str = MEDIA_FIT_NONE
    align: str = MEDIA_ALIGN_CENTER


@dataclass(frozen=True)
class MiniMaxH3Context:
    conditioning: Any
    latent: Any
    video_vae: Any
    audio_vae: Any
    fps: float
    aspect_ratio: str
    keyframe_sources: tuple[_MiniMaxH3KeyframeSource, ...] = ()


@dataclass(frozen=True)
class _MediaInput:
    input_index: int
    media_type: str
    value: Any


@dataclass(frozen=True)
class MiniMaxH3MediaBundle:
    """Native multi-input transport used by API-friendly workflows."""

    items: tuple[_MediaInput, ...]


class MiniMaxH3EasyMediaBridge:
    CATEGORY = "MiniMax H3 Easy"
    FUNCTION = "pack"
    RETURN_TYPES = (MEDIA_BUNDLE_TYPE,)
    RETURN_NAMES = ("media_bundle",)
    DESCRIPTION = "Collect explicit image, video and audio inputs for API-friendly MiniMax H3 workflows."

    @classmethod
    def INPUT_TYPES(cls):
        optional = {}
        for index in range(1, MAX_IMAGES + 1):
            optional[f"image_{index}"] = ("*",)
        for index in range(1, MAX_VIDEOS + 1):
            optional[f"video_{index}"] = ("*",)
        for index in range(1, MAX_AUDIOS + 1):
            optional[f"audio_{index}"] = ("*",)
        return {
            "required": {
                "image_count": ("INT", {"default": 1, "min": 0, "max": MAX_IMAGES, "step": 1}),
                "video_count": ("INT", {"default": 0, "min": 0, "max": MAX_VIDEOS, "step": 1}),
                "audio_count": ("INT", {"default": 0, "min": 0, "max": MAX_AUDIOS, "step": 1}),
            },
            "optional": optional,
        }

    def pack(self, image_count: int, video_count: int, audio_count: int, **kwargs):
        items: list[_MediaInput] = []
        input_index = 0
        groups = (
            ("image", image_count, MAX_IMAGES),
            ("video", video_count, MAX_VIDEOS),
            ("audio", audio_count, MAX_AUDIOS),
        )
        for media_type, raw_count, maximum in groups:
            try:
                count = max(0, min(maximum, int(raw_count)))
            except (TypeError, ValueError):
                count = 0
            for index in range(1, count + 1):
                value = kwargs.get(f"{media_type}_{index}")
                if value is None:
                    continue
                input_index += 1
                items.append(_MediaInput(input_index, media_type, value))
        return (MiniMaxH3MediaBundle(tuple(items)),)


class MiniMaxH3EasyMediaSwitch:
    CATEGORY = "MiniMax H3 Easy"
    FUNCTION = "pick"
    RETURN_TYPES = (MEDIA_BUNDLE_TYPE,)
    RETURN_NAMES = ("media_bundle",)
    DESCRIPTION = (
        "Pass on the first connected media bundle that holds any media. Muted or bypassed "
        "sources are skipped, so several Media Bridges can stay wired and be chosen by "
        "bypassing their groups."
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
        # (`mediaBundleSourceLinks`) resolves `@` mentions against the same
        # choice, and an active bridge with nothing wired must not win.
        for index in range(1, MAX_MEDIA_SWITCH_INPUTS + 1):
            value = kwargs.get(f"media_bundle_{index}")
            if isinstance(value, MiniMaxH3MediaBundle) and value.items:
                return (value,)
        return (MiniMaxH3MediaBundle(()),)


class MiniMaxH3EasyLoader:
    CATEGORY = "MiniMax H3 Easy"
    FUNCTION = "load"
    RETURN_TYPES = ("MINIMAX_H3_BUNDLE",)
    RETURN_NAMES = ("h3_bundle",)
    DESCRIPTION = "Load either or both MiniMax H3 transformers, plus the text encoder and both AV VAEs."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "fl2va_model": (_model_choices(),),
                "ref2va_model": (_ref_model_choices(),),
                "text_encoder": (_clip_choices(),),
                "video_vae": (_vae_choices(("minimax_h3_video_vae",), "minimax_h3_video_vae_fp16.safetensors"),),
                "audio_vae": (_vae_choices(("minimax_h3_audio_vae",), "minimax_h3_audio_vae_fp32.safetensors"),),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return "|".join(str(kwargs.get(key, "")) for key in ("fl2va_model", "ref2va_model", "text_encoder", "video_vae", "audio_vae"))

    def load(self, fl2va_model, ref2va_model, text_encoder, video_vae, audio_vae):
        if _is_none_model(fl2va_model) and _is_none_model(ref2va_model):
            raise ValueError("Select at least one MiniMax H3 transformer: FL2VA or REF2VA.")
        clip = _load_text_encoder(text_encoder)
        video_vae_obj, = nodes.VAELoader().load_vae(video_vae)
        audio_vae_obj, = nodes.VAELoader().load_vae(audio_vae)
        return (MiniMaxH3Bundle(
            fl2va_model_name=fl2va_model,
            ref2va_model_name=ref2va_model,
            clip_name=text_encoder,
            video_vae_name=video_vae,
            audio_vae_name=audio_vae,
            clip=clip,
            video_vae=video_vae_obj,
            audio_vae=audio_vae_obj,
        ),)


class MiniMaxH3EasyModelAdapter:
    CATEGORY = "MiniMax H3 Easy"
    FUNCTION = "assemble"
    RETURN_TYPES = ("MINIMAX_H3_BUNDLE",)
    RETURN_NAMES = ("h3_bundle",)
    DESCRIPTION = "Assemble standard ComfyUI MODEL, CLIP and VAE outputs into a MiniMax H3 bundle."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text_encoder": ("CLIP",),
                "video_vae": ("VAE",),
                "audio_vae": ("VAE",),
            },
            "optional": {
                "fl2va_model": ("MODEL",),
                "ref2va_model": ("MODEL",),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @staticmethod
    def assemble(text_encoder, video_vae, audio_vae, fl2va_model=None, ref2va_model=None):
        if fl2va_model is None and ref2va_model is None:
            raise ValueError("Connect at least one transformer MODEL: FL2VA or REF2VA.")
        return (MiniMaxH3Bundle(
            fl2va_model_name=NONE_MODEL,
            ref2va_model_name=NONE_MODEL,
            clip_name="connected",
            video_vae_name="connected",
            audio_vae_name="connected",
            clip=text_encoder,
            video_vae=video_vae,
            audio_vae=audio_vae,
            fl2va_model_obj=fl2va_model,
            ref2va_model_obj=ref2va_model,
        ),)


def _infer_media_type(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, torch.Tensor):
        return "image"
    if isinstance(value, Mapping) and "waveform" in value:
        return "audio"
    if hasattr(value, "get_components"):
        return "video"
    return "video"


def _audio_sample_rate(audio: Mapping) -> int:
    return int(audio.get("sample_rate") or audio.get("samplerate") or audio.get("sampler_rate") or 32000)


def _video_parts(value: Any) -> tuple[torch.Tensor, dict | None, float]:
    if hasattr(value, "get_components"):
        components = value.get_components()
        return components.images, components.audio, float(components.frame_rate or 24.0)
    if isinstance(value, Mapping):
        frames = value.get("images")
        if frames is None:
            frames = value.get("frames")
        if isinstance(frames, torch.Tensor):
            return frames, value.get("audio"), float(value.get("fps") or value.get("frame_rate") or 24.0)
    if isinstance(value, torch.Tensor) and value.ndim == 4:
        return value, None, 24.0
    raise ValueError("Unsupported reference video payload")


def _resample_video_frames(frames: torch.Tensor, source_fps: float) -> torch.Tensor:
    if not source_fps or abs(source_fps - h3.FPS) < 0.01:
        return frames
    count = max(1, round(frames.shape[0] * h3.FPS / source_fps))
    indexes = torch.linspace(0, frames.shape[0] - 1, count, device=frames.device).round().long()
    return frames[indexes]


def _encode_reference_audio(audio_vae, audio: Mapping, max_seconds: float | None = None):
    waveform = audio["waveform"]
    sample_rate = _audio_sample_rate(audio)
    if max_seconds and max_seconds > 0:
        # A reference video is truncated to the generated length, so its
        # soundtrack has to follow: an untrimmed track both desynchronises the
        # pair and costs VRAM linear in its duration.
        limit = int(round(max_seconds * sample_rate))
        if 0 < limit < waveform.shape[-1]:
            waveform = waveform[..., :limit]
    vae_sample_rate = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if sample_rate != vae_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, vae_sample_rate)
    seconds = waveform.shape[-1] / max(1, vae_sample_rate)
    logging.info("MiniMax H3 Easy: encoding %.2fs of reference audio", seconds)
    try:
        latent = audio_vae.encode(waveform[:1].movedim(1, -1))
    except IndexError as exc:
        # ComfyUI retries a failed VAE encode with 2D image tiling, which cannot
        # take this VAE's 3D waveform and dies with "tuple index out of range"
        # instead of reporting the out-of-memory that triggered the retry.
        raise RuntimeError(
            f"Ran out of memory encoding {seconds:.1f}s of reference audio. The MiniMax H3 audio "
            "VAE needs roughly 0.12 GB of VRAM per second of audio, plus 0.4 GB. Shorten the "
            "reference audio or free VRAM."
        ) from exc
    return latent, latent.shape[-1]


def _resolve_reference_prompt(
    prompt: str,
    tag_by_input: dict[int, str],
    soundtrack_pairs: list[tuple[int, int]],
    video_count: int,
    standalone_audio_count: int,
) -> str:
    # A workflow may intentionally contain fewer/more @ references than the
    # currently connected media. Resolve valid placeholders, but preserve
    # stale internal placeholders so the user's original reference is not
    # silently discarded; the downstream model decides how to handle it.
    source_prompt = str(prompt or "")
    resolved = REFERENCE_PLACEHOLDER_RE.sub(
        lambda match: tag_by_input.get(int(match.group(1)), ""),
        source_prompt,
    )
    if soundtrack_pairs and (video_count > 1 or standalone_audio_count > 0):
        provenance = [
            f"<Audio {audio_index}> is the synchronized audio track of <Video {video_index}>."
            for audio_index, video_index in soundtrack_pairs
        ]
        return "\n".join((*provenance, resolved))
    return resolved


def _trigger_word_list(value: Any) -> list[str]:
    """Split the `trigger_words` input into its comma/newline separated entries."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(item) for item in value if item is not None)
    words: list[str] = []
    seen: set[str] = set()
    for word in re.split(r"[,，、\r\n]+", str(value)):
        word = word.strip()
        if word and word.lower() not in seen:
            seen.add(word.lower())
            words.append(word)
    return words


def _insert_trigger_words(prompt: str, trigger_words: list[str]) -> str:
    # A trigger the prompt already spells out is left where the user put it;
    # only the missing ones are prepended, the position LoRA captions train on.
    source = str(prompt or "")
    missing = [
        word for word in trigger_words
        if not re.search(rf"(?<!\w){re.escape(word)}(?!\w)", source, re.IGNORECASE)
    ]
    if not missing:
        return source
    logging.info("MiniMax H3 Easy: inserting trigger words into the prompt: %s", ", ".join(missing))
    prefix = ", ".join(missing)
    if not source.strip():
        return prefix
    return f"{prefix}, {source.lstrip()}"


def _with_trigger_words(prompt_transform, trigger_words: list[str]):
    """Insert the trigger words after any optimizer pass, right before tokenizing.

    An optimizer is free to reword or drop them, and an optimized prompt is
    pushed back into the editor - where a baked-in trigger would outlive the
    LoRA it belonged to. So they are added last and never reported back.
    """
    if not trigger_words:
        return prompt_transform

    def transform(text: str, labels: Mapping[int, str] | None = None) -> str:
        if prompt_transform is not None:
            text = prompt_transform(text, labels)
        return _insert_trigger_words(text, trigger_words)

    return transform


def _align_canvas_dimension(value: float) -> int:
    return max(h3.CANVAS_MULTIPLE, round(float(value) / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)


def _canvas_dimensions(resolution: str, aspect_ratio: str, custom_width: int, custom_height: int) -> tuple[int, int]:
    if str(resolution) == RESOLUTION_CUSTOM:
        return _align_canvas_dimension(custom_width), _align_canvas_dimension(custom_height)

    megapixels = RESOLUTION_MEGAPIXELS.get(str(resolution), RESOLUTION_MEGAPIXELS[RESOLUTION_480])
    ratio_w, ratio_h = ASPECT_RATIOS.get(str(aspect_ratio), ASPECT_RATIOS[ASPECT_WIDESCREEN])
    total_pixels = megapixels * 1024 * 1024
    scale = math.sqrt(total_pixels / (ratio_w * ratio_h))
    return _align_canvas_dimension(ratio_w * scale), _align_canvas_dimension(ratio_h * scale)


def _frame_length(seconds: float, fps: float) -> int:
    target_frames = max(5.0, float(seconds) * float(fps))
    block_count = max(0, round((target_frames - 5) / 17))
    return block_count * 17 + 5


_MEDIA_FIT_DEFAULT = (MEDIA_FIT_NONE, MEDIA_ALIGN_CENTER)


def _media_fit_settings(kwargs: Mapping[str, Any]) -> dict[int, tuple[str, str]]:
    """(fit, align) by media input index, from the hidden `media_fit_N` / `media_align_N` pairs.

    Only padded inputs are listed; everything else keeps the upstream framing.
    """
    settings: dict[int, tuple[str, str]] = {}
    for index in range(1, MAX_MEDIA + 1):
        fit = str(kwargs.get(f"media_fit_{index}") or "")
        if fit not in (MEDIA_FIT_PAD, MEDIA_FIT_PAD_BLUR):
            continue
        align = str(kwargs.get(f"media_align_{index}") or MEDIA_ALIGN_CENTER)
        settings[index] = (fit, align if align in MEDIA_ALIGNS else MEDIA_ALIGN_CENTER)
    return settings


def _padded_reference_size(image_w: int, image_h: int, canvas_w: int, canvas_h: int) -> tuple[int, int]:
    """The image's own pixel size once it is padded out to the canvas aspect ratio."""
    if image_w * canvas_h < image_h * canvas_w:
        return max(image_w, round(image_h * canvas_w / canvas_h)), image_h
    return image_w, max(image_h, round(image_w * canvas_h / canvas_w))


def _gaussian_blur(samples: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable gaussian over [B, C, H, W], edges replicated."""
    radius = max(1, int(math.ceil(sigma * 3.0)))
    offsets = torch.arange(-radius, radius + 1, dtype=samples.dtype, device=samples.device)
    kernel = torch.exp(-(offsets ** 2) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = samples.shape[1]
    functional = torch.nn.functional
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    out = functional.conv2d(functional.pad(samples, (radius, radius, 0, 0), mode="replicate"), horizontal, groups=channels)
    return functional.conv2d(functional.pad(out, (0, 0, radius, radius), mode="replicate"), vertical, groups=channels)


def _fit_image(source: torch.Tensor, width: int, height: int, fit: str = MEDIA_FIT_NONE, align: str = MEDIA_ALIGN_CENTER) -> torch.Tensor:
    """Bring an image [B, H, W, C] onto a width x height frame.

    ``none`` covers the frame and cuts the overflow (upstream's keyframe
    behaviour). The pad modes keep the whole image, place it by ``align`` and
    fill the rest: black for ``pad`` - the VAE input has no alpha, so black is
    what "nothing there" has to be - or the image's own border pixels
    stretched outward and blurred for ``pad_blur``.
    """
    if fit not in (MEDIA_FIT_PAD, MEDIA_FIT_PAD_BLUR):
        return h3._resize(source, width, height, "center")
    image_h, image_w = int(source.shape[1]), int(source.shape[2])
    scale = min(width / max(1, image_w), height / max(1, image_h))
    inner_w = min(width, max(1, round(image_w * scale)))
    inner_h = min(height, max(1, round(image_h * scale)))
    inner = h3._resize(source, inner_w, inner_h, "disabled")
    free_w, free_h = width - inner_w, height - inner_h
    if free_w == 0 and free_h == 0:
        return inner
    share_x, share_y = MEDIA_ALIGNS.get(str(align), MEDIA_ALIGNS[MEDIA_ALIGN_CENTER])
    left = int(round(free_w * share_x))
    top = int(round(free_h * share_y))
    right, bottom = free_w - left, free_h - top
    samples = inner.movedim(-1, 1)
    if fit == MEDIA_FIT_PAD:
        canvas = torch.nn.functional.pad(samples, (left, right, top, bottom), mode="constant", value=0.0)
        return canvas.movedim(1, -1)
    canvas = torch.nn.functional.pad(samples, (left, right, top, bottom), mode="replicate")
    sigma = min(
        MEDIA_PAD_BLUR_MAX_SIGMA,
        max(MEDIA_PAD_BLUR_MIN_SIGMA, max(left, right, top, bottom) * MEDIA_PAD_BLUR_RATIO),
    )
    # Blurred as a whole and the image put back on top: the fill then fades out
    # of the real border content instead of starting at a hard streak.
    canvas = _gaussian_blur(canvas, sigma).clamp(0.0, 1.0)
    canvas[:, :, top:top + inner_h, left:left + inner_w] = samples
    return canvas.movedim(1, -1)


def _empty_image_conditioning(bundle, prompt, width, height, length, first_frame=None, last_frame=None, first_fit=_MEDIA_FIT_DEFAULT, last_fit=_MEDIA_FIT_DEFAULT):
    latent, frame_count = h3._empty_av_latent(width, height, length)
    images = []
    keyframes = []
    keyframe_sources = []
    if first_frame is not None:
        source = first_frame[:1]
        image = _fit_image(source, width, height, *first_fit)
        images.append(image)
        keyframes.append({"resolved_frame_index": 0, "image": image})
        keyframe_sources.append(_MiniMaxH3KeyframeSource(0, source, *first_fit))
    if last_frame is not None:
        source = last_frame[:1]
        image = _fit_image(source, width, height, *last_fit)
        images.append(image)
        keyframes.append({"resolved_frame_index": frame_count - 1, "image": image})
        keyframe_sources.append(_MiniMaxH3KeyframeSource(frame_count - 1, source, *last_fit))

    tokens = bundle.clip.tokenize(prompt, images=images)
    conditioning = bundle.clip.encode_from_tokens_scheduled(tokens)
    if keyframes:
        for keyframe in keyframes:
            keyframe["latent"] = bundle.video_vae.encode(keyframe.pop("image"))
        conditioning = node_helpers.conditioning_set_values(conditioning, {
            "minimax_keyframes": keyframes,
            "minimax_frame_count": frame_count,
        })
    return conditioning, latent, tuple(keyframe_sources)


def _reference_conditioning(bundle, prompt, width, height, length, ref_image_size, items: list[_MediaInput], prompt_transform=None, image_fits: Mapping[int, tuple[str, str]] | None = None):
    latent, frame_count = h3._empty_av_latent(width, height, length)
    ref_items = []
    ref_blocks = []
    tag_by_input: dict[int, str] = {}
    soundtrack_pairs: list[tuple[int, int]] = []
    images = [item for item in items if item.media_type == "image"]
    videos = [item for item in items if item.media_type == "video"]
    audios = [item for item in items if item.media_type == "audio"]
    audio_ordinal = 0

    # Match the official H3 presentation order: images, videos (with each
    # synchronized soundtrack immediately before its video), standalone audio.
    for picture_ordinal, item in enumerate(images, start=1):
        image = item.value
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("Image references must be IMAGE tensors")
        image_h, image_w = image.shape[1], image.shape[2]
        # A reference is never cropped here, but one whose shape differs from
        # the video is re-framed by the model. Padding it out to the canvas
        # aspect ratio first hands H3 a picture that already has the video's
        # shape; from here on it is sized as that padded picture.
        fit, align = (image_fits or {}).get(item.input_index, _MEDIA_FIT_DEFAULT)
        padded = fit != MEDIA_FIT_NONE
        if padded:
            image_w, image_h = _padded_reference_size(image_w, image_h, width, height)
        size_mode = str(ref_image_size or REF_IMAGE_1K)
        if size_mode == REF_IMAGE_ORIGINAL:
            # H3 patchifies reference latents in 2x2 blocks, so their source
            # pixels must land on a 32-pixel grid. Preserve the original image
            # without padding or stretching by center-cropping only the small
            # remainder; already aligned images pass through unchanged.
            target_w, target_h = _original_reference_size(image_w, image_h)
            if padded:
                resized = _fit_image(image[:1], target_w, target_h, fit, align)
            elif target_w == image_w and target_h == image_h:
                resized = image[:1]
            elif image_w >= h3.CANVAS_MULTIPLE and image_h >= h3.CANVAS_MULTIPLE:
                top = (image_h - target_h) // 2
                left = (image_w - target_w) // 2
                resized = image[:1, top:top + target_h, left:left + target_w, :]
            else:
                resized = h3._resize(image[:1], target_w, target_h, "disabled")
            z = bundle.video_vae.encode(resized)
            ref_items.append({"type": "image", "data": resized})
            ref_blocks.append({
                "kind": "image",
                "latent_h": int(z.shape[-2]),
                "latent_w": int(z.shape[-1]),
                "latent": z,
            })
            tag_by_input[item.input_index] = f"<Picture {picture_ordinal}>"
            continue
        if size_mode == REF_IMAGE_MATCH:
            target_area = width * height
        else:
            target_area = REFERENCE_IMAGE_AREAS.get(size_mode, REFERENCE_IMAGE_AREAS[REF_IMAGE_1K])
        # Use one uniform scale factor for both axes so no non-uniform
        # stretching is introduced before H3's internal size alignment.
        scale = min(1.0, math.sqrt(target_area / max(1, image_w * image_h)))
        target_w, target_h = _reference_aligned_size(image_w, image_h, scale)
        if padded:
            resized = _fit_image(image[:1], target_w, target_h, fit, align)
        else:
            resized = h3._resize(image[:1], target_w, target_h, "disabled")
        ref_items.append({"type": "image", "data": resized})
        ref_blocks.append({"kind": "image", "latent_h": target_h // 16, "latent_w": target_w // 16, "latent": bundle.video_vae.encode(resized)})
        tag_by_input[item.input_index] = f"<Picture {picture_ordinal}>"

    for video_ordinal, item in enumerate(videos, start=1):
        frames, soundtrack, source_fps = _video_parts(item.value)
        frames = _resample_video_frames(frames, source_fps)
        video_h, video_w = frames.shape[1], frames.shape[2]
        canvas_w, canvas_h = h3.adapt_canvas(video_w, video_h)
        if video_w * video_h < canvas_w * canvas_h:
            canvas_w = max(h3.CANVAS_MULTIPLE, round(video_w / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
            canvas_h = max(h3.CANVAS_MULTIPLE, round(video_h / h3.CANVAS_MULTIPLE) * h3.CANVAS_MULTIPLE)
        frames = h3._resize(frames, canvas_w, canvas_h, "disabled")
        if frames.shape[0] > frame_count:
            frames = frames[:frame_count]
        count = frames.shape[0]
        if count < 5:
            raise ValueError("Reference videos need at least 5 frames")
        while count % 17 != 5:
            count -= 1
        frames = frames[:count]
        video_latent = bundle.video_vae.encode(frames)
        audio_latent = None
        audio_t = 0
        if soundtrack is not None:
            audio_latent, audio_t = _encode_reference_audio(
                bundle.audio_vae, soundtrack, max_seconds=count / h3.FPS
            )
            audio_ordinal += 1
            soundtrack_pairs.append((audio_ordinal, video_ordinal))
            ref_items.append({"type": "audio"})
        sample_indexes = list(range(0, frames.shape[0], h3.FPS // 2))
        ref_items.append({
            "type": "video",
            "data": frames[sample_indexes],
            "timestamps": [i / 2.0 for i in range(len(sample_indexes))],
        })
        ref_blocks.append({
            "kind": "video_audio" if audio_t else "video",
            "latent_t": video_latent.shape[2],
            "latent_h": canvas_h // 16,
            "latent_w": canvas_w // 16,
            "ref_audio_t": audio_t,
            "latent": video_latent,
            "audio_latent": audio_latent,
        })
        tag_by_input[item.input_index] = f"<Video {video_ordinal}>"

    for item in audios:
        if not isinstance(item.value, Mapping) or "waveform" not in item.value:
            raise ValueError("Audio references must be AUDIO payloads")
        audio_latent, audio_t = _encode_reference_audio(bundle.audio_vae, item.value)
        audio_ordinal += 1
        ref_items.append({"type": "audio"})
        ref_blocks.append({"kind": "audio", "ref_audio_t": audio_t, "audio_latent": audio_latent})
        tag_by_input[item.input_index] = f"<Audio {audio_ordinal}>"

    if not ref_items or all(item.get("type") == "audio" for item in ref_items):
        raise ValueError("Reference mode needs at least one image or video")

    resolved_prompt = _resolve_reference_prompt(
        prompt,
        tag_by_input,
        soundtrack_pairs,
        len(videos),
        len(audios),
    )
    if prompt_transform is not None:
        # Optimize after resolution so the optimizer sees the official
        # <Picture N> / <Video N> / <Audio N> tags rather than the internal
        # placeholders, and its output goes straight to the tokenizer. The tag
        # map goes with it so each media description names the same reference
        # the prompt does.
        resolved_prompt = prompt_transform(resolved_prompt, tag_by_input)

    tokens = bundle.clip.tokenize(resolved_prompt, minimax_ref_items=ref_items)
    conditioning = bundle.clip.encode_from_tokens_scheduled(tokens)
    conditioning = node_helpers.conditioning_set_values(conditioning, {"minimax_refs": ref_blocks})
    return conditioning, latent


class MiniMaxH3Easy:
    CATEGORY = "MiniMax H3 Easy"
    FUNCTION = "generate"
    # The label is last so the links of workflows saved with two outputs keep
    # their slots.
    RETURN_TYPES = ("MODEL", "MINIMAX_H3_CONTEXT", "STRING")
    RETURN_NAMES = ("model", "h3_context", "prompt_tab_label")
    DESCRIPTION = "One MiniMax H3 node for text, image and reference video workflows."

    @classmethod
    def INPUT_TYPES(cls):
        optional: dict[str, Any] = {
            "media": ("*",),
            # Kept out of the H3 bundle on purpose: this is the LLM that
            # rewrites the prompt, not one of the H3 generation models.
            "optimizer_clip": ("CLIP",),
            # LoRA trigger words, comma or newline separated. Socket-only: the
            # text belongs to whatever loads the LoRA, not to the prompt tabs.
            "trigger_words": ("STRING", {"forceInput": True}),
            # Optimize on every run, even when the Optimized field already holds
            # a prompt. Optional rather than required so API prompts saved before
            # it existed still validate; it is the last widget for the same
            # reason (`repairConfiguredWidgetValues` restores them by position).
            "prompt_optimizer_force": ("BOOLEAN", {"default": False}),
            # Editing rows for the per-image fit: pick a connected image, then how
            # it is padded and where it sits. They are UI state only - the
            # frontend keeps the settings per link and sends them as the hidden
            # `media_fit_N` / `media_align_N` pairs below, and never sends these
            # three. Optional and after the force toggle for the reason above it.
            "media_fit_target": ([f"image_{index}" for index in range(1, MAX_IMAGES + 1)], {"default": "image_1"}),
            "media_fit": (list(MEDIA_FITS), {"default": MEDIA_FIT_NONE}),
            "media_align": (list(MEDIA_ALIGNS), {"default": MEDIA_ALIGN_CENTER}),
            # Transport-only: the editor reports whether its Optimized tab is
            # still empty. Defaults to True so an API/headless run with the
            # text encoder format configured still optimizes.
            "prompt_needs_optimization": ("BOOLEAN", {"default": True, "hidden": True}),
            # Transport-only: upstream's run-time HTTP optimization. The editor
            # reports the media manifest and the marker that says the prompt in
            # the widget is already the optimized one.
            "prompt_optimizer_resources": ("STRING", {"default": "", "hidden": True}),
            "prompt_optimizer_marker": ("STRING", {"default": "", "hidden": True}),
            "prompt_optimizer_prompt_connected": ("BOOLEAN", {"default": False, "hidden": True}),
            # Transport-only: the open prompt tab's name, passed through to the
            # `prompt_tab_label` output. Empty for a run without the editor.
            "prompt_tab_label": ("STRING", {"default": "", "hidden": True}),
        }
        for index in range(1, MAX_MEDIA + 1):
            # Transport-only inputs used by the virtual multi-wire frontend.
            # Keep them in INPUT_TYPES so ComfyUI execution can resolve the
            # linked media objects, but mark them hidden as a server-side
            # fallback: even if the web extension fails to initialize, users
            # must never see thirty internal sockets/widgets on the node.
            optional[f"media_{index}"] = ("*", {"hidden": True})
            optional[f"media_type_{index}"] = ("STRING", {"default": "", "hidden": True})
            # Per-image padding, keyed like `media_N`; for a Media Bridge the
            # number is the bundle item's `input_index` instead.
            optional[f"media_fit_{index}"] = ("STRING", {"default": "", "hidden": True})
            optional[f"media_align_{index}"] = ("STRING", {"default": "", "hidden": True})
        return {
            "required": {
                "h3_bundle": ("MINIMAX_H3_BUNDLE",),
                "mode": ([MODE_IMAGE, MODE_REFERENCE], {"default": MODE_IMAGE}),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "resolution": (list(RESOLUTIONS), {"default": RESOLUTION_480}),
                "aspect_ratio": (list(ASPECT_RATIOS), {"default": ASPECT_WIDESCREEN}),
                "width": ("INT", {"default": 1344, "min": 32, "max": nodes.MAX_RESOLUTION, "step": 32}),
                "height": ("INT", {"default": 768, "min": 32, "max": nodes.MAX_RESOLUTION, "step": 32}),
                "seconds": ("FLOAT", {"default": 5.0, "min": MIN_SECONDS, "max": MAX_SECONDS, "step": 0.1}),
                "advanced": ("BOOLEAN", {"default": False}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 1.0}),
                "keyframe_role": ([KEYFRAME_FIRST, KEYFRAME_LAST], {"default": KEYFRAME_FIRST}),
                "ref_image_size": ([REF_IMAGE_MATCH, REF_IMAGE_1K, REF_IMAGE_15K, REF_IMAGE_2K, REF_IMAGE_ORIGINAL], {"default": REF_IMAGE_1K}),
                "reference_mention_mode": ([REFERENCE_MENTION_FILENAME, REFERENCE_MENTION_INDEX], {"default": REFERENCE_MENTION_INDEX}),
                "prompt_optimizer_settings": ("BOOLEAN", {"default": False}),
                "prompt_optimizer_scene_guide": (
                    [str(item.get("id")) for item in (_prompt_guide_manifest().get("scene_guides") or []) if isinstance(item, dict) and item.get("id")] or ["none"],
                    {"default": "none"},
                ),
            },
            "optional": optional,
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @staticmethod
    def _collect_media(kwargs: dict) -> list[_MediaInput]:
        items = []
        direct = kwargs.get("media")
        if isinstance(direct, MiniMaxH3MediaBundle):
            items.extend(direct.items)
        elif direct is not None:
            items.append(_MediaInput(0, _infer_media_type(direct), direct))
        for index in range(1, MAX_MEDIA + 1):
            value = kwargs.get(f"media_{index}")
            if value is None:
                continue
            # Older frontend sessions may have converted a media-bridge output
            # into a virtual media_N link. Keep those saved/running workflows
            # functional while the frontend preserves the native Media link.
            if isinstance(value, MiniMaxH3MediaBundle):
                items.extend(value.items)
                continue
            media_type = str(kwargs.get(f"media_type_{index}") or "").strip().lower()
            resolved_type = media_type if media_type in {"image", "video", "audio"} else _infer_media_type(value)
            items.append(_MediaInput(index, resolved_type, value))
        return items

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # The force toggle asks for a fresh optimization on every queue, which an
        # unchanged graph would otherwise answer from the cache.
        if _flag_on(kwargs.get("prompt_optimizer_force")):
            return float("nan")
        if bool(_read_prompt_optimizer_config().get("optimize_on_run")):
            return float("nan")
        return False

    @staticmethod
    def _keyframe_labels(items, role) -> dict[int, str]:
        """Name the keyframe images the way the H3 guides talk about them."""
        images = [item for item in items if item.media_type == "image"]
        if not images:
            return {}
        if len(images) == 1:
            return {images[0].input_index: "the last frame" if role == KEYFRAME_LAST else "the first frame"}
        first, last = (images[1], images[0]) if role == KEYFRAME_LAST else (images[0], images[1])
        return {first.input_index: "the first frame", last.input_index: "the last frame"}

    @staticmethod
    def _keyframes(items, role):
        images = [item.value for item in items if item.media_type == "image"]
        if any(item.media_type != "image" for item in items):
            raise ValueError("Image mode accepts image resources only")
        if len(images) > 2:
            raise ValueError("Image mode accepts at most two images")
        if not images:
            return None, None
        if len(images) == 1:
            if role == KEYFRAME_LAST:
                return None, images[0]
            return images[0], None
        if role == KEYFRAME_LAST:
            return images[1], images[0]
        return images[0], images[1]

    @staticmethod
    def _clip_prompt_transform(mode: str, seconds: float, items: list[_MediaInput], kwargs: Mapping[str, Any]):
        """Build the execution-time prompt optimizer, or None when it is off.

        The optimizer CLIP only exists while the graph runs, so this format
        cannot be served by the editor's optimize button. It rewrites the
        prompt once, right before it is tokenized, and only while the editor's
        Optimized tab is still empty - the same rule the HTTP formats follow.
        """
        settings = _read_prompt_optimizer_config()
        if str(settings.get("api_format") or "") != OPTIMIZER_FORMAT_CLIP:
            return None, None
        wired = kwargs.get("optimizer_clip")
        # A wired encoder wins: it is already part of this workflow's memory
        # plan. The `clip_model` file is what runs when nothing is wired, so a
        # headless run optimizes the same way the editor's button does.
        loaded = wired is None and bool(str(settings.get("clip_model") or "").strip())
        if wired is None and not loaded:
            # Generating without the encoder the user asked for would be worse
            # than generating the prompt as typed, so only say what happened.
            logging.warning(
                "MiniMax H3 Easy: prompt optimization is set to the text encoder format, but no encoder is "
                "connected to the optimizer_clip input and none is selected in the settings. "
                "Using the prompt as typed."
            )
            return None, None
        pending = kwargs.get("prompt_needs_optimization", True)
        if not _flag_on(pending) and not _flag_on(kwargs.get("prompt_optimizer_force")):
            # Says why the encoder stayed idle on a run the user expected it to
            # work: the tab already holds an optimized prompt.
            _optimizer_log("the Optimized field already holds a prompt; keeping it instead of optimizing again")
            return None, None

        counts = {"image": 0, "video": 0, "audio": 0}
        for item in items:
            if item.media_type in counts:
                counts[item.media_type] += 1
        scene_guide = str(kwargs.get("prompt_optimizer_scene_guide") or "none")
        max_length = int(settings.get("local_max_length") or PROMPT_OPTIMIZER_CLIP_MAX_LENGTH)
        read_media = bool(settings.get("read_media"))
        result: list[str] = []

        def run(clip, source: str, labels: Mapping[int, str] | None, started: float) -> str:
            # Reference videos are decoded again here; that is the price of
            # showing them to the encoder, so it only happens when asked.
            described, count = (
                _optimizer_clip_descriptions(clip, items, labels, max_length, str(settings.get("video_sample") or ""))
                if read_media else ("", 0)
            )
            system = _optimizer_system_prompt(scene_guide, mode, float(seconds), counts, 0, count)
            _optimizer_log("writing the final prompt (guide=%d chars, descriptions=%d)...", len(system), count)
            step = time.perf_counter()
            optimized = _optimizer_clip_generate(clip, system, source, max_length, None, described)
            _optimizer_log(
                "prompt optimization finished in %.1fs (final pass %.1fs, %d chars)",
                time.perf_counter() - started, time.perf_counter() - step, len(optimized),
            )
            result.append(optimized)
            return optimized

        def transform(text: str, labels: Mapping[int, str] | None = None) -> str:
            source = str(text or "")
            if not source.strip():
                return source
            started = time.perf_counter()
            _optimizer_log(
                "optimizing the prompt with the %s text encoder (mode=%s, guide=%s, media=%d, read media=%s)",
                "configured" if loaded else "connected", mode, scene_guide, len(items), "on" if read_media else "off",
            )
            if not loaded:
                return run(wired, source, labels, started)
            # Held so the editor's unload button cannot take the weights from
            # under this run. No workflow check and no cancel hook here: this
            # thread *is* the executor, and comfy's own interrupt applies.
            _optimizer_clip_hold(1)
            try:
                return run(_optimizer_clip_model(settings), source, labels, started)
            finally:
                _optimizer_clip_hold(-1)
                if bool(settings.get("clip_unload_after")):
                    _optimizer_clip_release()

        return transform, result

    @classmethod
    def generate(cls, h3_bundle, mode, prompt, resolution, aspect_ratio, width, height, seconds, advanced, fps, keyframe_role, ref_image_size, reference_mention_mode, **kwargs):
        if not isinstance(h3_bundle, MiniMaxH3Bundle):
            raise ValueError("Connect a MiniMax H3 Easy Loader bundle")
        mode = str(mode)
        keyframe_role = KEYFRAME_LAST if str(keyframe_role) == KEYFRAME_LAST else KEYFRAME_FIRST
        width, height = _canvas_dimensions(resolution, aspect_ratio, width, height)
        seconds = min(MAX_SECONDS, max(MIN_SECONDS, float(seconds)))
        length = _frame_length(seconds, fps)
        items = cls._collect_media(kwargs)
        # Upstream's run-time HTTP optimization rewrites the prompt before it is
        # tokenized; the fork's text-encoder format instead hands `generate` a
        # transform that runs once the reference tags exist. Only one of them can
        # be armed at a time - each checks the configured api_format itself.
        optimization = _optimize_prompt_on_run(
            prompt,
            mode,
            seconds,
            str(kwargs.get("prompt_optimizer_scene_guide") or "none"),
            items,
            kwargs.get("prompt_optimizer_resources"),
            kwargs.get("prompt_optimizer_marker"),
            bool(kwargs.get("prompt_optimizer_prompt_connected", False)),
            force=_flag_on(kwargs.get("prompt_optimizer_force")),
        )
        prompt = optimization.prompt
        prompt_transform, optimized_prompt = cls._clip_prompt_transform(mode, seconds, items, kwargs)
        prompt_transform = _with_trigger_words(prompt_transform, _trigger_word_list(kwargs.get("trigger_words")))
        media_fits = _media_fit_settings(kwargs)
        if mode == MODE_REFERENCE and items:
            if len(items) > MAX_MEDIA:
                raise ValueError("Reference mode accepts at most fifteen media resources")
            counts = {"image": 0, "video": 0, "audio": 0}
            for item in items:
                if item.media_type not in counts:
                    raise ValueError("Unsupported media resource")
                counts[item.media_type] += 1
            if counts["image"] > MAX_IMAGES or counts["video"] > MAX_VIDEOS or counts["audio"] > MAX_AUDIOS:
                raise ValueError("Reference mode media limits are 9 images, 3 videos and 3 audio clips")
            if counts["image"] == 0 and counts["video"] == 0:
                raise ValueError("Reference mode needs an image or video in addition to audio")
            model = h3_bundle.model_for("ref2va")
            conditioning, latent = _reference_conditioning(h3_bundle, prompt, width, height, length, ref_image_size, items, prompt_transform, media_fits)
            keyframe_sources = ()
        else:
            first_frame, last_frame = cls._keyframes(items, keyframe_role)
            model = h3_bundle.model_for("fl2va")
            # Kept apart from `prompt`: that one is reported back to the editor
            # below and must stay free of the trigger words.
            keyframe_prompt = prompt
            if prompt_transform is not None:
                keyframe_prompt = prompt_transform(prompt, cls._keyframe_labels(items, keyframe_role))
            # The setting belongs to the image, so it follows it into whichever
            # frame `keyframe_role` puts it in.
            frame_fits = {
                label: media_fits.get(index, _MEDIA_FIT_DEFAULT)
                for index, label in cls._keyframe_labels(items, keyframe_role).items()
            }
            conditioning, latent, keyframe_sources = _empty_image_conditioning(
                h3_bundle,
                keyframe_prompt,
                width,
                height,
                length,
                first_frame,
                last_frame,
                frame_fits.get("the first frame", _MEDIA_FIT_DEFAULT),
                frame_fits.get("the last frame", _MEDIA_FIT_DEFAULT),
            )
        if optimized_prompt:
            _notify_prompt_optimized(kwargs.get("unique_id"), optimized_prompt[0])
        context = MiniMaxH3Context(
            conditioning=conditioning,
            latent=latent,
            video_vae=h3_bundle.video_vae,
            audio_vae=h3_bundle.audio_vae,
            fps=float(fps),
            aspect_ratio=aspect_ratio,
            keyframe_sources=keyframe_sources,
        )
        result = (model, context, str(kwargs.get("prompt_tab_label") or ""))
        if optimization.marker:
            return {
                "ui": {
                    "auto_optimized_prompt": [prompt],
                    "auto_optimization_marker": [json.dumps(optimization.marker, sort_keys=True, separators=(",", ":"))],
                },
                "result": result,
            }
        return result


class MiniMaxH3EasyOutput:
    CATEGORY = "MiniMax H3 Easy"
    FUNCTION = "unpack"
    RETURN_TYPES = ("CONDITIONING", "LATENT", "VAE", "VAE", "FLOAT")
    RETURN_NAMES = ("positive", "latent", "video_vae", "audio_vae", "fps")
    DESCRIPTION = "Unpack the non-model outputs from a MiniMax H3 Easy context."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "h3_context": ("MINIMAX_H3_CONTEXT",),
            },
        }

    @staticmethod
    def unpack(h3_context):
        if not isinstance(h3_context, MiniMaxH3Context):
            raise ValueError("Connect the H3 Context output from a MiniMax H3 Easy node")
        return (
            h3_context.conditioning,
            h3_context.latent,
            h3_context.video_vae,
            h3_context.audio_vae,
            h3_context.fps,
        )


class MiniMaxH3EasyAspectRatio:
    """Expose Easy's resolved aspect ratio for downstream resolution controls."""

    CATEGORY = "MiniMax H3 Easy"
    FUNCTION = "extract"
    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("aspect_ratio",)
    DESCRIPTION = "Keep downstream resolution selectors aligned with MiniMax H3 Easy without copying width or height."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "h3_context": ("MINIMAX_H3_CONTEXT",),
            },
        }

    @staticmethod
    def extract(h3_context):
        if not isinstance(h3_context, MiniMaxH3Context):
            raise ValueError("Connect the H3 Context output from a MiniMax H3 Easy node")
        try:
            return (ASPECT_SELECTOR_LABELS[h3_context.aspect_ratio],)
        except KeyError as exc:
            raise ValueError(f"Unsupported MiniMax H3 aspect ratio: {h3_context.aspect_ratio}") from exc


class MiniMaxH3EasySecondPassConditioning:
    """Rebuild resolution-bound keyframes for a second-pass video latent."""

    CATEGORY = "MiniMax H3 Easy"
    FUNCTION = "rebuild"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("second_pass_positive",)
    DESCRIPTION = "Re-encode I2V/FL2V keyframes at the second-pass resolution while preserving text and reference-media conditioning."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "h3_context": ("MINIMAX_H3_CONTEXT",),
                "second_pass_video_latent": ("LATENT",),
            },
        }

    @staticmethod
    def _target_dimensions(second_pass_video_latent):
        if not isinstance(second_pass_video_latent, Mapping):
            raise ValueError("Connect the video-only LATENT produced by the second-pass VAE Encode node")
        samples = second_pass_video_latent.get("samples")
        if not isinstance(samples, torch.Tensor) or samples.ndim != 5:
            raise ValueError("Second-pass input must be a video-only LATENT tensor with shape [B, C, T, H, W]")
        if samples.shape[1] != 24:
            raise ValueError("Connect the 24-channel video LATENT before Concat AV Latent, not the combined AV latent")
        return int(samples.shape[-1]) * 16, int(samples.shape[-2]) * 16, samples.shape[-2:]

    @classmethod
    def rebuild(cls, h3_context, second_pass_video_latent):
        if not isinstance(h3_context, MiniMaxH3Context):
            raise ValueError("Connect the H3 Context output from a MiniMax H3 Easy node")

        conditioning = node_helpers.conditioning_set_values(h3_context.conditioning, {})
        if not h3_context.keyframe_sources:
            return (conditioning,)

        target_width, target_height, target_latent_shape = cls._target_dimensions(second_pass_video_latent)
        keyframes = []
        for source in h3_context.keyframe_sources:
            if not isinstance(source.image, torch.Tensor) or source.image.ndim != 4:
                raise ValueError("The original MiniMax H3 keyframe source is unavailable; run the Easy node again")
            resized = _fit_image(source.image[:1], target_width, target_height, source.fit, source.align)
            latent = h3_context.video_vae.encode(resized)
            if not isinstance(latent, torch.Tensor) or latent.ndim != 5 or latent.shape[-2:] != target_latent_shape:
                raise ValueError(
                    "The rebuilt MiniMax H3 keyframe does not match the second-pass video latent resolution"
                )
            keyframes.append({
                "resolved_frame_index": source.resolved_frame_index,
                "latent": latent,
            })

        conditioning = node_helpers.conditioning_set_values(conditioning, {"minimax_keyframes": keyframes})
        return (conditioning,)


_register_prompt_optimizer_route_when_ready()


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3EasyLoader": MiniMaxH3EasyLoader,
    "MiniMaxH3EasyModelAdapter": MiniMaxH3EasyModelAdapter,
    "MiniMaxH3EasyMediaBridge": MiniMaxH3EasyMediaBridge,
    "MiniMaxH3EasyMediaSwitch": MiniMaxH3EasyMediaSwitch,
    "MiniMaxH3Easy": MiniMaxH3Easy,
    "MiniMaxH3EasyOutput": MiniMaxH3EasyOutput,
    "MiniMaxH3EasyAspectRatio": MiniMaxH3EasyAspectRatio,
    "MiniMaxH3EasySecondPassConditioning": MiniMaxH3EasySecondPassConditioning,
}
