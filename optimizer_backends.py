"""The prompt optimizer's backends beyond upstream's plain HTTP call.

Fork-only, and kept out of nodes.py on purpose (see CLAUDE.md). Upstream sends
every optimization - the editor button, "optimize when workflow runs", context
segments, H3 Image - through one function, `nodes._optimizer_http_json`, and
this module hangs off that one place:

- `generate_local` answers instead of the HTTP call for the `gguf` format (a
  model loaded here with llama-cpp-python);
- `http_call` is the HTTP call itself: reasoning switched off, the two retries,
  the configured timeout, the optional unload afterwards;
- `strip_output` removes whatever reasoning still came back.

Around it: the settings these need (`fork_settings`), cancellation by request
id, and the routes for the model list, cancel and unload (`register_routes`).
Nothing here imports nodes.py; the settings are read from the file.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import functools
import inspect
import io
import json
import logging
import math
import os
import re
import threading
import time
import urllib.parse
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

import requests
import torch

import comfy.model_management
import comfy.utils
import folder_paths

from . import optimizer_guard

# `http_timeout` setting: a reasoning model behind a slow endpoint, or a large
# set of references, can legitimately run past any fixed number, and the user
# is the one who knows how long their server needs. `requests` applies it to the
# connect and to each read separately, so it is "no bytes for this long", not a
# cap on the whole exchange.
PROMPT_OPTIMIZER_TIMEOUT_SECONDS = 1200
PROMPT_OPTIMIZER_TIMEOUT_MIN_SECONDS = 10
PROMPT_OPTIMIZER_TIMEOUT_LIMIT_SECONDS = 7200
# Unloading is a management call to a server on the same machine, not a
# generation, so it gets a short timeout of its own.
PROMPT_OPTIMIZER_UNLOAD_TIMEOUT_SECONDS = 60
OPTIMIZER_FORMAT_OPENAI = "openai"
# OpenAI's Responses API. Same servers as `openai` but a different endpoint,
# payload and reply shape, which is why it is a format rather than a URL.
OPTIMIZER_FORMAT_RESPONSES = "responses"
OPTIMIZER_FORMAT_GEMINI = "gemini"
# Local text generation through a ComfyUI text encoder instead of an HTTP API:
# the `clip_model` file, which this pack loads on its own. (The older fork line
# also took an encoder wired to an `optimizer_clip` input; that was dropped.)
OPTIMIZER_FORMAT_CLIP = "clip"
# Local text generation through a GGUF model loaded by llama-cpp-python.
OPTIMIZER_FORMAT_GGUF = "gguf"
# Upstream's fourth format. It differs from `openai` only in asking Ollama to
# unload afterwards, which `remote_unload_after` does for LM Studio as well by
# probing the server, so it is read as `openai` with that setting on.
OPTIMIZER_FORMAT_OLLAMA_ALIAS = "ollama"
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
# A text encoder in ComfyUI's own safetensors format, loaded through
# `comfy.sd.load_clip`.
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
    parsed = urllib.parse.urlsplit(_strip_optimizer_endpoint(optimizer_guard.normalize_base_url(api_url)))
    base = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))
    lower = base.lower()
    for suffix in ("/api/v1", "/api/v0", "/v1beta", "/v1"):
        if lower.endswith(suffix):
            return base[: len(base) - len(suffix)].rstrip("/")
    return base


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
            response = optimizer_guard.http_request("POST", url, timeout_seconds, json=body, headers=dict(headers))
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
    window: tuple[float, float] | None = None,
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

    `window` is the `(start, end)` a Media Loader video was trimmed to
    (media_trim.py). Only that part is sampled, and the times and the duration
    returned are the window's own - counted from its start - because that is
    the clip the generation receives.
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
            offset = 0.0
            if window is not None:
                offset = max(0.0, float(window[0]))
                end = float(window[1]) if duration <= 0 else min(float(window[1]), duration)
                # A window past the end of the file (the file was replaced by
                # a shorter one) samples nothing rather than the wrong part.
                duration = max(0.0, end - offset)
                if duration <= 0:
                    return empty
            if duration > 0 and stream.time_base:
                for seconds in (offset + value for value in _optimizer_video_sample_times(duration, count)):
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
                        candidates.append((still[0], still[1], max(0.0, actual - offset)))
            if not candidates:
                container.seek(0)
                rate = float(stream.average_rate or 0) or 24.0
                stride = max(1, int(round(rate / OPTIMIZER_VIDEO_SAMPLE_RATE)))
                for index, frame in enumerate(container.decode(stream)):
                    if index % stride:
                        continue
                    if window is not None:
                        if index / rate < offset:
                            continue
                        if index / rate >= offset + duration:
                            break
                    still = _optimizer_video_still(frame, max_side)
                    if still is not None:
                        candidates.append((still[0], still[1], index / rate - offset))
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
# Muse Glimmer 1.5 / Muse Spark Open mark neither a tag nor a channel but a
# *recipient*: the turn is `<|start|>assistant to=self<|message|>` thought
# `<|eom|><|start|>assistant to=user<|message|>` answer `<|eot|>`. The template's
# generation prompt already ends in `<|start|>assistant`, and `<|eom|>` /
# `<|eot|>` are control tokens llama-cpp renders as nothing, so what actually
# comes back from a GGUF (measured on Muse-Glimmer-1.5-30B) is
# ` to=self<|message|>…<|start|>assistant to=user<|message|>prompt`. A reply
# only counts when it *begins* as a recipient block; `commentary` is the third
# recipient and, like `self`, is not the prompt.
_OPTIMIZER_RECIPIENT_OPEN = r"\A\s*(?:<\|start\|>\s*assistant\s*)?"
_OPTIMIZER_RECIPIENT_MARK = r"to=[\w.-]+\s*<\|message\|>"
_OPTIMIZER_FINAL_RECIPIENT_RE = re.compile(
    rf"{_OPTIMIZER_RECIPIENT_OPEN}(?={_OPTIMIZER_RECIPIENT_MARK}).*to=user\s*<\|message\|>", flags=re.I | re.S
)
_OPTIMIZER_OPEN_RECIPIENT_RE = re.compile(
    rf"{_OPTIMIZER_RECIPIENT_OPEN}to=(?!user\b)[\w.-]+\s*<\|message\|>", flags=re.I
)
_OPTIMIZER_TRAILING_TOKEN_RE = re.compile(
    r"<\|(?:return|end|endoftext|end_of_text|eot|im_end)\|>\s*\Z", flags=re.I
)


def _opens_with_thinking(text: Any) -> bool:
    """Whether the text begins inside a reasoning block.

    On a value `_strip_optimizer_output` has already worked through, this means
    the block was never closed: the model was still thinking when it ran out of
    tokens, so there is no prompt anywhere in it.
    """
    value = str(text or "").strip()
    return bool(
        _OPTIMIZER_OPEN_THINK_RE.match(value)
        or _OPTIMIZER_OPEN_CHANNEL_RE.match(value)
        or _OPTIMIZER_OPEN_RECIPIENT_RE.match(value)
    )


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
    value = _OPTIMIZER_FINAL_RECIPIENT_RE.sub("", value).strip()
    value = _OPTIMIZER_TRAILING_TOKEN_RE.sub("", value).strip()
    value = _OPTIMIZER_THINK_CLOSE_RE.sub("", value).strip()
    if _opens_with_thinking(value):
        # An unterminated block means the answer was cut off mid-thought, so
        # there is no prompt in here at all.
        return ""
    value = re.sub(r"^```(?:[a-zA-Z]*)\s*", "", value)
    value = re.sub(r"\s*```$", "", value)
    return value.strip()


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


def _is_muse_gguf_name(model_name: str) -> bool:
    """Meta's Muse Glimmer / Muse Spark Open: always reasons, and marks the thought by recipient."""
    lowered = os.path.basename(str(model_name or "").replace("\\", "/")).lower().replace("_", "-")
    return bool(re.search(r"muse-(?:glimmer|spark)", lowered))


OPTIMIZER_GGUF_FAMILY_GEMMA = "gemma"
OPTIMIZER_GGUF_FAMILY_MUSE = "muse"
# The one vision handler that renders the GGUF's *own* chat template instead of
# a family template baked into the class (llama-cpp-python 0.4.x; 0.4.11 is the
# first build that also loads the Muse Glimmer 1.5 projector).
OPTIMIZER_GGUF_TEMPLATE_HANDLER = "GenericMTMDChatHandler"


def _optimizer_gguf_family(model_name: str) -> str:
    """The model family that changes how a turn is built, or "" for the default (Qwen-style)."""
    if _is_gemma_gguf_name(model_name):
        return OPTIMIZER_GGUF_FAMILY_GEMMA
    if _is_muse_gguf_name(model_name):
        return OPTIMIZER_GGUF_FAMILY_MUSE
    return ""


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
    if _is_muse_gguf_name(model_name):
        # Only the model's own template knows the recipient format; any family
        # handler (the LLaVA fallback included) would render a prompt this
        # model was never trained on, so there is deliberately no second choice.
        return (OPTIMIZER_GGUF_TEMPLATE_HANDLER,)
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

    Muse Glimmer goes through `OPTIMIZER_GGUF_TEMPLATE_HANDLER`, which renders
    the GGUF's own template and passes `extra_template_arguments` to it: that is
    where its `reasoning_effort` rides. It has a depth, not a switch.
    """
    modules = _optimizer_gguf_handler_modules()
    candidates = _optimizer_gguf_handler_candidates(model_name)
    if OPTIMIZER_GGUF_TEMPLATE_HANDLER not in candidates:
        candidates = (*candidates, "Llava15ChatHandler")
    for name in candidates:
        handler = next((getattr(module, name) for module in modules if getattr(module, name, None) is not None), None)
        if handler is None:
            if name == OPTIMIZER_GGUF_TEMPLATE_HANDLER:
                logging.warning(
                    "MiniMax H3 Easy: this llama-cpp-python has no %s, which images with this model need; "
                    "update it, or serve the model over HTTP.", name,
                )
            continue
        if name == OPTIMIZER_GGUF_TEMPLATE_HANDLER:
            try:
                # `chat_format=None` is "use the template stored in the model".
                instance = handler(
                    chat_format=None, mmproj_path=mmproj_path, verbose=False,
                    extra_template_arguments={"reasoning_effort": OPTIMIZER_REASONING_EFFORT},
                )
            except Exception as exc:
                logging.warning("MiniMax H3 Easy: %s could not load the vision projector (%s).", name, exc)
                continue
            _optimizer_log("vision chat handler %s (reasoning_effort=%s)", name, OPTIMIZER_REASONING_EFFORT)
            return instance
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
    response = optimizer_guard.http_request(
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
    problem = optimizer_guard.destination_problem(root)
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
    except ValueError as exc:
        # The projector is opened on the first turn, not when the handler is
        # built, so a file this llama.cpp cannot read fails here - with a
        # message that names neither the cause nor a way out. Muse Glimmer 1.5
        # on a llama-cpp-python before 0.4.11 is the standing case.
        if "mtmd context" not in str(exc):
            raise
        raise ValueError(
            "This llama-cpp-python build cannot load the vision projector selected for this GGUF "
            "(its projector type is newer than the build). Set the vision projector to None to "
            "optimize without images, or update llama-cpp-python."
        ) from exc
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
    family: str,
    should_stop=None,
) -> str:
    """One llama-cpp turn with reasoning off and cancellation wired in.

    `family` is `_optimizer_gguf_family`.
    """
    # Qwen switches reasoning off with an inline token; Gemma has no equivalent
    # and relies on the handler flag plus the output cleanup, and to Muse the
    # token would be a literal line of the prompt. The optimizer's answer is
    # used as the prompt verbatim, so a thinking block is never wanted.
    text = user_text if family else f"/no_think\n{user_text}"
    if family == OPTIMIZER_GGUF_FAMILY_GEMMA:
        stop = ["<|turn>", "<|channel>", "<end_of_turn>", "<start_of_turn>"]
    elif family == OPTIMIZER_GGUF_FAMILY_MUSE:
        # The turn ends on `<|eot|>`, which the GGUF marks end-of-generation, so
        # llama-cpp stops there by itself. Nothing may be added: `<|start|>` and
        # `<|eom|>` are what separates the thought from the prompt, and a stop
        # on either ends the run before the prompt begins.
        stop = []
    else:
        stop = ["<|im_end|>", "<|im_start|>"]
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
    family = _optimizer_gguf_family(str(settings.get("gguf_model") or ""))
    length = min(int(settings.get("local_max_length") or PROMPT_OPTIMIZER_CLIP_MAX_LENGTH), OPTIMIZER_CLIP_DESCRIBE_LENGTH)
    if family:
        # (Muse always reasons too: `low` is its shallowest depth, not none.)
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
        lines = _optimizer_gguf_describe_each(llm, describable, family, length, should_stop)
    except _OptimizerCancelled:
        _optimizer_gguf_release()
        raise
    _optimizer_log("described %d of %d connected media in %.1fs", len(lines), len(describable), time.perf_counter() - started)
    return "\n".join(lines), len(lines)


def _optimizer_gguf_describe_each(llm, describable, family: str, length: int, should_stop) -> list[str]:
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
        request = str(item.get("request") or "") or (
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
                llm, OPTIMIZER_CLIP_DESCRIBE_SYSTEM, request, parts, budget, family, should_stop,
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
                    llm, OPTIMIZER_CLIP_DESCRIBE_SYSTEM, request, parts, budget, family, should_stop,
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
    # Text parts stay in place: they are the notes that say which stills are
    # one video (`video_still_parts`).
    attached = [part for part in (media_parts or []) if part.get("type") in ("image_url", "text")]
    images = [part for part in attached if part.get("type") == "image_url"]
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
    # Without images the notes describe nothing.
    attached = attached if images else []
    family = _optimizer_gguf_family(str(settings.get("gguf_model") or ""))
    user_text = f"=== CONNECTED MEDIA ===\n{context.strip()}\n\n=== USER PROMPT ===\n{user_prompt}" if context.strip() else user_prompt
    max_tokens = int(settings.get("local_max_length") or PROMPT_OPTIMIZER_CLIP_MAX_LENGTH)
    _optimizer_log("generating (max_tokens=%d, images=%d)...", max_tokens, len(images))
    try:
        text = _optimizer_gguf_chat(llm, system_prompt, user_text, attached, max_tokens, family, should_stop)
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
            image = comfy.utils.common_upscale(
                image.movedim(-1, 1), width, height, "bilinear", "disabled",
            ).movedim(1, -1)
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
    """Rewrite a prompt with a ComfyUI text encoder.

    This mirrors ComfyUI's built-in Generate Text node: tokenize, generate,
    decode. Only encoders whose model implements text generation (Gemma and
    similar LLM-backed encoders) support this; a plain CLIP raises instead of
    silently returning nothing. Sampling is disabled so re-running a workflow
    with an unchanged prompt returns the same text.
    """
    if clip is None:
        raise ValueError("Select a text encoder in the prompt optimization settings")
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
    generate_started = time.perf_counter()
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
            "The selected text encoder cannot generate text. Use an LLM-backed encoder "
            f"such as Gemma, or select an HTTP API format instead ({type(exc).__name__}: {exc})."
        ) from exc
    finally:
        _optimizer_clip_after_generate()
    # comfy's `generate` reports nothing, and it is several times slower than
    # llama-cpp on the same weights: without this line a slow run looks hung.
    elapsed = time.perf_counter() - generate_started
    try:
        produced = int(generated.shape[-1]) if hasattr(generated, "shape") else len(generated)
    except Exception:
        produced = 0
    if produced > 0:
        _optimizer_log(
            "generated %d tokens in %.1fs (%.1f tok/s; the limit is %d)",
            produced, elapsed, produced / max(elapsed, 1e-6), length,
        )
    result = _strip_optimizer_output(clip.decode(generated))
    if not result:
        raise ValueError("The text encoder returned an empty prompt")
    return result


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


# Where the `clip_model` setting looks. `text_encoders` is ComfyUI's category
# (an `extra_model_paths.yaml` key of `clip` is its old name and lands there
# too); `prompt_expansion` is where some installs keep LLM-style encoders.
OPTIMIZER_CLIP_CATEGORIES = ("text_encoders", "prompt_expansion")


def _optimizer_clip_files() -> dict[str, str]:
    """Loader name -> category, for every safetensors text encoder ComfyUI lists.

    A name found in two categories keeps the first, which is also the order
    `_optimizer_clip_path` resolves it in.
    """
    found: dict[str, str] = {}
    for category in OPTIMIZER_CLIP_CATEGORIES:
        if not _category_paths(category):
            continue
        try:
            names = folder_paths.get_filename_list(category)
        except Exception:
            continue
        for name in names:
            if str(name).lower().endswith(OPTIMIZER_CLIP_EXTENSIONS):
                found.setdefault(str(name), category)
    return found


def _optimizer_clip_catalog() -> list[str]:
    return sorted(_optimizer_clip_files())


def _optimizer_clip_path(name: str) -> str:
    for category in OPTIMIZER_CLIP_CATEGORIES:
        if not _category_paths(category):
            continue
        try:
            path = folder_paths.get_full_path(category, name)
        except Exception:
            path = None
        if path:
            return path
    return ""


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
    path = _optimizer_clip_path(requested)
    if not path:
        raise ValueError(
            f"Text encoder not found under {' or '.join(OPTIMIZER_CLIP_CATEGORIES)}: {requested}"
        )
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
        # Upstream sizes these for an API; a local encoder gets the fork's 1 MP cap.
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
    """One describe pass per attached asset, returned as one text block.

    The assets arrive as request parts (`_attached_media_items`), which are
    decoded back into the tensors comfy tokenizes.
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
        request = str(item.get("request") or "") or (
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
    system_prompt: str,
    user_prompt: str,
    media_parts: Sequence[Mapping[str, Any]],
    should_stop,
    request_id: str,
) -> str:
    """Optimize with the `clip_model` text encoder.

    Always the two-stage shape: one describe pass per attached image, then a
    text-only final pass. A text encoder has one slot per modality, so a whole
    reference set in one request is lossy (one shared image batch, mismatched
    sizes stretched).

    `request_id` is set for an editor request and empty while a node executes.
    The two differ in who owns comfy's model management and its interrupt flag.
    """
    editor = bool(request_id)
    if editor:
        # comfy's model management has no lock of its own: loading a model from
        # this thread while the executor is moving its own would race over the
        # same VRAM bookkeeping.
        if _optimizer_clip_workflow_running():
            raise ValueError("ComfyUI is running a workflow. Optimize again when it has finished.")
        # The Cancel button sets this flag even when nothing is running, and it
        # then stays up until the next workflow resets it - or until our first
        # kernel trips over it. Nothing is running (checked above), so it is stale.
        comfy.model_management.interrupt_current_processing(False)
    started = time.perf_counter()
    max_length = int(settings.get("local_max_length") or PROMPT_OPTIMIZER_CLIP_MAX_LENGTH)
    items = _attached_media_items(media_parts)
    _optimizer_clip_set_active(request_id)
    try:
        # The executor runs nodes under inference_mode, and a model loaded under
        # one mode is not usable under the other, so both callers use it.
        with torch.inference_mode():
            clip = _optimizer_clip_model(settings)
            _optimizer_log(
                "optimizing the prompt with text encoder %s (guide=%d chars, images=%d)",
                str(settings.get("clip_model") or ""), len(system_prompt), len(items),
            )
            # During execution comfy's own progress hook and interrupt apply.
            with _optimizer_clip_cancel_hook(should_stop if editor else None):
                described, count = _optimizer_clip_part_descriptions(clip, items, max_length, should_stop)
                if count:
                    described = _DESCRIBED_MEDIA_HEADER + described
                if count < len(items):
                    # An encoder file without its vision tower, for one. The
                    # prompt writer must hear that media existed and went
                    # unread, or it writes as if nothing had been attached.
                    described = (described + "\n" if described else "") + (
                        f"{len(items) - count} of the {len(items)} attached media could not be read by this "
                        "model. Do not describe or invent their content; keep their reference tags and rely "
                        "on the user prompt alone for them."
                    )
                _optimizer_log("writing the final prompt (descriptions=%d)...", count)
                text = _optimizer_clip_generate(clip, system_prompt, user_prompt, max_length, None, described)
    except comfy.model_management.InterruptProcessingException as exc:
        # A BaseException, so a route's `except Exception` never sees it.
        _optimizer_clip_release()
        if not editor:
            # ComfyUI's Cancel during a run: its to handle.
            raise
        if should_stop():
            raise _OptimizerCancelled("Prompt optimization was cancelled") from exc
        raise ValueError("ComfyUI's interrupt stopped the text encoder. Press the optimize button again.") from exc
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


# --------------------------------------------------------------------------- #
# What nodes.py calls. Everything above is the fork's backend code as it was;
# everything below is how it meets upstream's optimizer.
# --------------------------------------------------------------------------- #


def _category_paths(category: str) -> list[str]:
    """A ComfyUI model category's folders, without assuming it is registered."""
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


def _flag(value: Any, fallback: bool = False) -> bool:
    if value is None:
        return fallback
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def canonical_format(source: Mapping[str, Any] | None) -> str:
    """The stored `api_format` as one of OPTIMIZER_FORMATS."""
    value = str((source or {}).get("api_format") or OPTIMIZER_FORMAT_OPENAI).strip().lower()
    if value == OPTIMIZER_FORMAT_OLLAMA_ALIAS:
        return OPTIMIZER_FORMAT_OPENAI
    return value if value in OPTIMIZER_FORMATS else OPTIMIZER_FORMAT_OPENAI


def fork_settings(source: Mapping[str, Any] | None) -> dict[str, Any]:
    """This module's keys of a settings mapping, normalized.

    Merged into upstream's `_normalize_prompt_optimizer_config`, which writes
    only the keys it returns: without that hook a save drops all of these.
    """
    source = source if isinstance(source, Mapping) else {}

    def integer(key: str, fallback: int, low: int, high: int) -> int:
        raw = source.get(key)
        try:
            value = int(float(fallback if raw is None else raw))
        except (TypeError, ValueError):
            value = fallback
        return min(high, max(low, value))

    # A file that still says `ollama` asked for the unload upstream did by
    # default; anything else has to opt in.
    was_ollama = str(source.get("api_format") or "").strip().lower() == OPTIMIZER_FORMAT_OLLAMA_ALIAS
    ollama_default = was_ollama and _flag(source.get("unload_ollama_after_optimize"), True)
    return {
        "remote_unload_after": _flag(source.get("remote_unload_after"), ollama_default),
        "http_timeout": integer(
            "http_timeout", PROMPT_OPTIMIZER_TIMEOUT_SECONDS,
            PROMPT_OPTIMIZER_TIMEOUT_MIN_SECONDS, PROMPT_OPTIMIZER_TIMEOUT_LIMIT_SECONDS,
        ),
        "local_max_length": integer(
            "local_max_length", PROMPT_OPTIMIZER_CLIP_MAX_LENGTH,
            PROMPT_OPTIMIZER_CLIP_MIN_LENGTH, PROMPT_OPTIMIZER_CLIP_LENGTH_LIMIT,
        ),
        "gguf_model": str(source.get("gguf_model") or "").strip(),
        "gguf_mmproj": str(source.get("gguf_mmproj") or OPTIMIZER_GGUF_MMPROJ_AUTO).strip() or OPTIMIZER_GGUF_MMPROJ_AUTO,
        "gguf_context": integer(
            "gguf_context", OPTIMIZER_GGUF_CONTEXT, OPTIMIZER_GGUF_CONTEXT_MIN, OPTIMIZER_GGUF_CONTEXT_LIMIT,
        ),
        "gguf_gpu_layers": integer("gguf_gpu_layers", OPTIMIZER_GGUF_GPU_LAYERS, -1, 1024),
        "gguf_unload_after": _flag(source.get("gguf_unload_after")),
        "gguf_describe_media": _flag(source.get("gguf_describe_media")),
        "clip_model": str(source.get("clip_model") or "").strip(),
        "clip_unload_after": _flag(source.get("clip_unload_after")),
        "video_sample": (
            str(source.get("video_sample") or "").strip().lower()
            if str(source.get("video_sample") or "").strip().lower() in OPTIMIZER_VIDEO_SAMPLES
            else OPTIMIZER_VIDEO_SAMPLE_DEFAULT
        ),
    }


def stored_settings() -> dict[str, Any]:
    """Format, endpoint and this module's keys as the file has them now."""
    path = os.path.join(os.path.dirname(os.path.realpath(__file__)), optimizer_guard.CONFIG_FILENAME)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError):
        payload = None
    source = payload if isinstance(payload, Mapping) else {}
    return {
        "api_format": canonical_format(source),
        "api_url": str(source.get("api_url") or "").strip(),
        "api_key": str(source.get("api_key") or ""),
        "model": str(source.get("model") or "").strip(),
        **fork_settings(source),
    }


def uses_api_endpoint(api_format: Any) -> bool:
    """Whether this format sends a request to `api_url` at all."""
    return str(api_format or "").strip().lower() not in OPTIMIZER_LOCAL_FORMATS


def local_settings_complete(api_format: Any) -> bool:
    """`_prompt_optimizer_settings_complete` for a format with no URL or key."""
    api_format = str(api_format or "").strip().lower()
    if api_format == OPTIMIZER_FORMAT_GGUF:
        return bool(stored_settings()["gguf_model"])
    if api_format == OPTIMIZER_FORMAT_CLIP:
        return bool(stored_settings()["clip_model"])
    return False


def strip_output(text: Any) -> str:
    return _strip_optimizer_output(text)


# The request an optimization belongs to, so a cancel can find it. Set by
# `cancellable` in the route's task; `asyncio.to_thread` carries it into the
# worker. Empty during a workflow run, where ComfyUI's own interrupt applies.
_REQUEST_ID: contextvars.ContextVar[str] = contextvars.ContextVar("minimax_h3_optimizer_request", default="")


def _should_stop():
    request_id = _REQUEST_ID.get()
    if request_id:
        return lambda: _optimizer_is_cancelled(request_id)
    # Not the editor: this is a node executing, and the Cancel button's flag is
    # the user's way to stop it. It is not consulted for an editor request,
    # because it can be left raised from a cancel pressed with nothing running.
    return comfy.model_management.processing_interrupted


def http_call(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    api_format: str,
    api_url: str,
    api_key: str,
    model: str,
) -> Any:
    """The optimizer's HTTP request, returning the decoded JSON reply.

    Replaces the request in upstream's `_optimizer_http_json`: reasoning is
    switched off (and the request retried without the switch where the server
    rejects it), a rejected image format is retried as JPEG, the timeout is the
    `http_timeout` setting for every caller, and the model is unloaded
    afterwards when `remote_unload_after` says so.
    """
    settings = stored_settings()
    request_id = _REQUEST_ID.get()
    _optimizer_raise_if_cancelled(request_id)
    try:
        data = _optimizer_http_post(
            url, headers, payload, _optimizer_thinking_off_payload(api_format), _optimizer_http_timeout(settings),
        )
    finally:
        if settings["remote_unload_after"]:
            _optimizer_auto_remote_unload(api_url, api_key, model, api_format)
    # The blocking request cannot be interrupted, so an answer that arrives
    # after a cancel is thrown away instead.
    _optimizer_raise_if_cancelled(request_id)
    return data


# Neither llama-cpp nor a comfy text encoder is re-entrant, and upstream
# optimizes context segments several at a time. One generation runs; the others
# wait their turn.
_OPTIMIZER_LOCAL_RUN_LOCK = threading.Lock()
# Put in front of per-image descriptions when they stand in for the images.
_DESCRIBED_MEDIA_HEADER = (
    "The media attached to this request are given below as text descriptions, "
    "in the order they were attached.\n"
)


# A reference video reaches a chat API or a local model as stills, and upstream
# hands the backends one flat list of parts with nothing to say which belong
# together. So the stills are preceded by a text part that says it: several
# frames of one clip are otherwise indistinguishable from several unrelated
# images. The fixed opening is also how `_attached_media_items` finds the group
# again for the local backends.
OPTIMIZER_VIDEO_NOTE_PREFIX = "[Reference video"
OPTIMIZER_VIDEO_NOTE = (
    OPTIMIZER_VIDEO_NOTE_PREFIX + "{label}] The next {count} images are frames sampled from this one video "
    "{detail}. They are not separate references: read them as one clip, including the action and camera "
    "movement they show."
)
_OPTIMIZER_VIDEO_NOTE_RE = re.compile(
    re.escape(OPTIMIZER_VIDEO_NOTE_PREFIX) + r"(?P<label>[^\]]*)\] The next (?P<count>\d+) images"
)
_OPTIMIZER_TEXT_PART_TYPES = ("text", "input_text")
_OPTIMIZER_IMAGE_PART_TYPES = ("image_url", "input_image")


def video_still_parts(
    path: str, api_format: str, tag: str = "", window: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """A reference video as a note plus sampled stills, for a format with no video part.

    Called from upstream's `_optimizer_media_parts` for every format but
    Gemini, which takes the file whole. Returns [] when nothing could be
    sampled, which leaves the video out exactly as upstream did.
    """
    shape = OPTIMIZER_FORMAT_RESPONSES if api_format == OPTIMIZER_FORMAT_RESPONSES else OPTIMIZER_FORMAT_OPENAI
    stills, times, duration = _optimizer_video_still_parts(
        path, stored_settings()["video_sample"], api_format=shape, window=window,
    )
    if not stills:
        return []
    label = f" {tag.strip()}" if str(tag or "").strip() else ""
    note = OPTIMIZER_VIDEO_NOTE.format(
        label=label, count=len(stills), detail=_optimizer_video_sample_detail(times, duration),
    )
    text_type = "input_text" if shape == OPTIMIZER_FORMAT_RESPONSES else "text"
    return [{"type": text_type, "text": note}, *stills]


def _attached_media_items(media_parts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Upstream's flat list of parts as one describable item per reference.

    An image is an item of its own; a video note and the stills it announces
    are one item, which carries the note as the describe request.
    """
    items: list[dict[str, Any]] = []
    images = videos = 0
    index = 0
    parts = [part for part in media_parts if isinstance(part, Mapping)]
    while index < len(parts):
        part = parts[index]
        index += 1
        if part.get("type") in _OPTIMIZER_TEXT_PART_TYPES:
            match = _OPTIMIZER_VIDEO_NOTE_RE.match(str(part.get("text") or ""))
            if not match:
                continue
            stills = []
            while index < len(parts) and len(stills) < int(match.group("count")) and parts[index].get("type") == "image_url":
                stills.append(dict(parts[index]))
                index += 1
            videos += 1
            items.append({
                "type": "video",
                "tag": match.group("label").strip() or f"Attached video {videos}",
                "parts": stills,
                "sampled": True,
                "request": "Describe this reference video. " + str(part.get("text")),
            })
        elif part.get("type") == "image_url":
            images += 1
            items.append({"type": "image", "tag": f"Attached image {images}", "parts": [dict(part)]})
    return items


def generate_local(
    api_format: str,
    system_prompt: str,
    user_prompt: str,
    media_parts: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Answer an optimizer request with a model this process loads itself.

    Same contract as the HTTP call it stands in for: the system prompt, the
    user prompt and OpenAI-shaped image parts in, the rewritten prompt out.
    """
    api_format = str(api_format or "").strip().lower()
    if api_format not in OPTIMIZER_LOCAL_FORMATS:
        raise ValueError(f"Unsupported local prompt optimization format: {api_format}")
    settings = stored_settings()
    should_stop = _should_stop()
    parts = [dict(part) for part in (media_parts or []) if isinstance(part, Mapping)]
    with _OPTIMIZER_LOCAL_RUN_LOCK:
        if should_stop():
            raise _OptimizerCancelled("Prompt optimization was cancelled")
        if api_format == OPTIMIZER_FORMAT_CLIP:
            # Held for the whole run, so the unload button cannot take the
            # weights from under it.
            _optimizer_clip_hold(1)
            try:
                return _optimizer_clip_json(settings, system_prompt, user_prompt, parts, should_stop, _REQUEST_ID.get())
            finally:
                _optimizer_clip_hold(-1)
        # Held across the describe pass and the final pass together, so an
        # unload pressed in between is refused instead of freeing a model that
        # is about to be used again.
        _optimizer_gguf_hold(1)
        try:
            items = _attached_media_items(parts)
            describe = bool(settings["gguf_describe_media"]) and bool(items)
            described = ""
            if describe:
                described, count = _optimizer_gguf_describe(settings, items, should_stop)
                if not count:
                    # Carrying on would write the prompt with no media and no
                    # description of it. Attach the images instead.
                    logging.warning(
                        "MiniMax H3 Easy: the describe pass produced no descriptions; "
                        "attaching the media to the prompt request instead."
                    )
                    describe = False
            if describe:
                described = _DESCRIBED_MEDIA_HEADER + described
            return _optimizer_gguf_json(
                settings, system_prompt, user_prompt, [] if describe else parts, should_stop, described, describe,
            )
        finally:
            _optimizer_gguf_hold(-1)


def cancellable(handler):
    """Give a route handler a request id, so `prompt_optimize_cancel` can stop it.

    The id comes from the editor (`request_id` in the body); the handler itself
    is upstream's and knows nothing about it. Its own `except Exception` turns
    a cancelled run into a 500, so the answer is corrected here.
    """

    @functools.wraps(handler)
    async def wrapped(request):
        from aiohttp import web

        try:
            payload = await request.json()
        except Exception:
            payload = None
        request_id = str(payload.get("request_id") or "") if isinstance(payload, Mapping) else ""
        request_id = request_id or uuid.uuid4().hex
        token = _REQUEST_ID.set(request_id)
        try:
            response = await handler(request)
            if _optimizer_is_cancelled(request_id):
                _optimizer_log("prompt optimization cancelled")
                return web.json_response(
                    {"ok": False, "cancelled": True, "error": "Prompt optimization was cancelled"}, status=409,
                )
            return response
        except asyncio.CancelledError:
            # The editor went away. Stop the work the way an explicit cancel
            # would; the worker thread frees the model itself when it sees it.
            _optimizer_cancel(request_id)
            raise
        finally:
            # The id is not forgotten here: context segments arrive as several
            # requests under one id, and the ones still waiting must see the
            # cancel too. The registry is capped, so a spent id just ages out.
            _REQUEST_ID.reset(token)

    return wrapped


def register_routes(routes) -> None:
    """The routes this module owns. Each one starts with `optimizer_guard.refusal`."""
    from aiohttp import web

    @routes.get("/minimax_h3_easy/gguf_models")
    async def _gguf_models_get(request):
        denied = optimizer_guard.refusal(request)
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

    @routes.get("/minimax_h3_easy/clip_models")
    async def _clip_models_get(request):
        denied = optimizer_guard.refusal(request)
        if denied is not None:
            return denied
        try:
            return web.json_response({"ok": True, "models": await asyncio.to_thread(_optimizer_clip_catalog)})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.post("/minimax_h3_easy/prompt_optimizer_unload")
    async def _prompt_optimizer_unload(request):
        """Free the model the configured backend is holding.

        For `gguf` that is this process's own cache; for the two OpenAI-shaped
        formats it is a request to LM Studio's or Ollama's management route.
        Gemini is a cloud endpoint with nothing to free.
        """
        denied = optimizer_guard.refusal(request)
        if denied is not None:
            return denied
        try:
            settings = stored_settings()
            api_format = settings["api_format"]
            if api_format in OPTIMIZER_LOCAL_FORMATS:
                # Freeing the weights blocks, so it stays off the event loop.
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
                return web.json_response({"ok": False, "error": "This backend has no model to unload"}, status=400)
            if not settings["api_url"]:
                return web.json_response({"ok": False, "error": "Set the API URL in the settings first"}, status=400)
            count, detail = await asyncio.to_thread(_optimizer_remote_unload, settings)
            return web.json_response({"ok": True, "unloaded": count > 0, "detail": detail})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.post("/minimax_h3_easy/prompt_optimize_cancel")
    async def _prompt_optimize_cancel(request):
        denied = optimizer_guard.refusal(request)
        if denied is not None:
            return denied
        try:
            payload = await request.json()
            request_id = str((payload or {}).get("request_id") or "")
            if not _optimizer_cancel(request_id):
                return web.json_response({"ok": False, "error": "A request id is required"}, status=400)
            _optimizer_log("cancel requested for prompt optimization %s", request_id)
            # The GGUF loop polls the registry between tokens; a text encoder
            # run is stopped through comfy's interrupt, which its next op checks.
            if _optimizer_clip_interrupt(request_id):
                _optimizer_log("interrupting the text encoder")
            return web.json_response({"ok": True})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)
