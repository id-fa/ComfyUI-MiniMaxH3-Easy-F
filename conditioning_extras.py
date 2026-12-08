"""Fork additions to how the main node builds its conditioning.

Fork-only, imported by nodes.py; imports nothing from it. Three features:

- an `aspect_ratio_override` socket of any type, snapped to one of the node's
  aspect ratios (`override_aspect_ratio`);
- LoRA trigger words, inserted into the prompt right before it is conditioned
  on (`insert_trigger_words`);
- per-image padding: an image may be padded out to the frame instead of being
  cropped to it (`fit_image`, `media_fit_settings`, `keyframe_fits`,
  `padded_reference_size`).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping
from typing import Any

import torch

from comfy_extras import nodes_minimax_h3 as h3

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


def insert_trigger_words(prompt: str, value: Any) -> str:
    """The prompt with the `trigger_words` input's entries it does not already contain.

    Called after every optimizer pass and right before the prompt is
    conditioned on. An optimizer that saw the words could reword or drop them,
    and whatever is reported back to the editor must stay free of them: a
    trigger baked into the saved prompt outlives the LoRA it belonged to. So
    the caller keeps the untouched prompt for reporting and conditions on this.
    """
    trigger_words = _trigger_word_list(value)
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


MEDIA_FIT_DEFAULT = (MEDIA_FIT_NONE, MEDIA_ALIGN_CENTER)


def media_fit_settings(kwargs: Mapping[str, Any], max_media: int) -> dict[int, tuple[str, str]]:
    """(fit, align) by media input index, from the hidden `media_fit_N` / `media_align_N` pairs.

    The index is `_MediaInput.input_index`, so it means the same thing for
    virtual links, a Media Bridge and a Media Loader. Only padded inputs are
    listed; everything else keeps the upstream framing.
    """
    settings: dict[int, tuple[str, str]] = {}
    for index in range(1, int(max_media) + 1):
        fit = str(kwargs.get(f"media_fit_{index}") or "")
        if fit not in (MEDIA_FIT_PAD, MEDIA_FIT_PAD_BLUR):
            continue
        align = str(kwargs.get(f"media_align_{index}") or MEDIA_ALIGN_CENTER)
        settings[index] = (fit, align if align in MEDIA_ALIGNS else MEDIA_ALIGN_CENTER)
    return settings


def padded_reference_size(image_w: int, image_h: int, canvas_w: int, canvas_h: int) -> tuple[int, int]:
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


def fit_image(source: torch.Tensor, width: int, height: int, fit: str = MEDIA_FIT_NONE, align: str = MEDIA_ALIGN_CENTER) -> torch.Tensor:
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


def keyframe_fits(items, role_is_last: bool, media_fits: Mapping[int, tuple[str, str]]):
    """(first frame fit, last frame fit) for image mode.

    The setting belongs to the image, so it follows it into whichever frame the
    keyframe role puts it in. Mirrors `MiniMaxH3Easy._keyframes`: one image is
    the first frame unless the role says last; two images swap under that role.
    """
    images = [item for item in items if getattr(item, "media_type", "") == "image"]
    fits = [media_fits.get(int(item.input_index), MEDIA_FIT_DEFAULT) for item in images[:2]]
    if not fits:
        return MEDIA_FIT_DEFAULT, MEDIA_FIT_DEFAULT
    if len(fits) == 1:
        return (MEDIA_FIT_DEFAULT, fits[0]) if role_is_last else (fits[0], MEDIA_FIT_DEFAULT)
    return (fits[1], fits[0]) if role_is_last else (fits[0], fits[1])


_ASPECT_PAIR_RE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*[:x×*/／：]\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


def _positive_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


def _aspect_value_ratio(value: Any) -> float | None:
    """Width / height of whatever is wired into `aspect_ratio_override`, or None."""
    number = _positive_number(value)
    if number is not None:
        return number
    if isinstance(value, str):
        # Anchored at the start only, so a selector label such as
        # "16:9 (Widescreen)" reads as 16:9.
        match = _ASPECT_PAIR_RE.match(value)
        if match:
            width, height = float(match.group(1)), float(match.group(2))
            return width / height if width > 0 and height > 0 else None
        try:
            return _positive_number(float(value.strip()))
        except ValueError:
            return None
    if isinstance(value, torch.Tensor):
        # IMAGE is [B, H, W, C], MASK is [B, H, W].
        if value.ndim not in (3, 4):
            return None
        height, width = int(value.shape[1]), int(value.shape[2])
        return width / height if width > 0 and height > 0 else None
    if isinstance(value, Mapping):
        samples = value.get("samples")
        if isinstance(samples, torch.Tensor) and samples.ndim >= 3:
            # LATENT: the last two dimensions are height and width.
            height, width = int(samples.shape[-2]), int(samples.shape[-1])
            return width / height if width > 0 and height > 0 else None
        width, height = _positive_number(value.get("width")), _positive_number(value.get("height"))
        return width / height if width and height else None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        width, height = _positive_number(value[0]), _positive_number(value[1])
        return width / height if width and height else None
    get_dimensions = getattr(value, "get_dimensions", None)
    if callable(get_dimensions):
        # VIDEO.
        dimensions = get_dimensions()
        return _aspect_value_ratio(tuple(dimensions)) if isinstance(dimensions, (list, tuple)) else None
    return None


def override_aspect_ratio(aspect_ratio: str, value: Any, presets: Mapping[str, tuple[int, int]]) -> str:
    """The `aspect_ratio` to use, given what is wired into `aspect_ratio_override`.

    Nothing wired keeps the widget's value. Anything else is read as a width /
    height ratio - "16:9", "16:9 (Widescreen)", "1280x720", a number, a
    (width, height) pair, an IMAGE / MASK / LATENT / VIDEO - and snapped to the
    nearest of `presets` (the node's own list, passed in because fork modules
    do not import nodes.py). The result is always a preset name: the H3
    context and the nodes that read it look the name up and know no others.
    """
    if value is None:
        return aspect_ratio
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return aspect_ratio
        if text in presets:
            return text
    ratio = _aspect_value_ratio(value)
    if ratio is None:
        shown = repr(value) if isinstance(value, (str, int, float, list, tuple)) else type(value).__name__
        raise ValueError(
            f"aspect_ratio_override: cannot read an aspect ratio from {shown}. "
            "Connect a ratio such as \"16:9\", a width/height number, a (width, height) pair, "
            "or an image, mask, latent or video."
        )
    nearest = min(
        presets,
        key=lambda name: abs(math.log(ratio / (presets[name][0] / presets[name][1]))),
    )
    if nearest != aspect_ratio:
        logging.info("MiniMax H3 Easy: aspect ratio overridden to %s (input ratio %.4f)", nearest, ratio)
    return nearest


def is_main_node_only_input(name: str) -> bool:
    """Whether an optional input is one the fork added to the main node alone.

    The Selected Video Context node builds its inputs from the main node's and
    has its own `generate`, which reads none of these; without this filter it
    would show a trigger-words socket that does nothing.
    """
    name = str(name or "")
    return name in ("trigger_words", "aspect_ratio_override", "prompt_optimizer_force", "prompt_tab_label") or bool(
        re.fullmatch(r"media_(?:fit|align)_\d+", name)
    )

