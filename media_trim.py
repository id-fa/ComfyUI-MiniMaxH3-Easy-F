"""Fork-only: a Media Loader video cut down to a window of at most 15 seconds,
and / or scaled down while it is decoded.

Both are chosen in the editor (`web/minimax_h3_easy_f_trim.js`, opened by
double-clicking a video's thumbnail), kept in properties of the loader node, and
written into the `media_state` JSON of the prompt at queue time as keys on the
video's entry:

    {"videos": [{"filename": "clip.mp4", "trim": [12.4, 21.0], "scale": 1280}]}

Upstream's `_media_loader_normalize_state` keeps only the keys it knows, so the
edits are read here from the same string, separately (`edits_from_state`), and
`_media_loader_load_video` decodes just that window at that size
(`video_components`).

Seconds, not frames: the editor previews the file in a <video> element, which
knows time and not the frame rate. `scale` is the longest side in pixels that
the frames may have; a video that is already smaller is left alone.

Must not import nodes.py.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import torch

# Duplicated in web/minimax_h3_easy_f_trim.js. This side is authoritative: a
# longer window is cut to this length from its start, whatever sent it.
MAX_TRIM_SECONDS = 15.0

# The longest side a `scale` may ask for. Below the minimum nothing useful is
# left of a frame; the maximum only keeps a nonsense value out of the arithmetic.
MIN_SCALE_SIDE = 64
MAX_SCALE_SIDE = 8192


class VideoEdit(NamedTuple):
    """What the editor stored for one video. Either part may be None."""

    trim: tuple[float, float] | None = None
    scale: int | None = None


def normalize_trim(value: Any) -> tuple[float, float] | None:
    """`(start, end)` in seconds from `[start, end]` / `{"start":, "end":}`, or None.

    None means "the whole file", which is also what anything malformed gets:
    a trim that cannot be read must not turn into an empty video.
    """
    if isinstance(value, Mapping):
        value = (value.get("start"), value.get("end"))
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        start, end = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(start) and math.isfinite(end)):
        return None
    start = max(0.0, start)
    end = min(end, start + MAX_TRIM_SECONDS)
    if end <= start:
        return None
    return round(start, 3), round(end, 3)


def normalize_scale(value: Any) -> int | None:
    """The longest side in pixels, or None for "as the file is"."""
    if isinstance(value, bool):
        return None
    try:
        side = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(side) or side < 1:
        return None
    return int(min(max(round(side), MIN_SCALE_SIDE), MAX_SCALE_SIDE))


def scaled_size(width: int, height: int, max_side: int | None) -> tuple[int, int]:
    """`(width, height)` of a frame held to `max_side`. Never larger than it was.

    Both sides come out even, which every video encoder downstream wants.
    Mirrored in the editor (`scaledSize`) for the size it announces.
    """
    longest = max(width, height)
    if not max_side or longest <= max_side:
        return width, height
    ratio = max_side / longest

    def even(side: int) -> int:
        return max(2, int(round(side * ratio / 2)) * 2)

    return even(width), even(height)


def _filename(raw: Any) -> str:
    # The spelling upstream's `_media_loader_normalize_state` settles on, so the
    # lookup in `load` cannot miss over a backslash.
    name = str(raw or "").strip().replace("\\", "/")
    return "/".join(part for part in name.split("/") if part and part != ".")


def edits_from_state(media_state: Any) -> dict[str, VideoEdit]:
    """Trim window and scale by video filename, from a Media Loader's `media_state`."""
    value = media_state
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return {}
    if not isinstance(value, Mapping):
        return {}
    entries = value.get("videos")
    if not isinstance(entries, list):
        return {}
    edits: dict[str, VideoEdit] = {}
    for raw in entries:
        if not isinstance(raw, Mapping):
            continue
        edit = VideoEdit(normalize_trim(raw.get("trim")), normalize_scale(raw.get("scale")))
        name = _filename(raw.get("filename"))
        if name and name not in edits and (edit.trim is not None or edit.scale is not None):
            edits[name] = edit
    return edits


def _shrink_frame(img: Any, max_side: int) -> Any:
    """One decoded frame (H, W, C: float, or 8 bit) held to `max_side`."""
    if not isinstance(img, np.ndarray) or img.ndim != 3:
        return img
    if img.dtype != np.uint8 and img.dtype.kind != "f":
        return img
    height, width = img.shape[:2]
    new_width, new_height = scaled_size(width, height, max_side)
    if (new_width, new_height) == (width, height):
        return img
    frame = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0)
    # "area" averages the pixels each new one covers: no ringing, and nothing
    # leaves the range the frame came in.
    small = torch.nn.functional.interpolate(frame.float(), size=(new_height, new_width), mode="area")
    if img.dtype == np.uint8:
        small = small.round().clamp(0, 255)
    return small.squeeze(0).permute(1, 2, 0).to(frame.dtype).contiguous().numpy()


def _shrinking(video_from_file, max_side: int):
    """`video_from_file`, with every frame shrunk the moment it is decoded.

    ComfyUI collects a video as one float tensor of all its frames; fifteen
    seconds of 4K is some 36 GB that way, whatever the frames are resized to
    afterwards. `_decode_frames` is the generator its `get_components` drains,
    one array per frame, already rotated the way the file is displayed - so
    wrapping it keeps everything ComfyUI does to decode exactly and holds one
    full-size frame at a time.

    It is a private method. Where a ComfyUI does not have it, or yields
    something else from it, this class changes nothing and `video_components`
    resizes the finished tensor instead: the result is the same, only the
    memory is not saved.
    """

    class _ShrinkingVideo(video_from_file):
        def _decode_frames(self, *args, **kwargs):
            for img in super()._decode_frames(*args, **kwargs):
                yield _shrink_frame(img, max_side)

    return _ShrinkingVideo


def _shrink_components(components, max_side: int, name: str):
    """`components` with frames no larger than `max_side`, whoever resized them."""
    images = components.images
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        return components
    count, height, width, channels = images.shape
    new_width, new_height = scaled_size(width, height, max_side)
    if (new_width, new_height) != (width, height):
        logging.warning(
            "MiniMax H3 Easy: %s was decoded at %dx%d and scaled to %dx%d afterwards; this ComfyUI's "
            "video decoder could not be wrapped, so the downscale saved no memory while decoding.",
            name, width, height, new_width, new_height,
        )
        small = torch.empty((count, new_height, new_width, channels), dtype=torch.float32)
        for begin in range(0, count, 8):
            chunk = images[begin:begin + 8].to(dtype=torch.float32).permute(0, 3, 1, 2)
            chunk = torch.nn.functional.interpolate(chunk, size=(new_height, new_width), mode="area")
            small[begin:begin + 8] = chunk.permute(0, 2, 3, 1)
        images = small
    changes = {"images": images}
    # The alpha planes were collected inside ComfyUI's decoder at the file's
    # size. The loader does not use them; a plane of another size than its
    # frame is not left for whoever might.
    if getattr(components, "alpha", None) is not None:
        changes["alpha"] = None
    if len(changes) == 1 and images is components.images:
        return components
    try:
        return dataclasses.replace(components, **changes)
    except TypeError:
        for key, value in changes.items():
            setattr(components, key, value)
        return components


def video_components(video_from_file, path: str, edit: VideoEdit | None = None):
    """What `VideoFromFile(path).get_components()` gives, for the window only
    and with frames no larger than the scale.

    ComfyUI seeks to the window and stops decoding at its end, and cuts the
    audio to match, so a long file costs what the window costs. `video_from_file`
    is passed in because this module does not import ComfyUI's API itself.
    """
    trim, scale = (edit.trim, edit.scale) if edit is not None else (None, None)
    source = _shrinking(video_from_file, scale) if scale else video_from_file
    if trim is None:
        components = source(path).get_components()
    else:
        start, end = trim
        try:
            video = source(path, start_time=start, duration=end - start)
        except TypeError as exc:
            raise ValueError(
                "this ComfyUI is too old to load part of a video (VideoFromFile has no "
                "start_time); update ComfyUI or clear the trim"
            ) from exc
        components = video.get_components()
        if getattr(components.images, "shape", (0,))[0] < 1:
            # The file was replaced by a shorter one. Said here, because the
            # caller's own "no usable video frames" would blame the file.
            raise ValueError(f"its trim window ({start:g}-{end:g} s) is past the end of the video; trim it again")
    if scale:
        components = _shrink_components(components, scale, path.replace("\\", "/").rsplit("/", 1)[-1])
    return components
