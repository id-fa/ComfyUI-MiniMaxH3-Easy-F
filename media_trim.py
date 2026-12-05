"""Fork-only: a Media Loader video cut down to a window of at most 15 seconds.

The window is chosen in the editor (`web/minimax_h3_easy_f_trim.js`, opened by
double-clicking a video's thumbnail), kept in a property of the loader node, and
written into the `media_state` JSON of the prompt at queue time as a `trim` key
on the video's entry:

    {"videos": [{"filename": "clip.mp4", "trim": [12.4, 21.0]}]}

Upstream's `_media_loader_normalize_state` keeps only the keys it knows, so the
trims are read here from the same string, separately (`trims_from_state`), and
`_media_loader_load_video` decodes just that window (`video_components`).

Seconds, not frames: the editor previews the file in a <video> element, which
knows time and not the frame rate.

Must not import nodes.py.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

# Duplicated in web/minimax_h3_easy_f_trim.js. This side is authoritative: a
# longer window is cut to this length from its start, whatever sent it.
MAX_TRIM_SECONDS = 15.0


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


def _filename(raw: Any) -> str:
    # The spelling upstream's `_media_loader_normalize_state` settles on, so the
    # lookup in `load` cannot miss over a backslash.
    name = str(raw or "").strip().replace("\\", "/")
    return "/".join(part for part in name.split("/") if part and part != ".")


def trims_from_state(media_state: Any) -> dict[str, tuple[float, float]]:
    """Trim windows by video filename, from a Media Loader's `media_state`."""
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
    trims: dict[str, tuple[float, float]] = {}
    for raw in entries:
        if not isinstance(raw, Mapping):
            continue
        trim = normalize_trim(raw.get("trim"))
        name = _filename(raw.get("filename"))
        if trim is not None and name and name not in trims:
            trims[name] = trim
    return trims


def video_components(video_from_file, path: str, trim: tuple[float, float] | None = None):
    """What `VideoFromFile(path).get_components()` gives, for the window only.

    ComfyUI seeks to the window and stops decoding at its end, and cuts the
    audio to match, so a long file costs what the window costs. `video_from_file`
    is passed in because this module does not import ComfyUI's API itself.
    """
    if trim is None:
        return video_from_file(path).get_components()
    start, end = trim
    try:
        video = video_from_file(path, start_time=start, duration=end - start)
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
    return components
