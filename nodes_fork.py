"""Nodes this fork adds. Registered from __init__.py next to upstream's.

Imports nodes.py the way upstream's image_nodes.py does; nodes.py never imports
this module.
"""

from __future__ import annotations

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


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3EasyMediaSwitch": MiniMaxH3EasyMediaSwitch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MiniMaxH3EasyMediaSwitch": "MiniMax H3 Easy Media Switch",
}
