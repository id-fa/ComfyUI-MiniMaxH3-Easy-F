// Fork-only. Per-image padding: an image may be padded out to the video's
// frame instead of being cropped to it (image mode) or re-framed by the model
// (reference mode). See conditioning_extras.py for what the server does.
//
// The settings live in one node property, and the only control is a button in
// the prompt editor's toolbar that opens a popover listing the connected
// images. Deliberately not node widgets: upstream restores widget values by
// position for three node variants, and a popover touches none of that and
// never changes the node's height.
import { app } from "../../scripts/app.js";
import { effectiveMediaLinks, mediaBundleSourceOf } from "./minimax_h3_easy_f_media.js";

const ZH = String(globalThis.navigator?.language || "").toLowerCase().startsWith("zh");
const T = (zh, en) => (ZH ? zh : en);

// Duplicated in conditioning_extras.py (MEDIA_FITS / MEDIA_ALIGNS). The server
// only accepts these ids, and ignores a fit it does not know.
const FIT_NONE = "none";
const ALIGN_CENTER = "center";
const FIT_LABELS = {
    [FIT_NONE]: T("不填充", "No padding"),
    pad: T("完整显示（黑边）", "Fit whole image (black bars)"),
    pad_blur: T("完整显示（边缘延伸模糊）", "Fit whole image (blurred edges)"),
};
const ALIGN_LABELS = {
    top_left: T("左上", "Top left"),
    top: T("上中", "Top center"),
    top_right: T("右上", "Top right"),
    left: T("左中", "Center left"),
    [ALIGN_CENTER]: T("居中", "Center"),
    right: T("右中", "Center right"),
    bottom_left: T("左下", "Bottom left"),
    bottom: T("下中", "Bottom center"),
    bottom_right: T("右下", "Bottom right"),
};
const TEXT = {
    button: T("图片填充", "Image padding"),
    title: T("图片填充", "Image padding"),
    hint: T(
        "与视频画面比例不同的图片默认会被裁剪（首尾帧）或由模型重新构图（参考图）。填充会保留整张图片，空白处会被模型当作画面内容。",
        "An image whose shape differs from the video is cropped (first/last frame) or re-framed by the model (reference). Padding keeps the whole image; the model sees the fill as part of the picture.",
    ),
    empty: T("未连接图片", "No image connected"),
    image: T("图片", "Image"),
};

export const MEDIA_FIT_PROP = "minimax_h3_media_fit";

let host = null;

/**
 * `helpers`, from the upstream script: `isMediaLoader`, `mediaLoaderMentionOptions`,
 * `sourceFilename`, `truncateMentionLabel`, `supportsMediaFit(node)`.
 */
export function configureForkMediaFit(helpers) {
    host = helpers;
}

/** The transport inputs this feature adds; the upstream script prunes their sockets. */
export function isMediaFitTransportInputName(name) {
    return /^media_(?:fit|align)_[0-9]+$/i.test(String(name || ""));
}

/**
 * The images a node receives, each with the key its setting is stored under
 * and the `_MediaInput.input_index` the server knows it by.
 *
 * The key names the image's source (node id + output slot, or the file for a
 * Media Loader) rather than its position, so the setting follows the image
 * through reordering and through the keyframe role swapping the frames.
 * `links` is the list to number from: the caller passes the links the prompt
 * really holds at queue time, and nothing for the popover.
 */
function mediaFitImages(node, links = null) {
    const loader = mediaBundleSourceOf(node);
    if (loader && host?.isMediaLoader(loader)) {
        return host.mediaLoaderMentionOptions(loader, node)
            .filter((option) => option.type === "image")
            .map((option) => ({
                key: `file:${option.filename}`,
                index: Number(option.mediaIndex),
                name: String(option.filename || ""),
            }));
    }
    const images = [];
    (links || effectiveMediaLinks(node)).forEach((link, position) => {
        if (String(link.media_type || "image").toLowerCase() !== "image") return;
        const source = app.graph?.getNodeById?.(Number(link.source_id));
        images.push({
            key: `${Number(link.source_id)}:${Number(link.source_slot) || 0}`,
            index: position + 1,
            name: String(host?.sourceFilename(source, "image") || ""),
        });
    });
    return images;
}

function mediaFitSetting(node, key) {
    const stored = node?.properties?.[MEDIA_FIT_PROP]?.[key] || {};
    return {
        fit: Object.prototype.hasOwnProperty.call(FIT_LABELS, stored.fit) ? stored.fit : FIT_NONE,
        align: Object.prototype.hasOwnProperty.call(ALIGN_LABELS, stored.align) ? stored.align : ALIGN_CENTER,
    };
}

function setMediaFitSetting(node, key, patch) {
    node.properties ||= {};
    const map = { ...(node.properties[MEDIA_FIT_PROP] || {}) };
    const next = { ...mediaFitSetting(node, key), ...patch };
    if (next.fit === FIT_NONE) delete map[key];
    else map[key] = next;
    node.properties[MEDIA_FIT_PROP] = map;
    node.graph?.change?.();
    node.setDirtyCanvas?.(true, true);
}

/**
 * Write the padded images' settings into the prompt as `media_fit_N` /
 * `media_align_N`. `links` is what `media_N` (or the bridge's bundle) was
 * numbered from in this prompt. Unpadded images send nothing.
 */
export function applyMediaFitToPrompt(promptNode, node, links, maxMedia) {
    if (!promptNode?.inputs) return;
    for (let index = 1; index <= maxMedia; index += 1) {
        delete promptNode.inputs[`media_fit_${index}`];
        delete promptNode.inputs[`media_align_${index}`];
    }
    if (!host?.supportsMediaFit(node)) return;
    for (const image of mediaFitImages(node, links)) {
        const setting = mediaFitSetting(node, image.key);
        if (setting.fit === FIT_NONE || !(image.index >= 1 && image.index <= maxMedia)) continue;
        promptNode.inputs[`media_fit_${image.index}`] = setting.fit;
        promptNode.inputs[`media_align_${image.index}`] = setting.align;
    }
}

// --------------------------------------------------------------------------- //
// The toolbar button and its popover
// --------------------------------------------------------------------------- //

let openPopover = null;

function closePopover() {
    openPopover?.close();
}

function ensureStyles() {
    if (document.getElementById("h3-media-fit-style")) return;
    const style = document.createElement("style");
    style.id = "h3-media-fit-style";
    style.textContent = `
      .h3-media-fit-popover {
        position: fixed; z-index: 10050; width: 360px; max-width: calc(100vw - 16px); max-height: 60vh; overflow: auto;
        box-sizing: border-box; padding: 10px 12px 12px; border: 1px solid rgba(255,255,255,.14); border-radius: 8px;
        background: #1b1e25; color: #e6e8ee; box-shadow: 0 10px 34px rgba(0,0,0,.5);
        font: 12px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif;
      }
      .h3-media-fit-title { margin: 0 0 4px; font-size: 13px; font-weight: 600; }
      .h3-media-fit-hint { margin: 0 0 8px; color: #a8adb8; }
      .h3-media-fit-row { display: grid; grid-template-columns: minmax(0, 1fr) 150px 108px; gap: 6px; align-items: center; margin-top: 6px; }
      .h3-media-fit-name { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .h3-media-fit-name small { color: #a8adb8; }
      .h3-media-fit-popover select {
        min-width: 0; width: 100%; height: 24px; padding: 0 4px; border: 1px solid rgba(255,255,255,.16); border-radius: 5px;
        background: #262a33; color: inherit; font: inherit;
      }
      .h3-media-fit-popover select:disabled { opacity: .35; }
      .h3-media-fit-empty { margin: 6px 0 0; color: #a8adb8; }
      .h3-prompt-editor-fit.is-configured { opacity: .95; color: #7fe7d3; }
    `;
    document.head.append(style);
}

function fillSelect(select, labels, value) {
    for (const [id, label] of Object.entries(labels)) {
        const option = document.createElement("option");
        option.value = id;
        option.textContent = label;
        select.append(option);
    }
    select.value = value;
}

function showPopover(node, button) {
    closePopover();
    ensureStyles();
    const popover = document.createElement("div");
    popover.className = "h3-media-fit-popover";
    const title = document.createElement("p");
    title.className = "h3-media-fit-title";
    title.textContent = TEXT.title;
    const hint = document.createElement("p");
    hint.className = "h3-media-fit-hint";
    hint.textContent = TEXT.hint;
    popover.append(title, hint);

    const images = mediaFitImages(node);
    if (!images.length) {
        const empty = document.createElement("p");
        empty.className = "h3-media-fit-empty";
        empty.textContent = TEXT.empty;
        popover.append(empty);
    }
    images.forEach((image, position) => {
        const setting = mediaFitSetting(node, image.key);
        const row = document.createElement("div");
        row.className = "h3-media-fit-row";
        const name = document.createElement("span");
        name.className = "h3-media-fit-name";
        name.textContent = `${TEXT.image} ${position + 1}`;
        if (image.name) {
            const file = document.createElement("small");
            file.textContent = ` · ${host?.truncateMentionLabel ? host.truncateMentionLabel(image.name) : image.name}`;
            name.append(file);
            name.title = image.name;
        }
        const fit = document.createElement("select");
        fillSelect(fit, FIT_LABELS, setting.fit);
        const align = document.createElement("select");
        fillSelect(align, ALIGN_LABELS, setting.align);
        // The position only means something once there is free space to place the image in.
        align.disabled = setting.fit === FIT_NONE;
        fit.addEventListener("change", () => {
            setMediaFitSetting(node, image.key, { fit: fit.value, align: align.value });
            align.disabled = fit.value === FIT_NONE;
            syncMediaFitButton(node);
        });
        align.addEventListener("change", () => setMediaFitSetting(node, image.key, { fit: fit.value, align: align.value }));
        row.append(name, fit, align);
        popover.append(row);
    });

    document.body.append(popover);
    const anchor = button.getBoundingClientRect();
    const box = popover.getBoundingClientRect();
    const left = Math.max(8, Math.min(globalThis.innerWidth - box.width - 8, anchor.right - box.width));
    const below = anchor.bottom + 6;
    const top = below + box.height > globalThis.innerHeight - 8 ? Math.max(8, anchor.top - box.height - 6) : below;
    popover.style.left = `${Math.round(left)}px`;
    popover.style.top = `${Math.round(top)}px`;

    const onPointerDown = (event) => {
        if (popover.contains(event.target) || button.contains(event.target)) return;
        closePopover();
    };
    const onKeyDown = (event) => {
        if (event.key === "Escape") closePopover();
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("keydown", onKeyDown, true);
    // The popover is anchored to a point on the canvas; once that moves it is
    // simply in the wrong place.
    document.addEventListener("wheel", onPointerDown, true);
    openPopover = {
        node,
        close() {
            document.removeEventListener("pointerdown", onPointerDown, true);
            document.removeEventListener("keydown", onKeyDown, true);
            document.removeEventListener("wheel", onPointerDown, true);
            popover.remove();
            openPopover = null;
        },
    };
}

/** The toolbar button. Hidden on node variants the server has no padding for. */
export function makeMediaFitButton(node) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "h3-prompt-editor-tool h3-prompt-editor-fit";
    button.textContent = "▣";
    button.title = TEXT.button;
    button.setAttribute("aria-label", TEXT.button);
    button.addEventListener("pointerdown", (event) => {
        event.preventDefault();
        event.stopPropagation();
    });
    button.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (openPopover?.node === node) closePopover();
        else showPopover(node, button);
    });
    node.__h3MediaFitButton = button;
    syncMediaFitButton(node);
    return button;
}

/** Highlight the button while any connected image is padded. */
export function syncMediaFitButton(node) {
    const button = node?.__h3MediaFitButton;
    if (!button) return;
    ensureStyles();
    button.hidden = !host?.supportsMediaFit(node);
    if (button.hidden) return;
    const padded = mediaFitImages(node).some((image) => mediaFitSetting(node, image.key).fit !== FIT_NONE);
    button.classList.toggle("is-configured", padded);
}
