// Fork-only. Trimming a Media Loader video: double-clicking its thumbnail opens
// an editor in which a window of at most 15 seconds is cut out of the file, and
// in which the video can be scaled down. See media_trim.py for what the server
// does with both.
//
// The windows live in one property of the loader node, keyed by filename
// (which the loader already keeps unique), as `[start, end]` in seconds; the
// scales in a second one, as the longest side in pixels. They are deliberately
// not written into the `media_state` widget: upstream's state reader and writer
// keep `filename` and `enabled` only and would drop anything else on the next
// reorder. Instead `applyMediaTrimToPrompt` adds them to the `media_state` of
// the prompt at queue time, which is the one place the server looks.
//
// The scale is applied by the server while it decodes, frame by frame. Nothing
// is re-encoded and the file is not touched, so it can be changed or removed at
// any time.
//
// The editor previews the file in a <video> pointed at `/view`, so it needs no
// route of its own, and works in seconds because that element knows time and
// not frames. A container the browser cannot play still gets the two number
// fields.
import { app } from "../../scripts/app.js";

const ZH = String(globalThis.navigator?.language || "").toLowerCase().startsWith("zh");
const T = (zh, en) => (ZH ? zh : en);

export const MEDIA_TRIM_PROP = "minimax_h3_media_trim";
// Duplicated from media_trim.py (MAX_TRIM_SECONDS), which is authoritative.
const MAX_TRIM_SECONDS = 15;
const MIN_TRIM_SECONDS = 0.1;
export const MEDIA_SCALE_PROP = "minimax_h3_media_scale";
// Duplicated from media_trim.py (MIN_SCALE_SIDE / MAX_SCALE_SIDE), which is authoritative.
const MIN_SCALE_SIDE = 64;
const MAX_SCALE_SIDE = 8192;
// The longest side offered. A value saved by hand that is not here is added to the list.
const SCALE_SIDES = [1920, 1280, 960, 768, 640, 512, 384];
const HANDLE_GRAB = 9; // px either side of a range handle that grabs it
const FRAME_STEP = 1 / 30; // the arrow keys; the real frame rate is not known here
const RULER_STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600];

const TEXT = {
    title: T("裁剪 / 缩小视频", "Trim / downscale video"),
    hint: T("双击以裁剪（最长 15 秒）或缩小", "Double-click to trim (15 s at most) or downscale"),
    scale: T("缩小", "Downscale"),
    scaleOff: T("原始尺寸", "Original size"),
    scaleSide: T("长边", "long side"),
    scaleHint: T(
        "解码时逐帧缩小，文件本身不变。长边已不超过该值的视频保持原样。",
        "Frames are scaled down as they are decoded; the file is not changed. A video whose long side is already within the limit is left as it is.",
    ),
    scaleNoop: T("已不超过该尺寸，不会缩小", "already within this size - not scaled"),
    play: T("播放所选片段", "Play the selection"),
    pause: T("暂停", "Pause"),
    mute: T("静音", "Mute"),
    unmute: T("取消静音", "Unmute"),
    start: T("起点", "Start"),
    end: T("终点", "End"),
    seconds: T("秒", "s"),
    setStart: T("设为当前位置", "Set to playhead"),
    setEnd: T("设为当前位置", "Set to playhead"),
    length: T("长度", "Length"),
    max: T("最长", "max"),
    fitAll: T("显示全部", "Show all"),
    fitSelection: T("放大所选片段", "Zoom to selection"),
    zoomHint: T("滚轮缩放时间轴，Shift+滚轮平移", "Wheel zooms the timeline, Shift+wheel pans it"),
    keysHint: T("空格 播放 · ←/→ 逐帧 · I / O 设起点 / 终点", "Space plays · ←/→ step · I / O set start / end"),
    reset: T("使用整个视频", "Use the whole video"),
    cancel: T("取消", "Cancel"),
    apply: T("应用", "Apply"),
    close: T("关闭", "Close"),
    loading: T("正在加载视频…", "Loading the video…"),
    noPreview: T(
        "浏览器无法播放此文件，因此没有预览。请直接输入起点和终点（秒）。",
        "The browser cannot play this file, so there is no preview. Enter the start and end in seconds.",
    ),
    moveSelection: T("拖动以移动所选片段", "Drag to move the selection"),
};

let host = null;

/**
 * `helpers`, from the upstream script: `isMediaLoader`, `mediaLoaderReadState`,
 * `mediaLoaderWriteState`, `mediaLoaderRender`, `mediaLoaderEntryUrl`.
 */
export function configureForkMediaTrim(helpers) {
    host = helpers;
}

const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const round3 = (value) => Math.round(value * 1000) / 1000;

function cleanTrim(value) {
    const start = Number(Array.isArray(value) ? value[0] : value?.start);
    const end = Number(Array.isArray(value) ? value[1] : value?.end);
    if (!Number.isFinite(start) || !Number.isFinite(end)) return null;
    const from = Math.max(0, start);
    const to = Math.min(end, from + MAX_TRIM_SECONDS);
    return to > from ? { start: round3(from), end: round3(to) } : null;
}

/** The window a loader's video is trimmed to, `{ start, end }` in seconds, or null. */
export function mediaTrimFor(node, filename) {
    const stored = node?.properties?.[MEDIA_TRIM_PROP];
    if (!stored || typeof stored !== "object" || !filename) return null;
    return Object.prototype.hasOwnProperty.call(stored, filename) ? cleanTrim(stored[filename]) : null;
}

function cleanScale(value) {
    const side = typeof value === "boolean" ? NaN : Number(value);
    if (!Number.isFinite(side) || side < 1) return null;
    return clamp(Math.round(side), MIN_SCALE_SIDE, MAX_SCALE_SIDE);
}

/** The longest side in pixels a loader's video is scaled down to, or null. */
export function mediaScaleFor(node, filename) {
    const stored = node?.properties?.[MEDIA_SCALE_PROP];
    if (!stored || typeof stored !== "object" || !filename) return null;
    return Object.prototype.hasOwnProperty.call(stored, filename) ? cleanScale(stored[filename]) : null;
}

// Mirrors `scaled_size` in media_trim.py, for the size the editor announces.
function scaledSize(width, height, maxSide) {
    const longest = Math.max(width, height);
    if (!maxSide || longest <= maxSide) return [width, height];
    const ratio = maxSide / longest;
    const even = (side) => Math.max(2, Math.round((side * ratio) / 2) * 2);
    return [even(width), even(height)];
}

function storeForFile(node, prop, filename, value) {
    const map = { ...(node.properties[prop] || {}) };
    if (value != null) map[filename] = value;
    else delete map[filename];
    if (Object.keys(map).length) node.properties[prop] = map;
    else delete node.properties[prop];
}

function setMediaEdit(node, filename, trim, scale) {
    node.properties ||= {};
    const next = cleanTrim(trim);
    storeForFile(node, MEDIA_TRIM_PROP, filename, next ? [next.start, next.end] : null);
    storeForFile(node, MEDIA_SCALE_PROP, filename, cleanScale(scale));
    // Writing the unchanged state back is upstream's own "the library changed":
    // it marks the graph dirty and makes the nodes fed by this loader forget
    // an optimization that was made from the other part of the video.
    host?.mediaLoaderWriteState(node, host.mediaLoaderReadState(node));
    host?.mediaLoaderRender(node);
}

/** Forget the windows and scales of files that are no longer in the loader. `state` is what is being written. */
export function pruneMediaTrims(node, state) {
    const videos = new Set(Array.isArray(state?.videos) ? state.videos.map((name) => String(name)) : []);
    for (const prop of [MEDIA_TRIM_PROP, MEDIA_SCALE_PROP]) {
        const stored = node?.properties?.[prop];
        if (!stored || typeof stored !== "object") continue;
        for (const filename of Object.keys(stored)) {
            if (!videos.has(filename)) delete stored[filename];
        }
        if (!Object.keys(stored).length) delete node.properties[prop];
    }
}

/**
 * Add the windows and scales to the `media_state` this prompt sends for a
 * Media Loader: `{"filename": ..., "trim": [start, end], "scale": side}` on
 * each edited video. Only the prompt is touched, never the widget.
 */
export function applyMediaTrimToPrompt(promptNode, node) {
    if (!host?.isMediaLoader(node)) return;
    if (!node.properties?.[MEDIA_TRIM_PROP] && !node.properties?.[MEDIA_SCALE_PROP]) return;
    const raw = promptNode?.inputs?.media_state;
    if (typeof raw !== "string") return;
    let state = null;
    try { state = JSON.parse(raw || "{}"); } catch { return; }
    if (!Array.isArray(state?.videos)) return;
    let changed = false;
    state.videos = state.videos.map((entry) => {
        const filename = String((entry && typeof entry === "object" ? entry.filename : entry) || "");
        const trim = mediaTrimFor(node, filename);
        const scale = mediaScaleFor(node, filename);
        if (!trim && !scale) return entry;
        changed = true;
        return {
            ...(entry && typeof entry === "object" ? entry : { filename }),
            ...(trim ? { trim: [trim.start, trim.end] } : {}),
            ...(scale ? { scale } : {}),
        };
    });
    if (changed) promptNode.inputs.media_state = JSON.stringify(state);
}

/**
 * Extra fields for the optimizer's asset descriptor of a loader's file, so a
 * trimmed video is sampled inside its window (`video_still_parts`).
 */
export function mediaTrimAssetFields(loader, option) {
    if (option?.type !== "video") return {};
    const trim = mediaTrimFor(loader, option.filename);
    return trim ? { trim: [trim.start, trim.end] } : {};
}

function clock(seconds) {
    if (!Number.isFinite(seconds)) return "0:00.00";
    const value = Math.max(0, seconds);
    const minutes = Math.floor(value / 60);
    return `${minutes}:${(value - minutes * 60).toFixed(2).padStart(5, "0")}`;
}

function shortSeconds(seconds) {
    const rounded = Math.round(seconds * 10) / 10;
    return `${Number.isInteger(rounded) ? rounded : rounded.toFixed(1)}s`;
}

// --------------------------------------------------------------------------- //
// The loader's cards
// --------------------------------------------------------------------------- //

function ensureStyles() {
    if (document.getElementById("h3-media-trim-style")) return;
    const style = document.createElement("style");
    style.id = "h3-media-trim-style";
    style.textContent = `
      .h3-media-trim-badge { position:absolute; right:4px; bottom:4px; z-index:2; padding:2px 4px; border-radius:3px; background:rgba(8,8,8,.78); color:#7fe7d3; font-size:9px; line-height:1.15; font-variant-numeric:tabular-nums; pointer-events:none; }
      .h3-media-loader-card.is-trimmed .h3-media-loader-duration { display:none; }
      .h3-media-loader-card.is-trimmed, .h3-media-loader-card.is-scaled { border-color:#2f6f64; }
      .h3-media-scale-badge { position:absolute; right:4px; bottom:19px; z-index:2; padding:2px 4px; border-radius:3px; background:rgba(8,8,8,.78); color:#7fe7d3; font-size:9px; line-height:1.15; font-variant-numeric:tabular-nums; pointer-events:none; }

      .h3-trim-overlay { position:fixed; inset:0; z-index:10060; display:flex; align-items:center; justify-content:center; padding:16px; box-sizing:border-box; background:rgba(0,0,0,.62); }
      .h3-trim-dialog {
        display:flex; flex-direction:column; gap:8px; width:min(900px, 100%); max-height:100%; box-sizing:border-box; padding:12px 14px 14px;
        border:1px solid rgba(255,255,255,.14); border-radius:10px; background:#1b1e25; color:#e6e8ee; outline:none;
        box-shadow:0 18px 60px rgba(0,0,0,.6); font:12px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; user-select:none;
      }
      .h3-trim-head { display:flex; align-items:baseline; gap:8px; min-width:0; }
      .h3-trim-title { flex:0 0 auto; font-size:13px; font-weight:600; }
      .h3-trim-file { flex:1 1 auto; min-width:0; overflow:hidden; color:#a8adb8; text-overflow:ellipsis; white-space:nowrap; }
      .h3-trim-dialog button {
        height:24px; padding:0 9px; border:1px solid rgba(255,255,255,.16); border-radius:5px; background:#262a33; color:inherit;
        font:inherit; cursor:pointer; white-space:nowrap;
      }
      .h3-trim-dialog button:hover { background:#30353f; }
      .h3-trim-dialog button:disabled { opacity:.4; cursor:default; }
      .h3-trim-dialog button.is-primary { border-color:#3f9f8e; background:#236a5e; color:#fff; }
      .h3-trim-dialog button.is-primary:hover { background:#2a7d6f; }
      .h3-trim-dialog button.is-icon { width:28px; padding:0; }
      .h3-trim-close { align-self:center; }
      .h3-trim-stage { position:relative; flex:1 1 auto; min-height:120px; height:52vh; display:flex; align-items:center; justify-content:center; overflow:hidden; border-radius:6px; background:#000; }
      .h3-trim-stage video { width:100%; height:100%; display:block; object-fit:contain; }
      .h3-trim-message { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; padding:16px; color:#a8adb8; text-align:center; pointer-events:none; }
      .h3-trim-message:empty { display:none; }
      .h3-trim-row { display:flex; align-items:center; gap:8px; flex-wrap:wrap; min-height:24px; }
      .h3-trim-row .is-grow { flex:1 1 auto; min-width:0; }
      .h3-trim-time { font-variant-numeric:tabular-nums; }
      .h3-trim-muted { color:#a8adb8; }
      .h3-trim-over { color:#ffb86b; }
      .h3-trim-dialog input[type=number] {
        width:78px; height:24px; box-sizing:border-box; padding:0 5px; border:1px solid rgba(255,255,255,.16); border-radius:5px;
        background:#14161b; color:inherit; font:inherit; text-align:right; font-variant-numeric:tabular-nums; user-select:text;
      }
      .h3-trim-dialog select {
        height:24px; box-sizing:border-box; padding:0 4px; border:1px solid rgba(255,255,255,.16); border-radius:5px;
        background:#14161b; color:inherit; font:inherit; font-variant-numeric:tabular-nums;
      }
      .h3-trim-timeline { display:flex; flex-direction:column; gap:3px; touch-action:none; }
      .h3-trim-timeline.is-disabled { opacity:.35; pointer-events:none; }
      .h3-trim-ruler { position:relative; height:13px; overflow:hidden; color:#8b909b; font-size:10px; font-variant-numeric:tabular-nums; }
      .h3-trim-ruler span { position:absolute; top:0; padding-left:3px; border-left:1px solid #4a4f5a; white-space:nowrap; }
      .h3-trim-move { position:relative; height:9px; overflow:hidden; border-radius:3px; background:#14161b; }
      .h3-trim-move-bar { position:absolute; top:0; bottom:0; min-width:6px; border-radius:3px; background:#3f9f8e; cursor:grab; }
      .h3-trim-move-bar:active { cursor:grabbing; }
      .h3-trim-track { position:relative; height:38px; overflow:hidden; border-radius:4px; background:#0d0f13; box-shadow:inset 0 1px 3px rgba(0,0,0,.6); cursor:pointer; }
      .h3-trim-fill { position:absolute; top:0; bottom:0; background:rgba(127,231,211,.22); pointer-events:none; }
      .h3-trim-handle { position:absolute; top:0; bottom:0; width:6px; margin-left:-3px; background:#7fe7d3; box-shadow:0 0 3px #000; pointer-events:none; }
      .h3-trim-handle::after { content:""; position:absolute; top:50%; left:2px; width:2px; height:12px; margin-top:-6px; border-radius:1px; background:rgba(0,0,0,.5); }
      .h3-trim-playhead { position:absolute; top:0; bottom:0; width:2px; margin-left:-1px; background:#ff5c5c; pointer-events:none; }
      .h3-trim-playhead::before { content:""; position:absolute; top:0; left:-4px; border:5px solid transparent; border-top-color:#ff5c5c; }
      .h3-trim-map { position:relative; height:7px; overflow:hidden; border-radius:3px; background:#14161b; cursor:pointer; }
      .h3-trim-map-selection { position:absolute; top:0; bottom:0; min-width:2px; background:#3f9f8e; pointer-events:none; }
      .h3-trim-map-view { position:absolute; top:0; bottom:0; box-sizing:border-box; border:1px solid rgba(255,255,255,.55); border-radius:3px; pointer-events:none; }
    `;
    document.head.append(style);
}

function showThumbnailAt(card, seconds) {
    const video = card.querySelector(".h3-media-loader-thumb > video");
    if (!video) return;
    const apply = () => {
        try { video.currentTime = seconds; } catch { /* The thumbnail keeps its first frame. */ }
    };
    if (video.readyState >= 1) apply();
    else video.addEventListener("loadedmetadata", apply, { once: true });
}

/**
 * Called after upstream has updated a card: the trimmed length as a badge in
 * place of the file's duration, the scale as a second badge above it, both in
 * the tooltip, and the window's first frame as the thumbnail.
 */
export function syncMediaTrimCard(node, card, group, filename) {
    if (group?.type !== "video" || !card) return;
    ensureStyles();
    const trim = mediaTrimFor(node, filename);
    let badge = card.querySelector(".h3-media-trim-badge");
    card.classList.toggle("is-trimmed", Boolean(trim));
    if (trim) {
        if (!badge) {
            badge = document.createElement("span");
            badge.className = "h3-media-trim-badge";
            badge.setAttribute("aria-hidden", "true");
            card.append(badge);
        }
        badge.textContent = `✂ ${shortSeconds(trim.end - trim.start)}`;
    } else {
        badge?.remove();
    }
    const scale = mediaScaleFor(node, filename);
    let scaleBadge = card.querySelector(".h3-media-scale-badge");
    card.classList.toggle("is-scaled", Boolean(scale));
    if (scale) {
        if (!scaleBadge) {
            scaleBadge = document.createElement("span");
            scaleBadge.className = "h3-media-scale-badge";
            scaleBadge.setAttribute("aria-hidden", "true");
            card.append(scaleBadge);
        }
        scaleBadge.textContent = `≤${scale}`;
    } else {
        scaleBadge?.remove();
    }
    const thumbnailAt = trim ? trim.start : null;
    if ((card.__h3TrimThumbnailAt ?? null) !== thumbnailAt) {
        card.__h3TrimThumbnailAt = thumbnailAt;
        showThumbnailAt(card, thumbnailAt ?? 0);
    }
    // Upstream has just rewritten the title, so this appends to a fresh one.
    const edits = `${trim ? ` · ✂ ${clock(trim.start)}–${clock(trim.end)}` : ""}${scale ? ` · ${TEXT.scale} ≤${scale}px` : ""}`;
    card.title = `${card.title}${edits}\n${TEXT.hint}`;
}

/** Called once per card: a video's thumbnail opens the editor on a double click. */
export function installMediaTrimCard(node, card, group) {
    if (group?.type !== "video" || !card) return;
    card.addEventListener("dblclick", (event) => {
        if (event.target?.closest?.("button")) return;
        // Never reaches the canvas, where a double click opens the node search.
        event.preventDefault();
        event.stopPropagation();
        const filename = card.dataset.filename;
        if (filename) openTrimEditor(node, filename);
    });
}

// --------------------------------------------------------------------------- //
// The editor
// --------------------------------------------------------------------------- //

let openEditor = null;

function make(tag, className = "", text = "") {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
}

function makeButton(label, className = "") {
    const button = make("button", className, label);
    button.type = "button";
    return button;
}

function openTrimEditor(node, filename) {
    openEditor?.close();
    ensureStyles();
    const saved = mediaTrimFor(node, filename);
    const savedScale = mediaScaleFor(node, filename);
    const s = {
        duration: NaN, // unknown until the metadata arrives, and for good when the file cannot be played
        start: saved ? saved.start : 0,
        end: saved ? saved.end : MAX_TRIM_SECONDS,
        viewStart: 0,
        viewEnd: 1,
        drag: null,
        raf: 0,
        pendingSeek: null,
        closed: false,
    };
    const known = () => Number.isFinite(s.duration) && s.duration > 0;
    const total = () => (known() ? s.duration : Infinity);

    // ---- elements -----------------------------------------------------------
    const overlay = make("div", "h3-trim-overlay");
    const dialog = make("div", "h3-trim-dialog");
    dialog.tabIndex = -1;
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-label", TEXT.title);

    const head = make("div", "h3-trim-head");
    const file = make("span", "h3-trim-file", filename);
    file.title = filename;
    const closeButton = makeButton("×", "is-icon h3-trim-close");
    closeButton.title = TEXT.close;
    closeButton.setAttribute("aria-label", TEXT.close);
    head.append(make("span", "h3-trim-title", TEXT.title), file, closeButton);

    const stage = make("div", "h3-trim-stage");
    const video = make("video");
    video.playsInline = true;
    video.preload = "auto";
    video.muted = true;
    const message = make("div", "h3-trim-message", TEXT.loading);
    stage.append(video, message);

    const transport = make("div", "h3-trim-row");
    const playButton = makeButton("▶", "is-icon");
    const muteButton = makeButton("🔇", "is-icon");
    const timeLabel = make("span", "h3-trim-time");
    const keysHint = make("span", "h3-trim-muted is-grow", TEXT.keysHint);
    keysHint.style.textAlign = "right";
    transport.append(playButton, muteButton, timeLabel, keysHint);

    const timeline = make("div", "h3-trim-timeline is-disabled");
    const ruler = make("div", "h3-trim-ruler");
    const move = make("div", "h3-trim-move");
    const moveBar = make("div", "h3-trim-move-bar");
    moveBar.title = TEXT.moveSelection;
    move.append(moveBar);
    const track = make("div", "h3-trim-track");
    const fill = make("div", "h3-trim-fill");
    const startHandle = make("div", "h3-trim-handle");
    const endHandle = make("div", "h3-trim-handle");
    const playhead = make("div", "h3-trim-playhead");
    track.append(fill, startHandle, endHandle, playhead);
    const map = make("div", "h3-trim-map");
    const mapSelection = make("div", "h3-trim-map-selection");
    const mapView = make("div", "h3-trim-map-view");
    map.append(mapSelection, mapView);
    timeline.append(ruler, move, track, map);

    const numberInput = () => {
        const input = make("input");
        input.type = "number";
        input.min = "0";
        input.step = "0.01";
        return input;
    };
    const range = make("div", "h3-trim-row");
    const startInput = numberInput();
    const endInput = numberInput();
    const startAtPlayhead = makeButton(TEXT.setStart);
    const endAtPlayhead = makeButton(TEXT.setEnd);
    const lengthLabel = make("span", "h3-trim-time");
    range.append(
        make("span", "", `${TEXT.start} (${TEXT.seconds})`), startInput, startAtPlayhead,
        make("span", "", `${TEXT.end} (${TEXT.seconds})`), endInput, endAtPlayhead,
        make("span", "is-grow"), lengthLabel,
    );

    const scaleRow = make("div", "h3-trim-row");
    const scaleSelect = make("select");
    scaleSelect.title = TEXT.scaleHint;
    const scaleSides = [...new Set([...SCALE_SIDES, ...(savedScale ? [savedScale] : [])])].sort((a, b) => b - a);
    for (const side of [0, ...scaleSides]) {
        const option = make("option", "", side ? `${TEXT.scaleSide} ≤ ${side}px` : TEXT.scaleOff);
        option.value = String(side);
        scaleSelect.append(option);
    }
    scaleSelect.value = String(savedScale || 0);
    const scaleInfo = make("span", "h3-trim-time h3-trim-muted is-grow");
    scaleInfo.title = TEXT.scaleHint;
    scaleRow.append(make("span", "", TEXT.scale), scaleSelect, scaleInfo);
    const selectedScale = () => cleanScale(scaleSelect.value);
    // The picture's size is known only where the browser can play the file.
    const refreshScale = () => {
        const width = video.videoWidth;
        const height = video.videoHeight;
        if (!width || !height) {
            scaleInfo.textContent = "";
            return;
        }
        const side = selectedScale();
        const [toWidth, toHeight] = scaledSize(width, height, side);
        if (!side) scaleInfo.textContent = `${width}×${height}`;
        else if (toWidth === width && toHeight === height) scaleInfo.textContent = `${width}×${height} (${TEXT.scaleNoop})`;
        else scaleInfo.textContent = `${width}×${height} → ${toWidth}×${toHeight}`;
    };
    scaleSelect.addEventListener("change", refreshScale);

    const footer = make("div", "h3-trim-row");
    const fitAllButton = makeButton(TEXT.fitAll);
    const fitSelectionButton = makeButton(TEXT.fitSelection);
    fitAllButton.title = TEXT.zoomHint;
    fitSelectionButton.title = TEXT.zoomHint;
    const resetButton = makeButton(TEXT.reset);
    const cancelButton = makeButton(TEXT.cancel);
    const applyButton = makeButton(TEXT.apply, "is-primary");
    footer.append(fitAllButton, fitSelectionButton, make("span", "is-grow"), resetButton, cancelButton, applyButton);

    dialog.append(head, stage, transport, timeline, range, scaleRow, footer);
    overlay.append(dialog);

    // ---- state --------------------------------------------------------------
    // Moving one end never lets the window pass `MAX_TRIM_SECONDS`: the other
    // end is pulled along instead, so dragging a handle through a long file
    // carries a 15 second window with it.
    const setRange = (moved, value) => {
        if (!Number.isFinite(value)) return;
        if (moved === "start") {
            s.start = clamp(value, 0, Math.max(0, s.end - MIN_TRIM_SECONDS));
            if (s.end - s.start > MAX_TRIM_SECONDS) s.end = s.start + MAX_TRIM_SECONDS;
        } else if (moved === "end") {
            s.end = clamp(value, s.start + MIN_TRIM_SECONDS, Math.max(s.start + MIN_TRIM_SECONDS, total()));
            if (s.end - s.start > MAX_TRIM_SECONDS) s.start = s.end - MAX_TRIM_SECONDS;
        } else {
            const length = Math.min(s.end - s.start, MAX_TRIM_SECONDS);
            s.start = clamp(value, 0, Math.max(0, total() - length));
            s.end = s.start + length;
        }
        refresh();
    };

    const setView = (from, to) => {
        if (!known()) return;
        const span = clamp(to - from, Math.min(s.duration, 0.5), s.duration);
        s.viewStart = clamp(from, 0, s.duration - span);
        s.viewEnd = s.viewStart + span;
        refresh();
    };

    const percent = (seconds) => `${((seconds - s.viewStart) / (s.viewEnd - s.viewStart)) * 100}%`;
    const percentOfFile = (seconds) => `${(seconds / s.duration) * 100}%`;

    const refreshRuler = () => {
        const span = s.viewEnd - s.viewStart;
        const width = Math.max(1, ruler.clientWidth);
        const step = RULER_STEPS.find((value) => (value / span) * width >= 64) || RULER_STEPS[RULER_STEPS.length - 1];
        const labels = [];
        for (let tick = Math.ceil(s.viewStart / step) * step; tick < s.viewEnd && labels.length < 64; tick += step) {
            const label = make("span", "", step < 1 ? clock(tick) : clock(tick).replace(/\.00$/, ""));
            label.style.left = percent(tick);
            labels.push(label);
        }
        ruler.replaceChildren(...labels);
    };

    const refreshPlayhead = () => {
        const now = Number(video.currentTime) || 0;
        playhead.style.left = known() ? percent(now) : "-10px";
        timeLabel.textContent = known() ? `${clock(now)} / ${clock(s.duration)}` : "";
        const playing = !video.paused && !video.ended;
        playButton.textContent = playing ? "⏸" : "▶";
        playButton.title = playing ? TEXT.pause : TEXT.play;
    };

    function refresh() {
        const length = s.end - s.start;
        if (document.activeElement !== startInput) startInput.value = s.start.toFixed(2);
        if (document.activeElement !== endInput) endInput.value = s.end.toFixed(2);
        lengthLabel.textContent = `${TEXT.length} ${length.toFixed(2)}${TEXT.seconds} / ${TEXT.max} ${MAX_TRIM_SECONDS}${TEXT.seconds}`;
        if (known()) {
            fill.style.left = percent(s.start);
            fill.style.width = `${(length / (s.viewEnd - s.viewStart)) * 100}%`;
            moveBar.style.left = fill.style.left;
            moveBar.style.width = fill.style.width;
            startHandle.style.left = percent(s.start);
            endHandle.style.left = percent(s.end);
            mapSelection.style.left = percentOfFile(s.start);
            mapSelection.style.width = percentOfFile(length);
            mapView.style.left = percentOfFile(s.viewStart);
            mapView.style.width = percentOfFile(s.viewEnd - s.viewStart);
            refreshRuler();
        }
        refreshPlayhead();
    }

    // A drag asks for far more seeks than a decoder finishes; only the latest
    // one waiting is kept.
    const seek = (seconds) => {
        if (!known()) return;
        const target = clamp(seconds, 0, Math.max(0, s.duration - 0.001));
        if (video.seeking) {
            s.pendingSeek = target;
            return;
        }
        try { video.currentTime = target; } catch { /* Not seekable yet. */ }
    };
    video.addEventListener("seeked", () => {
        if (s.pendingSeek == null) return;
        const target = s.pendingSeek;
        s.pendingSeek = null;
        seek(target);
    });

    const play = async () => {
        if (!known()) return;
        const now = Number(video.currentTime) || 0;
        if (now < s.start - 0.02 || now >= s.end - 0.05) video.currentTime = s.start;
        try { await video.play(); } catch { /* Left paused. */ }
    };
    const togglePlay = () => {
        if (video.paused || video.ended) play();
        else video.pause();
    };
    // The selection plays as a loop, which is how it will be judged.
    video.addEventListener("ended", () => {
        if (s.closed) return;
        video.currentTime = s.start;
        video.play().catch(() => {});
    });
    const tick = () => {
        if (s.closed) return;
        s.raf = requestAnimationFrame(tick);
        if (!video.paused && known()) {
            const now = Number(video.currentTime) || 0;
            if (now >= s.end - 0.005 || now < s.start - 0.05) video.currentTime = s.start;
        }
        refreshPlayhead();
    };

    video.addEventListener("loadedmetadata", () => {
        refreshScale();
        const duration = Number(video.duration);
        if (!Number.isFinite(duration) || duration <= 0) return;
        s.duration = duration;
        // A saved window that the file no longer reaches starts over.
        if (s.start >= duration - MIN_TRIM_SECONDS) {
            s.start = 0;
            s.end = MAX_TRIM_SECONDS;
        }
        s.end = Math.min(s.end, duration);
        s.viewStart = 0;
        s.viewEnd = duration;
        message.textContent = "";
        timeline.classList.remove("is-disabled");
        refresh();
        seek(s.start);
    });
    video.addEventListener("error", () => {
        if (known()) return;
        message.textContent = TEXT.noPreview;
        playButton.disabled = true;
        muteButton.disabled = true;
        startAtPlayhead.disabled = true;
        endAtPlayhead.disabled = true;
        fitAllButton.disabled = true;
        fitSelectionButton.disabled = true;
    });

    // ---- the timeline -------------------------------------------------------
    const timeAt = (clientX, element) => {
        const box = element.getBoundingClientRect();
        return s.viewStart + clamp((clientX - box.left) / Math.max(1, box.width), 0, 1) * (s.viewEnd - s.viewStart);
    };
    const grabbedHandle = (clientX) => {
        const box = track.getBoundingClientRect();
        const pixel = (seconds) => ((seconds - s.viewStart) / (s.viewEnd - s.viewStart)) * box.width;
        const x = clientX - box.left;
        const toStart = Math.abs(x - pixel(s.start));
        const toEnd = Math.abs(x - pixel(s.end));
        if (Math.min(toStart, toEnd) > HANDLE_GRAB) return null;
        if (toStart === toEnd) return x < pixel(s.start) ? "start" : "end";
        return toStart < toEnd ? "start" : "end";
    };
    const dragTo = (clientX) => {
        const drag = s.drag;
        if (!drag) return;
        if (drag.mode === "start") {
            setRange("start", timeAt(clientX, track));
            seek(s.start);
        } else if (drag.mode === "end") {
            setRange("end", timeAt(clientX, track));
            // The last frame inside the window, not the first one outside it.
            seek(Math.max(s.start, s.end - FRAME_STEP));
        } else if (drag.mode === "move") {
            const box = track.getBoundingClientRect();
            setRange("both", drag.start + ((clientX - drag.x) / Math.max(1, box.width)) * (s.viewEnd - s.viewStart));
            seek(s.start);
        } else if (drag.mode === "map") {
            const box = map.getBoundingClientRect();
            const centre = clamp((clientX - box.left) / Math.max(1, box.width), 0, 1) * s.duration;
            const span = s.viewEnd - s.viewStart;
            setView(centre - span / 2, centre + span / 2);
        } else {
            seek(timeAt(clientX, track));
            refreshPlayhead();
        }
    };
    const beginDrag = (element, event, drag) => {
        if (!known() || event.button !== 0) return;
        event.preventDefault();
        video.pause();
        s.drag = drag;
        try { element.setPointerCapture(event.pointerId); } catch { /* The drag still follows the pointer inside the element. */ }
        dragTo(event.clientX);
    };
    for (const element of [track, moveBar, map]) {
        element.addEventListener("pointermove", (event) => {
            if (s.drag) dragTo(event.clientX);
            else if (element === track) track.style.cursor = grabbedHandle(event.clientX) ? "ew-resize" : "pointer";
        });
        const endDrag = () => { s.drag = null; };
        element.addEventListener("pointerup", endDrag);
        element.addEventListener("pointercancel", endDrag);
    }
    track.addEventListener("pointerdown", (event) => beginDrag(track, event, { mode: grabbedHandle(event.clientX) || "seek" }));
    moveBar.addEventListener("pointerdown", (event) => beginDrag(moveBar, event, { mode: "move", x: event.clientX, start: s.start }));
    map.addEventListener("pointerdown", (event) => beginDrag(map, event, { mode: "map" }));
    timeline.addEventListener("wheel", (event) => {
        event.preventDefault();
        if (!known()) return;
        const span = s.viewEnd - s.viewStart;
        if (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
            const delta = (Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY) > 0 ? 1 : -1;
            setView(s.viewStart + delta * span * 0.15, s.viewEnd + delta * span * 0.15);
            return;
        }
        const anchor = timeAt(event.clientX, track);
        const next = clamp(span * (event.deltaY > 0 ? 1.25 : 0.8), Math.min(s.duration, 0.5), s.duration);
        const from = anchor - ((anchor - s.viewStart) * next) / span;
        setView(from, from + next);
    }, { passive: false });

    // ---- controls -----------------------------------------------------------
    playButton.addEventListener("click", togglePlay);
    video.addEventListener("click", togglePlay);
    const syncMute = () => {
        muteButton.textContent = video.muted ? "🔇" : "🔊";
        muteButton.title = video.muted ? TEXT.unmute : TEXT.mute;
    };
    muteButton.addEventListener("click", () => {
        video.muted = !video.muted;
        syncMute();
    });
    syncMute();
    startInput.addEventListener("change", () => {
        setRange("start", Number(startInput.value));
        startInput.value = s.start.toFixed(2);
        seek(s.start);
    });
    endInput.addEventListener("change", () => {
        setRange("end", Number(endInput.value));
        endInput.value = s.end.toFixed(2);
        seek(Math.max(s.start, s.end - FRAME_STEP));
    });
    // Setting an end beyond the other one moves the window there instead of
    // refusing: "start here" past the current end means a new window from here.
    const startHere = () => {
        const now = Number(video.currentTime) || 0;
        if (now >= s.end - MIN_TRIM_SECONDS) s.end = Math.min(total(), now + Math.min(MAX_TRIM_SECONDS, s.end - s.start));
        setRange("start", now);
    };
    const endHere = () => {
        const now = Number(video.currentTime) || 0;
        if (now <= s.start + MIN_TRIM_SECONDS) s.start = Math.max(0, now - Math.min(MAX_TRIM_SECONDS, s.end - s.start));
        setRange("end", now);
    };
    startAtPlayhead.addEventListener("click", startHere);
    endAtPlayhead.addEventListener("click", endHere);
    fitAllButton.addEventListener("click", () => setView(0, s.duration));
    fitSelectionButton.addEventListener("click", () => {
        const margin = (s.end - s.start) * 0.5;
        setView(s.start - margin, s.end + margin);
    });

    const close = () => {
        if (s.closed) return;
        s.closed = true;
        cancelAnimationFrame(s.raf);
        document.removeEventListener("keydown", onKeyDown, true);
        document.removeEventListener("keyup", swallowKey, true);
        document.removeEventListener("keypress", swallowKey, true);
        video.pause();
        video.removeAttribute("src");
        video.load?.();
        overlay.remove();
        if (openEditor?.close === close) openEditor = null;
    };
    const apply = () => {
        // The whole of a short file is "not trimmed", so it stays that way if
        // the file is later replaced by a longer one.
        const whole = known() && s.start <= 0.005 && s.end >= s.duration - 0.005;
        close();
        setMediaEdit(node, filename, whole ? null : { start: s.start, end: s.end }, selectedScale());
    };
    closeButton.addEventListener("click", close);
    cancelButton.addEventListener("click", close);
    applyButton.addEventListener("click", apply);
    // Only the window is given up: the scale is stored as the list shows it.
    resetButton.addEventListener("click", () => {
        close();
        setMediaEdit(node, filename, null, selectedScale());
    });
    overlay.addEventListener("pointerdown", (event) => {
        if (event.target === overlay) close();
    });
    // Nothing in here may reach the canvas underneath.
    for (const type of ["wheel", "dblclick", "contextmenu", "paste", "copy", "cut", "dragover", "drop"]) {
        overlay.addEventListener(type, (event) => event.stopPropagation());
    }

    // ---- keys ---------------------------------------------------------------
    // Captured on the document, so ComfyUI's own shortcuts (queue, delete the
    // selected node, undo) stay asleep while the editor is open wherever the
    // focus happens to be.
    function swallowKey(event) {
        event.stopPropagation();
    }
    function onKeyDown(event) {
        event.stopPropagation();
        const typing = event.target === startInput || event.target === endInput;
        if (event.key === "Escape") {
            event.preventDefault();
            close();
            return;
        }
        if (typing) {
            if (event.key === "Enter") event.target.blur();
            return;
        }
        // The list keeps its own keys (arrows, space, letters).
        if (event.target === scaleSelect) return;
        if (event.ctrlKey || event.metaKey || event.altKey) return;
        const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
        if (key === " ") {
            // A focused button would also take the space as a click.
            if (event.target instanceof HTMLButtonElement) event.target.blur();
            togglePlay();
        } else if (key === "ArrowLeft" || key === "ArrowRight") {
            video.pause();
            const step = (event.shiftKey ? 1 : FRAME_STEP) * (key === "ArrowLeft" ? -1 : 1);
            seek((s.pendingSeek ?? (Number(video.currentTime) || 0)) + step);
        } else if (key === "i") {
            startHere();
        } else if (key === "o") {
            endHere();
        } else {
            return;
        }
        event.preventDefault();
    }
    document.addEventListener("keydown", onKeyDown, true);
    document.addEventListener("keyup", swallowKey, true);
    document.addEventListener("keypress", swallowKey, true);

    document.body.append(overlay);
    dialog.focus();
    openEditor = { node, filename, close };
    refresh();
    s.raf = requestAnimationFrame(tick);
    video.src = host?.mediaLoaderEntryUrl(filename, "video") || "";
    video.load?.();
}

// A loader that is deleted takes its open editor with it.
app.registerExtension({
    name: "MiniMaxH3EasyF.MediaTrim",
    nodeCreated(node) {
        if (!host?.isMediaLoader(node)) return;
        const original = node.onRemoved;
        node.onRemoved = function h3EasyMediaTrimRemoved() {
            if (openEditor?.node === this) openEditor.close();
            return original?.apply(this, arguments);
        };
    },
});
