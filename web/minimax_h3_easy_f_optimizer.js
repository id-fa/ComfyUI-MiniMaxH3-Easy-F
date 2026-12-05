// Fork-only. The editor side of optimizer_backends.py: the settings that module
// owns, the rows they add to the settings dialog, cancelling a run on the
// server, and the unload button.
//
// The upstream UI script keeps its own dialog and optimize flow; it imports this
// file and calls into it at a handful of places marked `Fork:`.
import { callPromptOptimizerRoute } from "./minimax_h3_easy_f_guard.js";

const ZH = String(globalThis.navigator?.language || "").toLowerCase().startsWith("zh");
const T = (zh, en) => (ZH ? zh : en);

// Duplicated in optimizer_backends.py - the server's normalization is the one
// that counts, these only keep the dialog from offering what it would clamp.
const FORMAT_GGUF = "gguf";
const FORMAT_CLIP = "clip";
const FORMATS = ["openai", "responses", "gemini", FORMAT_CLIP, FORMAT_GGUF];
const REMOTE_UNLOAD_FORMATS = ["openai", "responses"];
const GGUF_MMPROJ_AUTO = "auto";
const GGUF_MMPROJ_NONE = "none";
const HTTP_TIMEOUT = { fallback: 1200, min: 10, max: 7200 };
const LOCAL_LENGTH = { fallback: 1024, min: 16, max: 32768 };
const GGUF_CONTEXT = { fallback: 16384, min: 512, max: 1048576 };
const GGUF_GPU_LAYERS = { fallback: -1, min: -1, max: 1024 };

// How many stills a reference video becomes for a format with no video part.
const VIDEO_SAMPLE_DEFAULT = "4frames";
const VIDEO_SAMPLES = Array.from({ length: 11 }, (_, index) => `${index + 2}frames`);

const GGUF_ENDPOINT = "/minimax_h3_easy/gguf_models";
const CLIP_ENDPOINT = "/minimax_h3_easy/clip_models";
const CANCEL_ENDPOINT = "/minimax_h3_easy/prompt_optimize_cancel";
const UNLOAD_ENDPOINT = "/minimax_h3_easy/prompt_optimizer_unload";

export const FORK_OPTIMIZER_TEXT = Object.freeze({
    formatClip: T("\u6587\u672c\u7f16\u7801\u5668\uff08\u672c\u5730\uff09", "Text encoder (local)"),
    clipModel: T("\u6587\u672c\u7f16\u7801\u5668", "Text encoder"),
    clipEmpty: T("\u672a\u627e\u5230 .safetensors \u6587\u4ef6", "No .safetensors file found"),
    clipMissing: T("\u8bf7\u5148\u5728\u8bbe\u7f6e\u4e2d\u9009\u62e9\u6587\u672c\u7f16\u7801\u5668\u3002", "Select a text encoder in the settings first."),
    clipHint: T(
        "\u4f7f\u7528 ComfyUI \u683c\u5f0f\u7684\u6587\u672c\u7f16\u7801\u5668\uff08text_encoders / clip \u6216 prompt_expansion \u4e0b\u7684 .safetensors\uff09\u4f5c\u4e3a LLM\uff0c\u4e0d\u9700\u8981 API\u3002\u5fc5\u987b\u662f\u57fa\u4e8e LLM \u7684\u7f16\u7801\u5668\uff08Qwen3-VL\u3001Qwen3.5\u3001Gemma\uff09\uff0c\u4e0d\u80fd\u662f CLIP \u6216 T5\u3002\u5f00\u542f\u8bfb\u53d6\u5a92\u4f53\u540e\uff0c\u6bcf\u5f20\u56fe\u7247\u4f1a\u5148\u9010\u4e2a\u751f\u6210\u63cf\u8ff0\uff0c\u518d\u4f5c\u4e3a\u6587\u672c\u4f7f\u7528\u3002\u5de5\u4f5c\u6d41\u8fd0\u884c\u671f\u95f4\u4ece\u7f16\u8f91\u5668\u4f18\u5316\u4f1a\u88ab\u62d2\u7edd\u3002",
        "Runs a text encoder in ComfyUI's own format (a .safetensors under text_encoders / clip or prompt_expansion) as the LLM; no API involved. It has to be an LLM-based encoder (Qwen3-VL, Qwen3.5, Gemma), not a CLIP or T5. With Read connected media on, each image is described on its own first and passed along as text. Optimizing from the editor is refused while a workflow is running.",
    ),
    videoSample: T("视频参考帧数", "Video reference frames"),
    videoSampleOption: (count) => T(`${count} 帧`, `${count} frames`),
    formatGguf: T("GGUF（本地 llama-cpp）", "GGUF (local llama-cpp)"),
    httpTimeout: T("请求超时（秒）", "Request timeout (seconds)"),
    localMaxLength: T("生成上限 (tokens)", "Max generated tokens"),
    ggufModel: T("GGUF 模型", "GGUF model"),
    ggufMmproj: T("视觉投影 (mmproj)", "Vision projector (mmproj)"),
    ggufContext: T("上下文长度", "Context length"),
    ggufGpuLayers: T("GPU 层数 (-1 = 全部)", "GPU layers (-1 = all)"),
    ggufUnload: T("用完后卸载模型", "Unload the model after use"),
    ggufDescribe: T("逐个描述媒体", "Describe media one at a time"),
    ggufAuto: T("自动（模型旁的 mmproj）", "Auto (mmproj next to the model)"),
    ggufNone: T("不使用", "None"),
    ggufEmpty: T("未找到 .gguf 文件", "No .gguf file found"),
    ggufMissing: T("请先在设置中选择 GGUF 模型。", "Select a GGUF model in the settings first."),
    ggufHint: T(
        "通过 llama-cpp-python 加载 models/text_encoders 或 models/LLM 下的 GGUF 模型，不需要 API。读取已连接媒体需要配套的 mmproj 视觉投影文件。",
        "Loads a GGUF from models/text_encoders or models/LLM through llama-cpp-python; no API involved. Reading connected media needs a matching mmproj vision projector.",
    ),
    remoteUnloadAfter: T(
        "优化完成后卸载模型（LM Studio / Ollama）",
        "Unload the model after optimizing (LM Studio / Ollama)",
    ),
    unload: T("卸载模型", "Unload the model"),
    unloadHttp: T("卸载模型（LM Studio / Ollama）", "Unload the model (LM Studio / Ollama)"),
    unloaded: T("模型已卸载", "Model unloaded"),
    unloadIdle: T("没有已加载的模型", "No model was loaded"),
});

export const FORK_OPTIMIZER_DEFAULTS = Object.freeze({
    remote_unload_after: false,
    http_timeout: HTTP_TIMEOUT.fallback,
    local_max_length: LOCAL_LENGTH.fallback,
    gguf_model: "",
    gguf_mmproj: GGUF_MMPROJ_AUTO,
    gguf_context: GGUF_CONTEXT.fallback,
    gguf_gpu_layers: GGUF_GPU_LAYERS.fallback,
    gguf_unload_after: false,
    gguf_describe_media: false,
    clip_model: "",
    clip_unload_after: false,
    video_sample: VIDEO_SAMPLE_DEFAULT,
});

function flag(value, fallback = false) {
    if (value === undefined || value === null) return fallback;
    if (typeof value === "string") return ["1", "true", "yes", "on"].includes(value.trim().toLowerCase());
    return Boolean(value);
}

function integer(value, range) {
    const number = Math.trunc(Number(value));
    if (!Number.isFinite(number)) return range.fallback;
    return Math.min(range.max, Math.max(range.min, number));
}

/** `api_format` as the server would store it. Upstream's `ollama` is `openai`. */
export function forkOptimizerFormat(value) {
    const format = String(value || "openai").trim().toLowerCase();
    if (format === "ollama") return "openai";
    return FORMATS.includes(format) ? format : "openai";
}

export function isLocalOptimizerFormat(value) {
    return [FORMAT_GGUF, FORMAT_CLIP].includes(forkOptimizerFormat(value));
}

/** The message for a local format whose model has not been chosen. */
export function localOptimizerMissingText(value) {
    return forkOptimizerFormat(value) === FORMAT_CLIP ? FORK_OPTIMIZER_TEXT.clipMissing : FORK_OPTIMIZER_TEXT.ggufMissing;
}

export function canRemoteUnloadFormat(value) {
    return REMOTE_UNLOAD_FORMATS.includes(forkOptimizerFormat(value));
}

/** This file's keys of a settings object, normalized. Spread into upstream's. */
export function normalizeForkOptimizerSettings(source) {
    const value = source && typeof source === "object" ? source : {};
    return {
        remote_unload_after: flag(value.remote_unload_after),
        http_timeout: integer(value.http_timeout ?? HTTP_TIMEOUT.fallback, HTTP_TIMEOUT),
        local_max_length: integer(value.local_max_length ?? LOCAL_LENGTH.fallback, LOCAL_LENGTH),
        gguf_model: String(value.gguf_model || "").trim(),
        gguf_mmproj: String(value.gguf_mmproj || GGUF_MMPROJ_AUTO).trim() || GGUF_MMPROJ_AUTO,
        gguf_context: integer(value.gguf_context ?? GGUF_CONTEXT.fallback, GGUF_CONTEXT),
        gguf_gpu_layers: integer(value.gguf_gpu_layers ?? GGUF_GPU_LAYERS.fallback, GGUF_GPU_LAYERS),
        gguf_unload_after: flag(value.gguf_unload_after),
        gguf_describe_media: flag(value.gguf_describe_media),
        clip_model: String(value.clip_model || "").trim(),
        clip_unload_after: flag(value.clip_unload_after),
        video_sample: VIDEO_SAMPLES.includes(String(value.video_sample || "").toLowerCase())
            ? String(value.video_sample).toLowerCase()
            : VIDEO_SAMPLE_DEFAULT,
    };
}

/**
 * Whether a local format has what it needs, or `null` for a format that uses
 * the API fields, so the caller falls through to upstream's own check.
 */
export function localOptimizerConfigured(state) {
    if (!isLocalOptimizerFormat(state?.api_format)) return null;
    const key = forkOptimizerFormat(state.api_format) === FORMAT_CLIP ? "clip_model" : "gguf_model";
    return Boolean(String(state?.[key] || "").trim());
}

// --------------------------------------------------------------------------- //
// Cancel and unload
// --------------------------------------------------------------------------- //

/** A string id the server can be told to cancel. Sent as `request_id`. */
// --------------------------------------------------------------------------- //
// The "Optimizer settings" row as a button
// --------------------------------------------------------------------------- //

const SETTINGS_BUTTON_ROW_HEIGHT = 26;

function ensureForkStyles() {
    if (document.getElementById("h3-settings-button-style")) return;
    const style = document.createElement("style");
    style.id = "h3-settings-button-style";
    style.textContent = `
      .h3-settings-button-row {
        display: flex; align-items: center; width: 100%; height: 100%; min-height: 22px; box-sizing: border-box; padding: 0 15px;
      }
      .h3-settings-button {
        display: inline-flex; align-items: center; justify-content: center; gap: 6px; width: 100%; height: 22px;
        box-sizing: border-box; padding: 0 10px; border: 1px solid rgba(0,226,187,.5); border-radius: 11px; outline: none;
        background: rgba(0,226,187,.14); color: rgba(120,240,218,.98); cursor: pointer; user-select: none;
        font: 600 12px/1 Arial, sans-serif; white-space: nowrap; overflow: hidden;
        transition: background-color .12s ease, border-color .12s ease, color .12s ease, transform .06s ease;
      }
      .h3-settings-button:hover { background: rgba(0,226,187,.32); border-color: rgba(0,226,187,.95); color: #fff; }
      .h3-settings-button:focus-visible { border-color: rgba(0,226,187,.95); box-shadow: 0 0 0 2px rgba(0,226,187,.25); }
      .h3-settings-button:active { background: rgba(0,226,187,.46); transform: translateY(1px); }
      .h3-settings-button-icon { flex: 0 0 auto; font-size: 14px; line-height: 1; }
      .h3-settings-button-text { min-width: 0; overflow: hidden; text-overflow: ellipsis; }
      /* The settings dialog. Upstream's form is a grid with an implicit auto
         column, so one long model path in a select's menu widened every row
         past the dialog and brought up a horizontal scrollbar. */
      .h3-optimizer-settings-overlay .h3-optimizer-settings-dialog { width: min(560px, calc(100vw - 32px)); overflow-x: hidden; }
      .h3-optimizer-settings-overlay .h3-optimizer-settings-form { grid-template-columns: minmax(0, 1fr); }
      .h3-optimizer-settings-overlay .h3-optimizer-settings-select-option { white-space: normal; overflow-wrap: anywhere; text-align: left; }
    `;
    document.head.append(style);
}

function addSettingsButtonWidget(node, label, open) {
    if (typeof node.addDOMWidget === "function") {
        ensureForkStyles();
        const row = document.createElement("div");
        row.className = "h3-settings-button-row";
        const element = document.createElement("button");
        element.type = "button";
        element.className = "h3-settings-button";
        element.title = label;
        const icon = document.createElement("span");
        icon.className = "h3-settings-button-icon";
        icon.setAttribute("aria-hidden", "true");
        // U+FE0E keeps the gear a text glyph, so it takes the button's colour.
        icon.textContent = "\u2699\uFE0E";
        const text = document.createElement("span");
        text.className = "h3-settings-button-text";
        text.textContent = label;
        element.append(icon, text);
        // Keep the press from starting a node drag on the canvas underneath.
        element.addEventListener("pointerdown", (event) => event.stopPropagation());
        element.addEventListener("click", (event) => {
            event.preventDefault();
            event.stopPropagation();
            open();
        });
        row.append(element);
        try {
            const widget = node.addDOMWidget("prompt_optimizer_settings", "h3_settings_button", row, {
                getValue: () => false,
                setValue: () => {},
                margin: 0,
                // Equal bounds: the prompt editor is the only row that may grow.
                getMinHeight: () => SETTINGS_BUTTON_ROW_HEIGHT,
                getMaxHeight: () => SETTINGS_BUTTON_ROW_HEIGHT,
            });
            if (widget) {
                // A DOM widget is a "growable" row: the Nodes 2.0 grid gives it
                // `auto` instead of `min-content` whenever it has a
                // `computeLayoutSize` at all, and auto rows share a taller
                // node's spare height. Shadow it, and give the canvas layout a
                // fixed `computeSize` (which it pads by 4 px itself), so the
                // prompt editor keeps all of the spare space.
                widget.computeLayoutSize = undefined;
                widget.computeSize = (width) => [Number(width) || 0, SETTINGS_BUTTON_ROW_HEIGHT - 4];
                widget.__h3ConditionalRowHeight = SETTINGS_BUTTON_ROW_HEIGHT;
                return widget;
            }
        } catch { /* Fall through to the canvas button. */ }
        row.remove();
    }
    try {
        return node.addWidget("button", "prompt_optimizer_settings", false, open);
    } catch {
        return null;
    }
}

/**
 * Swap upstream's `prompt_optimizer_settings` toggle for a button. The toggle
 * only ever opened the settings dialog and reset itself, which a switch does
 * not say.
 *
 * The button keeps the toggle's name, its position and a serialized `false`,
 * so `widgets_values` stays positional for upstream's
 * `repairConfiguredWidgetValues` and the server still receives its BOOLEAN.
 * Works for every node that has the row. `ui`: `label`, `open()`,
 * `setNodeSizeExact`, `refreshVueNodeWidgets`.
 */
export function installPromptOptimizerSettingsButton(node, ui) {
    const widgets = node?.widgets;
    if (!Array.isArray(widgets) || typeof node.addWidget !== "function") return;
    const index = widgets.findIndex((widget) => widget?.name === "prompt_optimizer_settings");
    const toggle = widgets[index];
    if (!toggle || toggle.__h3SettingsButton) return;
    const size = Array.isArray(node.size) ? [...node.size] : null;
    const button = addSettingsButtonWidget(node, ui.label, ui.open);
    if (!button || button === toggle) return;
    button.__h3SettingsButton = true;
    // Upstream binds its toggle handler to widgets that lack this flag.
    button.__h3PromptOptimizerCallbackBound = true;
    button.label = ui.label;
    button.serialize = true;
    try { toggle.element?.remove?.(); } catch { /* Already detached. */ }
    const list = node.widgets;
    const added = list.indexOf(button);
    if (added >= 0) list.splice(added, 1);
    const at = list.indexOf(toggle);
    if (at >= 0) list.splice(at, 1, button);
    else list.splice(Math.min(index, list.length), 0, button);
    // addWidget grows the node for the extra row that was just removed again.
    if (size) ui.setNodeSizeExact(node, size);
    ui.refreshVueNodeWidgets(node);
    node._widgetSlotsDirty = true;
    node.setDirtyCanvas?.(true, true);
}

export function newPromptOptimizerRequestId() {
    return globalThis.crypto?.randomUUID?.() || `h3-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

/**
 * Tell the server to stop the run with this id. Aborting the fetch only frees
 * the editor: a local model would keep generating, and keep its VRAM.
 */
export function cancelPromptOptimizerRequest(requestId) {
    if (!requestId) return;
    callPromptOptimizerRoute(CANCEL_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: String(requestId) }),
    }).catch(() => {});
}

/**
 * The toolbar button that frees whatever the configured backend holds: this
 * process's GGUF, or the model on LM Studio / Ollama. It is the explicit way to
 * hand the VRAM back before queueing the graph. `notify(message, severity)` is
 * the caller's toast.
 */
export function makePromptOptimizerUnloadButton(notify) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "h3-prompt-editor-tool h3-prompt-editor-unload";
    button.textContent = "⏏";
    button.title = FORK_OPTIMIZER_TEXT.unload;
    button.setAttribute("aria-label", button.title);
    button.addEventListener("pointerdown", (event) => {
        event.preventDefault();
        event.stopPropagation();
    });
    button.addEventListener("click", async (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (button.disabled) return;
        button.disabled = true;
        try {
            // Unloading takes as long as the server takes; no frontend timeout.
            const response = await callPromptOptimizerRoute(UNLOAD_ENDPOINT, { method: "POST", timeoutMs: null });
            const data = await response.json().catch(() => ({}));
            if (!response.ok || !data?.ok) throw new Error(data?.error || `HTTP ${response.status}`);
            // `detail` is the server's own wording, e.g. which models it does
            // have resident when the configured one is not among them.
            notify(
                data.unloaded ? FORK_OPTIMIZER_TEXT.unloaded : String(data.detail || FORK_OPTIMIZER_TEXT.unloadIdle),
                data.unloaded ? "success" : "info",
            );
        } catch (error) {
            notify(String(error?.message || error), "error");
        } finally {
            button.disabled = Boolean(button.__h3Pending);
        }
    });
    return button;
}

/** Show the unload button only where there is something it can free. */
export function syncPromptOptimizerUnloadButton(button, state, pending) {
    if (!button) return;
    const local = isLocalOptimizerFormat(state?.api_format);
    button.hidden = !(local || canRemoteUnloadFormat(state?.api_format));
    button.title = local ? FORK_OPTIMIZER_TEXT.unload : FORK_OPTIMIZER_TEXT.unloadHttp;
    button.setAttribute("aria-label", button.title);
    button.__h3Pending = Boolean(pending);
    button.disabled = Boolean(pending);
}

// --------------------------------------------------------------------------- //
// Settings dialog rows
// --------------------------------------------------------------------------- //

async function loadGgufCatalog() {
    const response = await callPromptOptimizerRoute(GGUF_ENDPOINT);
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data?.ok) throw new Error(data?.error || `HTTP ${response.status}`);
    return {
        models: Array.isArray(data.models) ? data.models : [],
        mmproj: Array.isArray(data.mmproj) ? data.mmproj : [],
    };
}

async function loadClipCatalog() {
    const response = await callPromptOptimizerRoute(CLIP_ENDPOINT);
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data?.ok) throw new Error(data?.error || `HTTP ${response.status}`);
    return Array.isArray(data.models) ? data.models : [];
}

// The dialog's select takes `{ value: label }`. A configured file the scan no
// longer finds stays listed rather than silently becoming a different one; the
// server reports it clearly.
function mmprojOptions(selected, catalog = []) {
    const options = { [GGUF_MMPROJ_AUTO]: FORK_OPTIMIZER_TEXT.ggufAuto, [GGUF_MMPROJ_NONE]: FORK_OPTIMIZER_TEXT.ggufNone };
    for (const name of catalog) options[name] = name;
    const wanted = String(selected || "").trim();
    if (wanted && !(wanted in options)) options[wanted] = wanted;
    return options;
}

function modelOptions(selected, catalog = [], emptyLabel = FORK_OPTIMIZER_TEXT.ggufEmpty) {
    const options = {};
    for (const name of catalog) options[name] = name;
    const wanted = String(selected || "").trim();
    if (wanted && !(wanted in options)) options[wanted] = wanted;
    if (!Object.keys(options).length) options[""] = emptyLabel;
    return options;
}

/**
 * Build this fork's rows for upstream's settings dialog.
 *
 * `ui` is the dialog's own toolkit, so the rows look like its neighbours:
 * `makeRow(label, control)`, `makeSelect(value, null, options)`,
 * `makeSwitch(value)`. `apiRows` are upstream's URL / key / model rows, hidden
 * for a local format; `readMedia` and `optimizeOnRunRow` are upstream's too.
 *
 * Returns `{ top, bottom, values(), sync() }`: `top` goes right after the API
 * format row, `bottom` after upstream's switches, `values()` is spread into the
 * object that is saved, and `sync()` re-applies visibility.
 */
export function buildForkOptimizerSettings({ settings, apiFormat, ui, apiRows, readMedia, onError }) {
    ensureForkStyles();
    const numberInput = (value, range, step) => {
        const input = document.createElement("input");
        input.className = "h3-optimizer-settings-control";
        input.type = "number";
        input.min = String(range.min);
        input.max = String(range.max);
        input.step = String(step);
        input.value = String(value);
        return input;
    };
    const switchRow = (label, value) => {
        const row = document.createElement("div");
        row.className = "h3-optimizer-settings-check";
        const control = ui.makeSwitch(value);
        control.setAttribute("aria-label", label);
        const text = document.createElement("span");
        text.textContent = label;
        row.append(text, control);
        return { row, control };
    };

    const hint = document.createElement("p");
    hint.className = "h3-optimizer-settings-hint";
    hint.textContent = FORK_OPTIMIZER_TEXT.ggufHint;
    const httpTimeout = numberInput(settings.http_timeout, HTTP_TIMEOUT, 10);
    const localMaxLength = numberInput(settings.local_max_length, LOCAL_LENGTH, 16);
    const ggufContext = numberInput(settings.gguf_context, GGUF_CONTEXT, 512);
    const ggufGpuLayers = numberInput(settings.gguf_gpu_layers, GGUF_GPU_LAYERS, 1);
    // Seeded with the saved files: the select drops an initial value it cannot
    // find, and the catalog only arrives once the format is chosen.
    const ggufModel = ui.makeSelect(settings.gguf_model, null, modelOptions(settings.gguf_model));
    const ggufMmproj = ui.makeSelect(settings.gguf_mmproj, null, mmprojOptions(settings.gguf_mmproj));
    const ggufUnload = switchRow(FORK_OPTIMIZER_TEXT.ggufUnload, settings.gguf_unload_after);
    const ggufDescribe = switchRow(FORK_OPTIMIZER_TEXT.ggufDescribe, settings.gguf_describe_media);
    const remoteUnload = switchRow(FORK_OPTIMIZER_TEXT.remoteUnloadAfter, settings.remote_unload_after);
    const clipModel = ui.makeSelect(
        settings.clip_model, null, modelOptions(settings.clip_model, [], FORK_OPTIMIZER_TEXT.clipEmpty),
    );
    const clipUnload = switchRow(FORK_OPTIMIZER_TEXT.ggufUnload, settings.clip_unload_after);
    const clipModelRow = ui.makeRow(FORK_OPTIMIZER_TEXT.clipModel, clipModel);
    const videoSample = ui.makeSelect(
        settings.video_sample,
        null,
        Object.fromEntries(VIDEO_SAMPLES.map((value) => [value, FORK_OPTIMIZER_TEXT.videoSampleOption(parseInt(value, 10))])),
    );
    const videoSampleRow = ui.makeRow(FORK_OPTIMIZER_TEXT.videoSample, videoSample);

    const httpTimeoutRow = ui.makeRow(FORK_OPTIMIZER_TEXT.httpTimeout, httpTimeout);
    const ggufModelRow = ui.makeRow(FORK_OPTIMIZER_TEXT.ggufModel, ggufModel);
    const ggufMmprojRow = ui.makeRow(FORK_OPTIMIZER_TEXT.ggufMmproj, ggufMmproj);
    const ggufContextRow = ui.makeRow(FORK_OPTIMIZER_TEXT.ggufContext, ggufContext);
    const ggufGpuLayersRow = ui.makeRow(FORK_OPTIMIZER_TEXT.ggufGpuLayers, ggufGpuLayers);
    const localMaxLengthRow = ui.makeRow(FORK_OPTIMIZER_TEXT.localMaxLength, localMaxLength);

    let catalogLoaded = false;
    const refreshCatalog = () => {
        if (catalogLoaded) return;
        catalogLoaded = true;
        loadGgufCatalog().then((catalog) => {
            // Read the current choices first: setOptions drops a value the new
            // list does not contain, so both lists are built to include it.
            const selectedModel = ggufModel.value;
            ggufModel.setOptions(modelOptions(selectedModel, catalog.models));
            if (selectedModel) ggufModel.value = selectedModel;
            const selectedMmproj = ggufMmproj.value;
            ggufMmproj.setOptions(mmprojOptions(selectedMmproj, catalog.mmproj));
            ggufMmproj.value = selectedMmproj;
        }).catch((error) => {
            catalogLoaded = false;
            onError?.(error);
        });
    };

    let clipCatalogLoaded = false;
    const refreshClipCatalog = () => {
        if (clipCatalogLoaded) return;
        clipCatalogLoaded = true;
        loadClipCatalog().then((names) => {
            const selected = clipModel.value;
            clipModel.setOptions(modelOptions(selected, names, FORK_OPTIMIZER_TEXT.clipEmpty));
            if (selected) clipModel.value = selected;
        }).catch((error) => {
            clipCatalogLoaded = false;
            onError?.(error);
        });
    };

    // Each format uses a different half of the form, so only its own rows stay
    // visible.
    const sync = () => {
        const format = forkOptimizerFormat(apiFormat.value);
        const gguf = format === FORMAT_GGUF;
        const clip = format === FORMAT_CLIP;
        const local = gguf || clip;
        for (const row of apiRows) row.hidden = local;
        httpTimeoutRow.hidden = local;
        hint.hidden = !local;
        hint.textContent = clip ? FORK_OPTIMIZER_TEXT.clipHint : FORK_OPTIMIZER_TEXT.ggufHint;
        localMaxLengthRow.hidden = !local;
        for (const row of [ggufModelRow, ggufMmprojRow, ggufContextRow, ggufGpuLayersRow, ggufUnload.row]) {
            row.hidden = !gguf;
        }
        clipModelRow.hidden = !clip;
        clipUnload.row.hidden = !clip;
        if (clip) refreshClipCatalog();
        // Stills are how every format but Gemini sees a video, and only once
        // media is read at all.
        videoSampleRow.hidden = !readMedia.checked || format === "gemini";
        // Describing media one at a time is a GGUF choice (the text encoder
        // always does), and only means something once media is read.
        ggufDescribe.row.hidden = !gguf || !readMedia.checked;
        // The automatic counterpart of the unload button, offered where that
        // button is: Gemini has nothing to free, GGUF has its own switch.
        remoteUnload.row.hidden = !canRemoteUnloadFormat(apiFormat.value);
        if (gguf) refreshCatalog();
    };
    apiFormat.addEventListener("change", sync);
    readMedia.addEventListener("click", () => sync());

    return {
        top: [
            hint, httpTimeoutRow, ggufModelRow, ggufMmprojRow, ggufContextRow, ggufGpuLayersRow, clipModelRow,
            localMaxLengthRow,
        ],
        bottom: [videoSampleRow, ggufDescribe.row, ggufUnload.row, clipUnload.row, remoteUnload.row],
        sync,
        values: () => ({
            remote_unload_after: remoteUnload.control.checked,
            http_timeout: httpTimeout.value,
            local_max_length: localMaxLength.value,
            gguf_model: ggufModel.value,
            gguf_mmproj: ggufMmproj.value,
            gguf_context: ggufContext.value,
            gguf_gpu_layers: ggufGpuLayers.value,
            gguf_unload_after: ggufUnload.control.checked,
            gguf_describe_media: ggufDescribe.control.checked,
            clip_model: clipModel.value,
            clip_unload_after: clipUnload.control.checked,
            video_sample: videoSample.value,
        }),
    };
}
