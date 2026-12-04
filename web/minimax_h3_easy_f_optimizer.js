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
const FORMATS = ["openai", "responses", "gemini", FORMAT_GGUF];
const REMOTE_UNLOAD_FORMATS = ["openai", "responses"];
const GGUF_MMPROJ_AUTO = "auto";
const GGUF_MMPROJ_NONE = "none";
const HTTP_TIMEOUT = { fallback: 1200, min: 10, max: 7200 };
const LOCAL_LENGTH = { fallback: 1024, min: 16, max: 32768 };
const GGUF_CONTEXT = { fallback: 16384, min: 512, max: 1048576 };
const GGUF_GPU_LAYERS = { fallback: -1, min: -1, max: 1024 };

const GGUF_ENDPOINT = "/minimax_h3_easy/gguf_models";
const CANCEL_ENDPOINT = "/minimax_h3_easy/prompt_optimize_cancel";
const UNLOAD_ENDPOINT = "/minimax_h3_easy/prompt_optimizer_unload";

export const FORK_OPTIMIZER_TEXT = Object.freeze({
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
    return forkOptimizerFormat(value) === FORMAT_GGUF;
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
    };
}

/**
 * Whether a local format has what it needs, or `null` for a format that uses
 * the API fields, so the caller falls through to upstream's own check.
 */
export function localOptimizerConfigured(state) {
    if (!isLocalOptimizerFormat(state?.api_format)) return null;
    return Boolean(String(state?.gguf_model || "").trim());
}

// --------------------------------------------------------------------------- //
// Cancel and unload
// --------------------------------------------------------------------------- //

/** A string id the server can be told to cancel. Sent as `request_id`. */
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

function modelOptions(selected, catalog = []) {
    const options = {};
    for (const name of catalog) options[name] = name;
    const wanted = String(selected || "").trim();
    if (wanted && !(wanted in options)) options[wanted] = wanted;
    if (!Object.keys(options).length) options[""] = FORK_OPTIMIZER_TEXT.ggufEmpty;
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

    // Each format uses a different half of the form, so only its own rows stay
    // visible.
    const sync = () => {
        const local = isLocalOptimizerFormat(apiFormat.value);
        for (const row of apiRows) row.hidden = local;
        httpTimeoutRow.hidden = local;
        for (const row of [hint, ggufModelRow, ggufMmprojRow, ggufContextRow, ggufGpuLayersRow, localMaxLengthRow, ggufUnload.row]) {
            row.hidden = !local;
        }
        // Describing media one at a time only means something once media is read.
        ggufDescribe.row.hidden = !local || !readMedia.checked;
        // The automatic counterpart of the unload button, offered where that
        // button is: Gemini has nothing to free, GGUF has its own switch.
        remoteUnload.row.hidden = !canRemoteUnloadFormat(apiFormat.value);
        if (local) refreshCatalog();
    };
    apiFormat.addEventListener("change", sync);
    readMedia.addEventListener("click", () => sync());

    return {
        top: [hint, httpTimeoutRow, ggufModelRow, ggufMmprojRow, ggufContextRow, ggufGpuLayersRow, localMaxLengthRow],
        bottom: [ggufDescribe.row, ggufUnload.row, remoteUnload.row],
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
        }),
    };
}
