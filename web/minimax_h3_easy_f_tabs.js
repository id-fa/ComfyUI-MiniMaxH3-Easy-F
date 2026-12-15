// Fork-only. Prompt tabs: several prompts in one node, each a pair of a
// Source prompt (what you write) and an Optimized prompt (what the optimizer
// made of it), plus "force optimize on run".
//
// Upstream's editor edits exactly one document, `node.properties[DOC_PROP]`,
// and everything it does - rendering, mentions, undo, the optimizer, the
// prompt that is queued - reads that one property. This file leaves the
// editor alone and swaps documents in and out underneath it:
//
//   node.properties["minimax_h3_prompt_tabs"] = {
//       index,                                   // the open tab
//       force,                                   // force optimize on run
//       tabs: [{ label, field, source, optimized, optimizedMarker }],
//   }
//
// `field` is which of the tab's two prompts the editor is showing. THE LIVE
// DOCUMENT IS THE TRUTH FOR THE SHOWN SLOT: the copy inside `tabs` is only
// brought up to date by `commit()`, which runs before every switch and before
// the node is serialized. Read a slot through `slotDoc()`, never directly.
//
// What is shown is what runs. There is no hidden "effective prompt": queueing
// with Source shown sends Source, with Optimized shown sends Optimized.
const ZH = String(globalThis.navigator?.language || "").toLowerCase().startsWith("zh");
const T = (zh, en) => (ZH ? zh : en);

export const PROMPT_TABS_PROP = "minimax_h3_prompt_tabs";
export const PROMPT_TAB_LABEL_WIDGET = "prompt_tab_label";
const FIELD_SOURCE = "source";
const FIELD_OPTIMIZED = "optimized";
const MAX_TABS = 12;
// One row of tabs. The strip wraps, so its real height is measured
// (`trackStripHeight`) and this is only what it is before that.
const STRIP_HEIGHT = 24;
const TAB_HEIGHT = 17;
const HEIGHT_VAR = "--h3-prompt-tabs-height";
// The row upstream already reserves under the text (its `padding-bottom`).
const FOOTER_HEIGHT = 24;

const TEXT = {
    tabPrefix: T("标签", "Tab"),
    add: T("新建标签", "New tab"),
    remove: T("删除标签", "Delete tab"),
    removeConfirm: T("确定删除该标签的提示词？", "Delete this tab and its prompts?"),
    moveLeft: T("左移", "Move left"),
    moveRight: T("右移", "Move right"),
    renameHint: T("双击重命名", "Double-click to rename"),
    source: T("原文", "Source"),
    optimized: T("优化后", "Optimized"),
    sourceHint: T(
        "你写的提示词。优化始终从这里读取。显示的那一个就是生成时使用的那一个。",
        "The prompt you write. Optimization always reads this one. Whichever of the two is shown is the one that is generated from.",
    ),
    optimizedHint: T(
        "优化结果，可手动编辑。显示的那一个就是生成时使用的那一个，并且不会在运行时再次优化。",
        "The optimizer's result, editable by hand. Whichever of the two is shown is the one that is generated from, and this one is not optimized again when the workflow runs.",
    ),
    force: T("运行时强制优化", "Force optimize on run"),
    forceHint: T(
        "每次运行都从“原文”重新优化，并覆盖“优化后”。不受设置中“运行工作流时自动优化”的影响。",
        "Every run optimizes again from Source and overwrites Optimized, whatever \"Optimize when workflow runs\" in the settings says.",
    ),
};

let host = null;

/**
 * `helpers`, from the upstream script: `DOC_PROP`, `MARKER_PROP`, `getWidget`,
 * `renderEditorFromNode`, `syncPromptFromEditor`, `resetPromptHistory`,
 * `promptTextForOptimizer`, `closeMentionMenu`, `promptInputIsConnected`,
 * `supportsForce(node)`, `hideConditionalWidget`, `setNodeSizeExact`,
 * `setWidgetOption`, `refreshVueNodeWidgets`.
 */
export function configureForkPromptTabs(helpers) {
    host = helpers;
}

// Tabs exist on the main node only. Context Segments, Selected Video Context
// and H3 Image keep upstream's plain editor: their nodes are laid out around a
// shorter editor that has no room for the strip, and the server-side half
// (force, the label output) is the main node's alone.
function enabled(node) {
    return Boolean(host && node && host.supportsForce(node));
}

/** The transport inputs this feature adds; the upstream script prunes their sockets. */
export function isPromptTabsTransportInputName(name) {
    return name === "prompt_optimizer_force" || name === PROMPT_TAB_LABEL_WIDGET;
}

// --------------------------------------------------------------------------- //
// State
// --------------------------------------------------------------------------- //

function clone(value) {
    return value == null ? null : JSON.parse(JSON.stringify(value));
}

function emptyDoc() {
    return { version: 1, text: "", parts: [] };
}

function docHasText(doc) {
    if (!doc) return false;
    if (String(doc.text || "").trim()) return true;
    return Array.isArray(doc.parts) && doc.parts.some((part) => part?.type === "mention" || String(part?.text || "").trim());
}

function defaultLabel(index) {
    return `${TEXT.tabPrefix} ${index + 1}`;
}

function normalField(value) {
    return value === FIELD_OPTIMIZED ? FIELD_OPTIMIZED : FIELD_SOURCE;
}

/**
 * The node's tab state, created on first use. A node that has none yet (a new
 * node, or a workflow saved by upstream) gets one tab whose Source is whatever
 * the editor holds.
 */
function tabState(node) {
    node.properties ||= {};
    let state = node.properties[PROMPT_TABS_PROP];
    if (!state || typeof state !== "object" || !Array.isArray(state.tabs) || !state.tabs.length) {
        state = {
            index: 0,
            force: false,
            tabs: [{ label: defaultLabel(0), field: FIELD_SOURCE, source: clone(node.properties[host.DOC_PROP]), optimized: null }],
        };
        node.properties[PROMPT_TABS_PROP] = state;
    }
    const index = Number(state.index);
    state.index = Number.isFinite(index) ? Math.min(state.tabs.length - 1, Math.max(0, Math.floor(index))) : 0;
    state.force = Boolean(state.force);
    for (const tab of state.tabs) tab.field = normalField(tab.field);
    return state;
}

function activeTab(node) {
    const state = tabState(node);
    return state.tabs[state.index];
}

/** Copy the live document (and its optimization marker) into the shown slot. */
function commit(node) {
    if (!host || !node) return;
    if (node.__h3Editor) host.syncPromptFromEditor(node, false);
    const tab = activeTab(node);
    tab[tab.field] = clone(node.properties[host.DOC_PROP]) || emptyDoc();
    if (tab.field === FIELD_OPTIMIZED) tab.optimizedMarker = clone(node.properties[host.MARKER_PROP]);
}

/** A slot's document, the live one included. */
function slotDoc(node, tab, field) {
    if (tab === activeTab(node) && tab.field === field) return node.properties[host.DOC_PROP] || null;
    return tab[field] || null;
}

/** Put the active tab's shown slot into the editor. */
function load(node) {
    const tab = activeTab(node);
    const doc = clone(tab[tab.field]) || emptyDoc();
    node.properties[host.DOC_PROP] = doc;
    // The marker says "this text is an optimization result of X"; it belongs
    // to the Optimized slot it was issued for and to nothing else.
    if (tab.field === FIELD_OPTIMIZED && tab.optimizedMarker) node.properties[host.MARKER_PROP] = clone(tab.optimizedMarker);
    else delete node.properties[host.MARKER_PROP];
    const widget = host.getWidget(node, "prompt");
    if (widget) {
        widget.value = String(doc.text || "");
        if (widget._state) widget._state.value = widget.value;
    }
    // Upstream's ✦ remembers the last source/result pair in memory; it is about
    // the document that was just swapped out.
    node.__h3OptimizerSourcePrompt = null;
    node.__h3OptimizerLastResult = null;
    node.__h3RawPromptNeedsSync = false;
    host.closeMentionMenu(node);
    host.renderEditorFromNode(node, true);
    host.syncPromptFromEditor(node, false);
    // One undo stack cannot span two documents.
    host.resetPromptHistory(node);
    syncPromptTabStrip(node);
    node.graph?.change?.();
    node.setDirtyCanvas?.(true, true);
}

function show(node, index, field = null) {
    commit(node);
    const state = tabState(node);
    state.index = Math.min(state.tabs.length - 1, Math.max(0, index));
    if (field) state.tabs[state.index].field = normalField(field);
    load(node);
}

// What the older line of this fork (`1.0.13-modN`) saved.
const LEGACY_TAB_INDEX_PROP = "minimax_h3_prompt_tab_index";
const LEGACY_OPTIMIZED_DOC_PROP = "minimax_h3_prompt_optimized_doc";

/**
 * Turn the prompts a `1.0.13-modN` workflow saved into this branch's tab state.
 * Called from `onConfigure` before the editor is rendered, with the raw
 * `widgets_values` (before upstream's repair trims them).
 *
 * That line stored the tabs as a bare array of `{ label, source, optimized }`
 * with the open tab's index in a property of its own, and before it had tabs,
 * one Source and one Optimized document. It ran "Optimized if it holds text,
 * else Source", so that is the field each tab opens on here - the workflow
 * then generates from the same prompt it did before. `tabState` would throw an
 * array away as "no state", which is how these prompts used to be lost.
 */
export function migrateLegacyPromptTabs(node, widgetValues) {
    if (!enabled(node)) return;
    node.properties ||= {};
    const props = node.properties;
    const stored = props[PROMPT_TABS_PROP];
    let legacy = null;
    if (Array.isArray(stored) && stored.length) legacy = stored;
    else if ((!stored || typeof stored !== "object") && props[LEGACY_OPTIMIZED_DOC_PROP]) {
        legacy = [{ source: props[host.DOC_PROP], optimized: props[LEGACY_OPTIMIZED_DOC_PROP] }];
    }
    if (legacy) {
        const tabs = legacy.slice(0, MAX_TABS).map((entry, index) => {
            const source = entry && typeof entry === "object" ? entry : {};
            const optimized = docHasText(source.optimized) ? clone(source.optimized) : null;
            return {
                label: String(source.label || "").trim().slice(0, 40) || defaultLabel(index),
                field: optimized ? FIELD_OPTIMIZED : FIELD_SOURCE,
                source: clone(source.source) || emptyDoc(),
                optimized,
            };
        });
        const index = Number(props[LEGACY_TAB_INDEX_PROP]);
        // Its widgets ended `..., force, fit target, fit, align`.
        const values = Array.isArray(widgetValues) ? widgetValues : [];
        const force = values.length >= 18 && values[values.length - 4] === true
            && typeof values[values.length - 3] === "string";
        const state = {
            index: Number.isFinite(index) ? Math.min(tabs.length - 1, Math.max(0, Math.floor(index))) : 0,
            force,
            tabs,
        };
        props[PROMPT_TABS_PROP] = state;
        const tab = state.tabs[state.index];
        // The live document is the truth for the shown slot.
        const doc = clone(tab[tab.field]) || emptyDoc();
        props[host.DOC_PROP] = doc;
        // Issued by another build for another document layout.
        delete props[host.MARKER_PROP];
        const widget = host.getWidget(node, "prompt");
        if (widget) {
            widget.value = String(doc.text || "");
            if (widget._state) widget._state.value = widget.value;
        }
        node.__h3PromptTabsSignature = "";
    }
    delete props[LEGACY_TAB_INDEX_PROP];
    delete props[LEGACY_OPTIMIZED_DOC_PROP];
}

/** Inputs the older line of the fork had and this branch dropped; pruned from loaded workflows. */
export function isRetiredForkInputName(name) {
    return name === "optimizer_clip";
}

/** The open tab's label, for the hidden `prompt_tab_label` widget and the server. */
export function activePromptTabLabel(node) {
    // Reads the property without creating it: a widget can be read before the
    // node is configured, and creating the state that early would shadow the
    // saved one.
    const state = node?.properties?.[PROMPT_TABS_PROP];
    if (!state || !Array.isArray(state.tabs) || !state.tabs.length) return defaultLabel(0);
    const stored = Number(state.index);
    const index = Number.isFinite(stored) ? Math.min(state.tabs.length - 1, Math.max(0, Math.floor(stored))) : 0;
    return String(state.tabs[index]?.label || "").trim() || defaultLabel(index);
}

// --------------------------------------------------------------------------- //
// What the upstream script asks
// --------------------------------------------------------------------------- //

/** Bring the stored copy up to date and hand `info` a plain (non-reactive) copy. */
export function serializePromptTabs(node, info) {
    if (!enabled(node) || !node.properties?.[PROMPT_TABS_PROP]) return;
    commit(node);
    if (info) {
        info.properties ||= {};
        info.properties[PROMPT_TABS_PROP] = clone(node.properties[PROMPT_TABS_PROP]);
    }
}

/**
 * Called first in upstream's `setPromptFromOptimizedText`, which is about to
 * overwrite the live document with an optimizer's result. Whatever is shown is
 * saved to its slot, and the result goes to the tab's Optimized slot - so the
 * Source prompt survives every optimization.
 */
export function beforeOptimizedPromptWrite(node) {
    if (!enabled(node)) return;
    commit(node);
    activeTab(node).field = FIELD_OPTIMIZED;
}

/** Called last in the same function: the undo stack must not reach back into Source. */
export function afterOptimizedPromptWrite(node) {
    if (!enabled(node)) return;
    host.resetPromptHistory(node);
    syncPromptTabStrip(node);
}

/** Run `fn` with `doc` as the live document, then put the real one back. */
function withDoc(node, doc, fn) {
    const live = node.properties[host.DOC_PROP];
    const widget = host.getWidget(node, "prompt");
    const value = widget?.value;
    node.properties[host.DOC_PROP] = doc;
    if (widget) widget.value = String(doc?.text || "");
    try {
        return fn();
    } finally {
        node.properties[host.DOC_PROP] = live;
        if (widget) widget.value = value;
    }
}

/**
 * The text ✦ should optimize when it is not what the editor shows: with the
 * Optimized field open, optimizing again starts from Source, not from the
 * previous result. `null` means "what the editor shows".
 */
export function optimizerSourceText(node) {
    if (!enabled(node)) return null;
    const tab = activeTab(node);
    if (tab.field !== FIELD_OPTIMIZED || !docHasText(tab.source)) return null;
    return withDoc(node, clone(tab.source), () => host.promptTextForOptimizer(node));
}

/**
 * The fork's part of the queued prompt for this node. `buildPrompt()` is
 * upstream's own serializer for the live document.
 *
 * - Optimized shown: it is used as it stands. Upstream's
 *   `prompt_optimizer_prompt_connected` is what switches run-time optimization
 *   off on the server, so it is set for this case too.
 * - Force optimize on run: the Source prompt is sent whichever field is shown,
 *   so a run never optimizes its own previous output, and the server is told
 *   to optimize regardless of the setting and the marker.
 */
export function applyPromptTabsToPrompt(promptNode, node, hasPromptConnection, buildPrompt) {
    if (!promptNode?.inputs) return;
    delete promptNode.inputs.prompt_optimizer_force;
    delete promptNode.inputs[PROMPT_TAB_LABEL_WIDGET];
    if (!enabled(node)) return;
    promptNode.inputs[PROMPT_TAB_LABEL_WIDGET] = activePromptTabLabel(node);
    if (hasPromptConnection) return;
    commit(node);
    const state = tabState(node);
    const tab = state.tabs[state.index];
    if (state.force && docHasText(tab.source)) {
        promptNode.inputs.prompt_optimizer_force = true;
        promptNode.inputs.prompt_optimizer_prompt_connected = false;
        if (tab.field !== FIELD_SOURCE) promptNode.inputs.prompt = withDoc(node, clone(tab.source), buildPrompt);
        return;
    }
    if (tab.field === FIELD_OPTIMIZED && docHasText(node.properties[host.DOC_PROP])) {
        promptNode.inputs.prompt_optimizer_prompt_connected = true;
    }
}

// --------------------------------------------------------------------------- //
// The strip above the editor
// --------------------------------------------------------------------------- //

function ensureStyles() {
    if (document.getElementById("h3-prompt-tabs-style")) return;
    const style = document.createElement("style");
    style.id = "h3-prompt-tabs-style";
    const font = `600 11px/1 Consolas, "Courier New", monospace`;
    style.textContent = `
      /* Upstream floats its status and tools over the last 24px of the editor
         and pads the text by as much, but padding scrolls: a long prompt runs
         underneath them. With the toggle there too that was hard to read, so
         the editor ends above that row and the row becomes a footer. */
      .h3-prompt-editor-wrap.has-prompt-tabs .h3-prompt-editor {
        padding-top: calc(var(${HEIGHT_VAR}, ${STRIP_HEIGHT}px) + 3px); padding-bottom: var(--h3-native-widget-padding, 2px);
        height: calc(100% - ${FOOTER_HEIGHT}px); max-height: calc(100% - ${FOOTER_HEIGHT}px);
      }
      .h3-prompt-tabs {
        position: absolute; top: 0; left: 0; right: 0; z-index: 4; display: flex; align-items: stretch;
        min-height: ${STRIP_HEIGHT}px; box-sizing: border-box; padding: 3px 4px; user-select: none;
        background-color: var(--h3-native-widget-bg, var(--comfy-input-bg, #222));
        border-bottom: 1px solid var(--h3-native-widget-outline, rgba(255,255,255,.1));
      }
      /* Wraps onto as many rows as the tabs need: in a narrow node a row that
         scrolled left the last tabs and "+" out of reach. */
      .h3-prompt-tabs-list { display: flex; flex-wrap: wrap; align-items: stretch; align-content: flex-start; gap: 3px; flex: 1 1 auto; min-width: 0; }
      /* The footer under the editor. Upstream's tools (z-index 3, about 106px
         from the right edge) sit on top of it; its status is moved inside so
         it cannot overlap the toggle. */
      .h3-prompt-fields-bar {
        position: absolute; left: 0; right: 0; bottom: 0; z-index: 2; display: flex; align-items: stretch; gap: 6px;
        height: ${FOOTER_HEIGHT}px; box-sizing: border-box; padding: 3px 118px 3px 4px; overflow: hidden; user-select: none;
        background-color: var(--h3-native-widget-bg, var(--comfy-input-bg, #222));
        border-top: 1px solid var(--h3-native-widget-outline, rgba(255,255,255,.1));
      }
      .h3-prompt-fields-bar .h3-prompt-editor-status { position: static; flex: 0 1 auto; min-width: 0; max-width: none; }
      .h3-prompt-tab, .h3-prompt-tab-add, .h3-prompt-field, .h3-prompt-force {
        appearance: none; display: inline-flex; align-items: center; gap: 2px; flex: 0 0 auto; margin: 0; padding: 0 6px;
        border: 1px solid var(--h3-native-widget-outline, rgba(255,255,255,.12)); border-radius: 4px; outline: none;
        background: transparent; color: var(--h3-native-widget-text, rgba(255,255,255,.78)); opacity: .45; cursor: pointer;
        font: ${font}; letter-spacing: 0; white-space: nowrap;
        transition: opacity .12s ease, background-color .12s ease, border-color .12s ease;
      }
      .h3-prompt-tab, .h3-prompt-tab-add { height: ${TAB_HEIGHT}px; box-sizing: border-box; }
      .h3-prompt-tab { max-width: min(200px, 100%); padding: 0 3px 0 6px; }
      .h3-prompt-tab:hover, .h3-prompt-field:hover, .h3-prompt-force:hover { opacity: .75; background: rgba(255,255,255,.045); }
      .h3-prompt-tab.is-active, .h3-prompt-field.is-active, .h3-prompt-force.is-active {
        opacity: .95; background: rgba(0,226,187,.07); border-color: rgba(0,226,187,.28); color: rgba(190,255,244,.96);
      }
      .h3-prompt-tab-label { min-width: 0; overflow: hidden; text-overflow: ellipsis; }
      .h3-prompt-tab-rename {
        width: 108px; height: 15px; margin: 0; padding: 0 3px; border: 1px solid rgba(0,226,187,.4); border-radius: 3px;
        outline: none; background: var(--h3-native-widget-bg, #222); color: var(--h3-native-widget-text, #ddd); font: ${font};
      }
      .h3-prompt-tab-move, .h3-prompt-tab-close {
        appearance: none; display: inline-flex; align-items: center; justify-content: center; flex: 0 0 auto;
        width: 12px; height: 13px; padding: 0; border: 0; border-radius: 3px; background: transparent; color: inherit;
        cursor: pointer; font: ${font}; opacity: .72;
      }
      .h3-prompt-tab-move:hover, .h3-prompt-tab-close:hover { opacity: 1; background: rgba(255,255,255,.12); }
      .h3-prompt-tab-add { width: 18px; padding: 0; justify-content: center; color: rgba(160,255,178,.9); }
      .h3-prompt-tab-add:hover:not(:disabled) { opacity: .85; background: rgba(160,255,178,.1); }
      .h3-prompt-tab-add:disabled { opacity: .16; cursor: not-allowed; }
      .h3-prompt-fields { display: inline-flex; align-items: stretch; flex: 0 0 auto; }
      .h3-prompt-field:first-child { border-radius: 4px 0 0 4px; }
      .h3-prompt-field:last-child { border-radius: 0 4px 4px 0; margin-left: -1px; }
      .h3-prompt-field-dot { width: 5px; height: 5px; border-radius: 50%; background: currentColor; opacity: .9; }
      .h3-prompt-force { width: 20px; padding: 0; justify-content: center; }
      .h3-prompt-force.is-active { background: rgba(255,186,73,.12); border-color: rgba(255,186,73,.45); color: rgba(255,214,150,.98); }
      .h3-prompt-editor-wrap:is(.is-loading, .is-external) :is(.h3-prompt-tabs, .h3-prompt-fields, .h3-prompt-force) { pointer-events: none; opacity: .35; }
    `;
    document.head.append(style);
}

function quiet(element) {
    // The strip sits on a canvas node: a press must not start dragging it or
    // put the caret in the editor underneath.
    element.addEventListener("pointerdown", (event) => event.stopPropagation());
    element.addEventListener("mousedown", (event) => event.stopPropagation());
    element.addEventListener("dblclick", (event) => event.stopPropagation());
    return element;
}

function button(className, text, title, onClick) {
    const element = document.createElement("button");
    element.type = "button";
    element.className = className;
    element.textContent = text;
    if (title) {
        element.title = title;
        element.setAttribute("aria-label", title);
    }
    element.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        onClick(event);
    });
    return element;
}

function startRename(node, index, label) {
    const state = tabState(node);
    const input = document.createElement("input");
    input.className = "h3-prompt-tab-rename";
    input.type = "text";
    input.maxLength = 40;
    input.value = String(state.tabs[index]?.label || "");
    let done = false;
    const finish = (save) => {
        if (done) return;
        done = true;
        if (save) {
            state.tabs[index].label = input.value.trim() || defaultLabel(index);
            node.graph?.change?.();
        }
        // Out of the strip first: the redraw below is skipped while a rename
        // input is in it.
        input.remove();
        node.__h3PromptTabsSignature = "";
        syncPromptTabStrip(node);
    };
    input.addEventListener("keydown", (event) => {
        event.stopPropagation();
        if (event.key === "Enter") finish(true);
        else if (event.key === "Escape") finish(false);
    });
    input.addEventListener("blur", () => finish(true));
    for (const type of ["pointerdown", "mousedown", "click", "dblclick"]) {
        input.addEventListener(type, (event) => event.stopPropagation());
    }
    label.replaceWith(input);
    input.focus();
    input.select();
}

function buildStrip(node) {
    const strip = quiet(document.createElement("div"));
    strip.className = "h3-prompt-tabs";
    const list = document.createElement("div");
    list.className = "h3-prompt-tabs-list";
    list.setAttribute("role", "tablist");
    // Source / Optimized and force are not in the strip: beside the tabs they
    // took their room, and with many tabs the ones behind could only be reached
    // by widening the node. They sit in a footer under the editor instead.
    const bar = quiet(document.createElement("div"));
    bar.className = "h3-prompt-fields-bar";
    const fields = document.createElement("div");
    fields.className = "h3-prompt-fields";
    bar.append(fields);
    strip.append(list);
    strip.__h3List = list;
    strip.__h3Bar = bar;
    strip.__h3Fields = fields;
    return strip;
}

function renderStrip(node, strip) {
    const state = tabState(node);
    const list = strip.__h3List;
    list.replaceChildren();
    state.tabs.forEach((tab, index) => {
        const active = index === state.index;
        const item = document.createElement("div");
        item.className = `h3-prompt-tab${active ? " is-active" : ""}`;
        item.setAttribute("role", "tab");
        item.setAttribute("aria-selected", active ? "true" : "false");
        const label = document.createElement("span");
        label.className = "h3-prompt-tab-label";
        label.textContent = String(tab.label || "").trim() || defaultLabel(index);
        label.title = `${label.textContent}\n${TEXT.renameHint}`;
        item.append(label);
        item.addEventListener("click", (event) => {
            event.stopPropagation();
            if (!active) show(node, index);
        });
        label.addEventListener("dblclick", (event) => {
            event.preventDefault();
            event.stopPropagation();
            startRename(node, index, label);
        });
        if (active && state.tabs.length > 1) {
            const move = (delta) => {
                const target = index + delta;
                if (target < 0 || target >= state.tabs.length) return;
                commit(node);
                const [moved] = state.tabs.splice(index, 1);
                state.tabs.splice(target, 0, moved);
                state.index = target;
                node.graph?.change?.();
                syncPromptTabStrip(node);
            };
            if (index > 0) item.prepend(button("h3-prompt-tab-move", "◀", TEXT.moveLeft, () => move(-1)));
            if (index < state.tabs.length - 1) item.append(button("h3-prompt-tab-move", "▶", TEXT.moveRight, () => move(1)));
            item.append(button("h3-prompt-tab-close", "×", TEXT.remove, () => {
                const holdsText = docHasText(slotDoc(node, tab, FIELD_SOURCE)) || docHasText(slotDoc(node, tab, FIELD_OPTIMIZED));
                if (holdsText && !globalThis.confirm(TEXT.removeConfirm)) return;
                state.tabs.splice(index, 1);
                state.index = Math.min(index, state.tabs.length - 1);
                load(node);
            }));
        }
        list.append(item);
    });
    const add = button("h3-prompt-tab-add", "+", TEXT.add, () => {
        commit(node);
        state.tabs.push({ label: defaultLabel(state.tabs.length), field: FIELD_SOURCE, source: emptyDoc(), optimized: null });
        state.index = state.tabs.length - 1;
        load(node);
    });
    add.disabled = state.tabs.length >= MAX_TABS;
    list.append(add);

    const tab = state.tabs[state.index];
    const fields = strip.__h3Fields;
    fields.replaceChildren();
    for (const [field, text, hint] of [
        [FIELD_SOURCE, TEXT.source, TEXT.sourceHint],
        [FIELD_OPTIMIZED, TEXT.optimized, TEXT.optimizedHint],
    ]) {
        const item = button(`h3-prompt-field${tab.field === field ? " is-active" : ""}`, text, hint, () => {
            if (tab.field !== field) show(node, state.index, field);
        });
        // A dot marks the Optimized field while it holds something.
        if (field === FIELD_OPTIMIZED && docHasText(slotDoc(node, tab, FIELD_OPTIMIZED))) {
            const dot = document.createElement("span");
            dot.className = "h3-prompt-field-dot";
            item.append(dot);
        }
        fields.append(item);
    }
    strip.__h3Force?.remove();
    const force = button(`h3-prompt-force${state.force ? " is-active" : ""}`, "⟳", `${TEXT.force}\n${TEXT.forceHint}`, () => {
        state.force = !state.force;
        node.graph?.change?.();
        syncPromptTabStrip(node);
    });
    strip.__h3Force = force;
    fields.after(force);
}

/** The room the strip takes above the editor, for the editor widget's minimum height. */
export function promptTabsStripHeight(node) {
    if (!enabled(node)) return 0;
    return Math.max(STRIP_HEIGHT, Number(node.__h3PromptTabsHeight) || 0);
}

/**
 * The strip's height follows the node's width (the tabs wrap), a rename and the
 * number of tabs. The editor's top padding and the widget's minimum height are
 * kept in step with it.
 */
function applyStripHeight(node, strip) {
    const wrap = node.__h3EditorWrap;
    // Not laid out yet (a workflow that is still loading), or hidden. A strip
    // measured then has no width and puts every tab on a row of its own, and
    // LiteGraph grows the node to the minimum height that reports.
    if (!wrap || !wrap.clientWidth || !wrap.clientHeight) return;
    const height = strip.offsetHeight;
    if (!height) return;
    const previous = promptTabsStripHeight(node);
    if (height === node.__h3PromptTabsHeight) return;
    node.__h3PromptTabsHeight = height;
    wrap.style.setProperty(HEIGHT_VAR, `${height}px`);
    // A row more must not come out of an editor that is already at its
    // smallest: the node grows by what is missing. It never shrinks back on
    // its own - the height is the user's.
    const missing = Math.min(height - previous, promptTabsStripHeight(node) + 50 - wrap.clientHeight);
    // (`node.size` is a typed array in current frontends, not an Array.)
    if (missing > 0 && node.size?.length >= 2) {
        host.setNodeSizeExact(node, [node.size[0], node.size[1] + missing]);
    }
    node._widgetSlotsDirty = true;
    node.setDirtyCanvas?.(true, true);
}

function trackStripHeight(node, strip) {
    if (typeof ResizeObserver !== "function") return;
    new ResizeObserver(() => applyStripHeight(node, strip)).observe(strip);
}

/**
 * Create the strip on first call and redraw it when what it shows changed.
 * Cheap to call: upstream's render path calls it on every keystroke-driven
 * sync, so it rebuilds only when its signature differs.
 */
export function syncPromptTabStrip(node) {
    const wrap = node?.__h3EditorWrap;
    if (!enabled(node) || !wrap) return;
    ensureStyles();
    let strip = wrap.querySelector(":scope > .h3-prompt-tabs");
    if (!strip) {
        strip = buildStrip(node);
        wrap.prepend(strip);
        wrap.append(strip.__h3Bar);
        wrap.classList.add("has-prompt-tabs");
        node.__h3PromptTabsSignature = "";
        trackStripHeight(node, strip);
    }
    // Upstream's optimizer status has the same corner; it goes after the toggle.
    // (Upstream keeps the element by reference, so moving it is safe.)
    const status = wrap.querySelector(":scope > .h3-prompt-editor-status");
    if (status) strip.__h3Bar.append(status);
    const state = tabState(node);
    const tab = state.tabs[state.index];
    const signature = JSON.stringify([
        state.index, state.force, tab.field,
        docHasText(slotDoc(node, tab, FIELD_OPTIMIZED)),
        state.tabs.map((item) => item.label),
    ]);
    if (signature === node.__h3PromptTabsSignature) return;
    // A rename in progress owns the strip until it finishes.
    if (strip.querySelector(".h3-prompt-tab-rename")) return;
    node.__h3PromptTabsSignature = signature;
    renderStrip(node, strip);
    applyStripHeight(node, strip);
}

/**
 * A hidden, read-only `prompt_tab_label` widget whose value is the open tab's
 * label. Nothing here uses it: it exists so that tools which read other nodes'
 * widgets by name (ComfyUI's `%Node.widget%` text replacement, PromptPalette-F's
 * Node Value Template) can put the tab name into a filename. Frontend only,
 * never serialized, and added last so saved `widgets_values` keep their places.
 */
export function installPromptTabLabelWidget(node) {
    if (!enabled(node) || typeof node.addWidget !== "function") return;
    if (host.getWidget(node, PROMPT_TAB_LABEL_WIDGET)) return;
    const size = Array.isArray(node.size) ? [...node.size] : null;
    let widget = null;
    try {
        widget = node.addWidget("text", PROMPT_TAB_LABEL_WIDGET, "", null, { serialize: false });
    } catch { /* Without it the node works as before. */ }
    if (!widget) return;
    widget.serialize = false;
    host.setWidgetOption(widget, "serialize", false);
    try {
        Object.defineProperty(widget, "value", {
            configurable: true,
            enumerable: true,
            get: () => activePromptTabLabel(node),
            set: () => {},
        });
    } catch { /* A frontend that seals its widgets keeps the empty string. */ }
    host.hideConditionalWidget(widget);
    // addWidget grows the node for a row that is never drawn.
    if (size) host.setNodeSizeExact(node, size);
    host.refreshVueNodeWidgets(node);
    node._widgetSlotsDirty = true;
}
