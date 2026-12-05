// Fork-only. Which media a node really receives when it is fed through a Media
// Bridge or a Media Switch, and the Media Switch node itself.
//
// Upstream resolves `@` mentions and the optimizer's resources for virtual
// links and for a directly connected Media Loader. A node fed by a Media Bridge
// has no virtual links at all, so upstream sees no media there; and a Media
// Switch stands between the node and whatever it picked. This file answers
// "what is behind the `media` link" for both.
//
// The upstream UI script calls `configureForkMedia` once with the helpers this
// needs from it (it exports nothing), and calls back in at places marked `Fork:`.
import { app } from "../../scripts/app.js";

const ZH = String(globalThis.navigator?.language || "").toLowerCase().startsWith("zh");

export const MEDIA_SWITCH_CLASS = "MiniMaxH3EasyMediaSwitch";
const MEDIA_SWITCH_INPUT_RE = /^media_bundle_(\d+)$/;
const TEXT = {
    switchTitle: ZH ? "MiniMax H3 Easy 媒体切换" : "MiniMax H3 Easy Media Switch",
    mediaBundle: ZH ? "媒体包" : "Media bundle",
};

let host = null;

/**
 * `helpers`, all from the upstream script: `isMediaBridge`, `isMediaLoader`,
 * `getMediaBridgeLink`, `getNativeGraphLink`, `normalizeLinks`,
 * `desiredMediaBridgeInputNames`, `mediaBridgeGroupForInput`, `findInputByName`,
 * `mediaLoaderMentionOptions`, `requestMentionPreviewRefresh`,
 * `setLocalizedSlotLabel`, and for the loader's filename widgets
 * `mediaLoaderState`, `hideConditionalWidget`, `setWidgetOption`,
 * `setNodeSizeExact`, `refreshVueNodeWidgets`.
 */
export function configureForkMedia(helpers) {
    host = helpers;
}

export function isMediaSwitch(node) {
    return Boolean(node) && (
        node.comfyClass === MEDIA_SWITCH_CLASS
        || node.type === MEDIA_SWITCH_CLASS
        || node.constructor?.comfyClass === MEDIA_SWITCH_CLASS
        || node.constructor?.type === MEDIA_SWITCH_CLASS
    );
}

// 2 = muted ("never"), 4 = bypassed.
function isInactiveNode(node) {
    const mode = Number(node?.mode);
    return mode === 2 || mode === 4;
}

function linkSourceNode(graph, link) {
    const direct = link?.origin_node || link?.originNode || link?.fromNode || link?.sourceNode;
    if (direct && typeof direct === "object") return direct;
    const id = link?.origin_id ?? link?.originId ?? link?.from_id ?? link?.fromId;
    return id == null ? null : graph?.getNodeById?.(Number(id)) || null;
}

/**
 * The media wired into a Media Bridge, in the order `MiniMaxH3EasyMediaBridge.pack`
 * walks: image, then video, then audio, bounded by the count widgets and
 * skipping unconnected slots. The 1-based position in this list is the
 * `_MediaInput.input_index` a `__MINIMAX_H3_REF_n__` placeholder is matched
 * against, exactly as the virtual `media_N` order is without a bridge. Change
 * one side of that numbering and every mention in a bridged workflow silently
 * points at the wrong asset.
 */
export function mediaBridgeSourceLinks(bridgeNode) {
    if (!host?.isMediaBridge(bridgeNode)) return [];
    const graph = bridgeNode.graph || app.graph;
    const links = [];
    for (const name of host.desiredMediaBridgeInputNames(bridgeNode)) {
        const parsed = host.mediaBridgeGroupForInput(name);
        const input = host.findInputByName(bridgeNode, name);
        if (!parsed || input?.link == null) continue;
        const link = host.getNativeGraphLink(graph, input.link);
        if (!link) continue;
        const sourceNode = linkSourceNode(graph, link);
        const sourceId = link.origin_id ?? link.originId ?? link.from_id ?? link.fromId ?? sourceNode?.id;
        if (sourceId == null) continue;
        const slot = Number(link.origin_slot ?? link.originSlot ?? link.from_slot ?? link.fromSlot ?? 0);
        links.push({
            source_id: Number(sourceId),
            source_slot: Number.isFinite(slot) ? slot : 0,
            media_type: parsed.type,
        });
    }
    return links;
}

// Whether the bundle this node outputs would hold anything - what
// `MiniMaxH3EasyMediaSwitch.pick` tests with `value.items`.
function bundleHasItems(sourceNode) {
    if (host.isMediaLoader(sourceNode)) return host.mediaLoaderMentionOptions(sourceNode, sourceNode).length > 0;
    if (host.isMediaBridge(sourceNode)) {
        const graph = sourceNode.graph || app.graph;
        // A source that is muted or bypassed reaches `pack` as nothing.
        return mediaBridgeSourceLinks(sourceNode)
            .some((link) => !isInactiveNode(graph?.getNodeById?.(Number(link.source_id))));
    }
    return false;
}

/**
 * The node whose bundle arrives through `sourceNode`: `sourceNode` itself when
 * it is a Media Bridge or Media Loader, or the one a Media Switch picks. `null`
 * when nothing arrives (muted, bypassed, or every input empty).
 *
 * The switch half mirrors `MiniMaxH3EasyMediaSwitch.pick` - the first input
 * whose bundle holds anything wins - and the two must agree, or mentions point
 * into the wrong bundle.
 */
export function resolveMediaBundleSource(sourceNode, visited = new Set()) {
    if (!host || !sourceNode || visited.has(sourceNode)) return null;
    visited.add(sourceNode);
    if (!isMediaSwitch(sourceNode)) return isInactiveNode(sourceNode) ? null : sourceNode;
    const mode = Number(sourceNode.mode);
    if (mode === 2) return null;
    const graph = sourceNode.graph || app.graph;
    const inputs = (sourceNode.inputs || []).filter((input) => MEDIA_SWITCH_INPUT_RE.test(String(input?.name || "")));
    // A bypassed switch is resolved by the frontend to its first input.
    for (const input of mode === 4 ? inputs.slice(0, 1) : inputs) {
        if (input?.link == null) continue;
        const link = host.getNativeGraphLink(graph, input.link);
        if (!link) continue;
        const upstream = resolveMediaBundleSource(linkSourceNode(graph, link), visited);
        if (upstream && bundleHasItems(upstream)) return upstream;
    }
    return null;
}

/** The Bridge or Loader behind a target node's `media` link, through any switch. */
export function mediaBundleSourceOf(targetNode) {
    const bridge = host?.getMediaBridgeLink(targetNode);
    if (!bridge) return null;
    const graph = targetNode.graph || app.graph;
    return resolveMediaBundleSource(graph?.getNodeById?.(Number(bridge.source_id)));
}

/**
 * The media a node will actually receive, as link-like entries
 * (`source_id`, `source_slot`, `media_type`), whichever transport carries it:
 * its virtual links, or what a Media Bridge packs. A Media Loader is not
 * expressed as links - upstream has its own path for it - and gives [].
 */
export function effectiveMediaLinks(targetNode) {
    if (!host?.getMediaBridgeLink(targetNode)) return host ? host.normalizeLinks(targetNode) : [];
    const source = mediaBundleSourceOf(targetNode);
    return source && host.isMediaBridge(source) ? mediaBridgeSourceLinks(source) : [];
}

/**
 * Bypassing a group only sets `node.mode` on its members and fires no event,
 * yet it changes which bundle a Media Switch passes on. Polled from the draw
 * pass, which a mode change always triggers.
 */
export function watchMediaBundle(targetNode) {
    if (!host?.getMediaBridgeLink(targetNode)) {
        targetNode.__h3BundleSignature = undefined;
        return;
    }
    const source = mediaBundleSourceOf(targetNode);
    const signature = `${source?.id ?? ""}#` + (source && host.isMediaBridge(source)
        ? mediaBridgeSourceLinks(source).map((link) => `${link.source_id}:${link.source_slot}:${link.media_type}`).join("|")
        : "");
    const previous = targetNode.__h3BundleSignature;
    targetNode.__h3BundleSignature = signature;
    if (previous !== undefined && previous !== signature) host.requestMentionPreviewRefresh();
}

// The Media Loader's own group order (`MEDIA_LOADER_GROUPS`): widget prefix, state key.
const LOADER_FILENAME_GROUPS = [["image", "images"], ["audio", "audios"], ["video", "videos"]];
const LOADER_FILENAME_WIDGET_RE = /^(image|audio|video)_(\d+)$/;

// The enabled files per kind, in displayed order - what `MiniMaxH3EasyMediaLoader.load`
// loads, and the numbers the cards show. Cached on the raw state string because
// a widget value can be read on every frame.
function mediaLoaderLoadedFiles(node) {
    const raw = String(node?.widgets?.find((widget) => widget?.name === "media_state")?.value ?? "");
    const cached = node.__h3LoaderFilenames;
    if (cached?.raw === raw) return cached.files;
    const state = host.mediaLoaderState(node);
    const files = {};
    for (const [type, key] of LOADER_FILENAME_GROUPS) {
        const disabled = state.disabled?.[key] || [];
        files[type] = (state[key] || []).filter((filename) => !disabled.includes(filename));
    }
    node.__h3LoaderFilenames = { raw, files };
    return files;
}

/**
 * Hidden, read-only `image_N` / `audio_N` / `video_N` widgets on a Media Loader,
 * one per enabled file, whose value is that file's name. Nothing here uses
 * them: the loader keeps its whole library in one JSON widget (`media_state`),
 * which tools that read other nodes' widgets by name (ComfyUI's `%Node.widget%`
 * text replacement, PromptPalette-F's Node Value Template) cannot pick a
 * filename out of. Frontend only, never serialized, never sent to the server,
 * and after `media_state` so its saved value keeps its place.
 *
 * The values are getters over the live state, so only the *set* of widgets
 * needs keeping in step - called wherever the state is written or rendered.
 */
export function syncMediaLoaderFilenameWidgets(node) {
    if (!host?.isMediaLoader(node) || typeof node.addWidget !== "function" || !Array.isArray(node.widgets)) return;
    const files = mediaLoaderLoadedFiles(node);
    const wanted = LOADER_FILENAME_GROUPS.flatMap(([type]) => files[type].map((_, index) => `${type}_${index + 1}`));
    const existing = node.widgets.filter((widget) => widget?.__h3LoaderFilenameWidget);
    if (existing.length === wanted.length && existing.every((widget, index) => widget.name === wanted[index])) return;

    const size = Array.isArray(node.size) ? [...node.size] : null;
    for (const widget of existing) {
        const index = node.widgets.indexOf(widget);
        if (index >= 0) node.widgets.splice(index, 1);
    }
    for (const name of wanted) {
        const [, type, number] = LOADER_FILENAME_WIDGET_RE.exec(name);
        let widget = null;
        try {
            widget = node.addWidget("text", name, "", null, { serialize: false });
        } catch { /* Without it the loader works as before. */ }
        if (!widget) break;
        widget.__h3LoaderFilenameWidget = true;
        widget.serialize = false;
        host.setWidgetOption(widget, "serialize", false);
        try {
            Object.defineProperty(widget, "value", {
                configurable: true,
                enumerable: true,
                get: () => mediaLoaderLoadedFiles(node)[type][Number(number) - 1] ?? "",
                set: () => {},
            });
        } catch { /* A frontend that seals its widgets keeps the empty string. */ }
        host.hideConditionalWidget(widget);
    }
    // addWidget grows the node for rows that are never drawn.
    if (size) host.setNodeSizeExact(node, size);
    host.refreshVueNodeWidgets(node);
    node._widgetSlotsDirty = true;
}

function localizeMediaSwitch(node) {
    node.title = TEXT.switchTitle;
    for (const input of node.inputs || []) {
        const match = MEDIA_SWITCH_INPUT_RE.exec(String(input.name || ""));
        if (match) host?.setLocalizedSlotLabel(input, `${TEXT.mediaBundle} ${match[1]}`);
    }
    for (const output of node.outputs || []) {
        if (String(output.name || "").toLowerCase() === "media_bundle") host?.setLocalizedSlotLabel(output, TEXT.mediaBundle);
    }
}

app.registerExtension({
    name: "MiniMaxH3EasyF.MediaSwitch",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== MEDIA_SWITCH_CLASS || nodeType.prototype.__h3EasyMediaSwitchInstalled) return;
        nodeType.prototype.__h3EasyMediaSwitchInstalled = true;
        for (const hook of ["onNodeCreated", "onConfigure", "onConnectionsChange"]) {
            const original = nodeType.prototype[hook];
            nodeType.prototype[hook] = function h3EasyMediaSwitchHook() {
                const result = original?.apply(this, arguments);
                if (hook !== "onConnectionsChange") localizeMediaSwitch(this);
                // Rewiring the switch changes the bundle the H3 node's mentions
                // resolve against, without touching the H3 node's own links.
                if (hook !== "onNodeCreated") host?.requestMentionPreviewRefresh();
                return result;
            };
        }
    },
});
