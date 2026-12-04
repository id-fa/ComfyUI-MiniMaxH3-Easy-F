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
 * `setLocalizedSlotLabel`.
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
