// Fork: labels of the widgets the fork adds to upstream's nodes, and of the
// fork's own small nodes. Upstream's localizeNodeInstance has a label table per
// node type and knows none of these. Titles are never set: they are the user's.
import { app } from "../../scripts/app.js";

const ZH = String(globalThis.navigator?.language || "").toLowerCase().startsWith("zh");

const WIDGET_LABELS = {
    // text_encoder_device.py; on the H3 Loader and the H3 Image Loader.
    text_encoder_device: ZH ? "文本编码器设备" : "Text encoder device",
};

export function localizeForkWidgets(node) {
    for (const widget of node?.widgets || []) {
        const label = WIDGET_LABELS[widget.name];
        if (label) widget.label = label;
    }
}

// MiniMaxH3EasyBundleLora (nodes_fork.py).
const BUNDLE_LORA_CLASS = "MiniMaxH3EasyBundleLora";
const BUNDLE_LORA_LABELS = {
    h3_bundle: ZH ? "H3 模型组合" : "H3 model bundle",
    lora_name: "LoRA",
    strength: ZH ? "强度" : "Strength",
};

function localizeBundleLora(node) {
    for (const widget of node.widgets || []) {
        if (BUNDLE_LORA_LABELS[widget.name]) widget.label = BUNDLE_LORA_LABELS[widget.name];
    }
    for (const slot of [...(node.inputs || []), ...(node.outputs || [])]) {
        const label = BUNDLE_LORA_LABELS[String(slot.name || "").toLowerCase()];
        if (!label) continue;
        slot.label = label;
        slot.localized_name = label;
    }
}

app.registerExtension({
    name: "MiniMaxH3EasyF.BundleLora",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== BUNDLE_LORA_CLASS || nodeType.prototype.__h3EasyBundleLoraInstalled) return;
        nodeType.prototype.__h3EasyBundleLoraInstalled = true;
        for (const hook of ["onNodeCreated", "onConfigure"]) {
            const original = nodeType.prototype[hook];
            nodeType.prototype[hook] = function h3EasyBundleLoraHook() {
                const result = original?.apply(this, arguments);
                localizeBundleLora(this);
                return result;
            };
        }
    },
});
