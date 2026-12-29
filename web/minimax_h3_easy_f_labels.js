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

// The fork's own nodes (nodes_fork.py): widget and slot labels by node class.
const NODE_LABELS = {
    MiniMaxH3EasyBundleLora: {
        h3_bundle: ZH ? "H3 模型组合" : "H3 model bundle",
        lora_name: "LoRA",
        strength: ZH ? "强度" : "Strength",
    },
    MiniMaxH3EasyVoiceClean: {
        audio: ZH ? "音频" : "Audio",
        separation_model: ZH ? "人声分离模型" : "Separation model",
        dereverb_model: ZH ? "去混响模型" : "Dereverb model",
        denoise_model: ZH ? "降噪模型" : "Denoise model",
        overlap: ZH ? "重叠" : "Overlap",
        removed: ZH ? "被移除的声音" : "Removed",
    },
};

function localizeForkNode(node, labels) {
    for (const widget of node.widgets || []) {
        if (labels[widget.name]) widget.label = labels[widget.name];
    }
    for (const slot of [...(node.inputs || []), ...(node.outputs || [])]) {
        const label = labels[String(slot.name || "").toLowerCase()];
        if (!label) continue;
        slot.label = label;
        slot.localized_name = label;
    }
}

app.registerExtension({
    name: "MiniMaxH3EasyF.ForkNodeLabels",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const labels = NODE_LABELS[nodeData?.name];
        if (!labels || nodeType.prototype.__h3EasyForkLabelsInstalled) return;
        nodeType.prototype.__h3EasyForkLabelsInstalled = true;
        for (const hook of ["onNodeCreated", "onConfigure"]) {
            const original = nodeType.prototype[hook];
            nodeType.prototype[hook] = function h3EasyForkLabelsHook() {
                const result = original?.apply(this, arguments);
                localizeForkNode(this, labels);
                return result;
            };
        }
    },
});
