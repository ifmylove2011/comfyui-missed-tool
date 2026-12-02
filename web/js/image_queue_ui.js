import { app } from "../../../scripts/app.js";
import { ComfyWidgets } from "../../../scripts/widgets.js";

app.registerExtension({
    name: "missed-tool.ImageQueueStatus",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "ImageQueueLoader") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            // Keep the existing input and its serialized value for old workflows
            // and API prompts; the button is the user-facing reset control.
            const resetWidget = this.widgets?.find((item) => item.name === "reset_id");
            if (resetWidget) {
                resetWidget.type = "queue-hidden";
                resetWidget.computeSize = () => [0, -4];
                resetWidget.draw = () => {};
                resetWidget.serialize = true;
            }
            const widget = ComfyWidgets.STRING(this, "queue_progress",
                ["STRING", { multiline: true }], app).widget;
            widget.inputEl.readOnly = true;
            widget.options.serialize = false;
            widget.serialize = false;
            widget.value = "尚未执行；执行后显示当前索引和下次索引（从 0 开始）。";
            this.queueProgressWidget = widget;
            const resetButton = this.addWidget("button", "从 start 重新开始", null, () => {
                if (!resetWidget) return;
                const previous = Number(resetWidget.value) || 0;
                resetWidget.value = previous >= 999999 ? 0 : previous + 1;
                const start = this.widgets?.find((item) => item.name === "start")?.value ?? 0;
                widget.value = `已安排重置：下次提交运行时从索引 ${start} 开始。\n已提交的任务不受影响。`;
                this.graph?.change();
                this.setDirtyCanvas(true, true);
            }, { serialize: false });
            resetButton.serialize = false;
            this.setSize(this.computeSize());
            return result;
        };
        const executed = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = executed?.apply(this, arguments);
            if (this.queueProgressWidget && message?.queue_status) {
                this.queueProgressWidget.value = message.queue_status.join("\n");
                this.setDirtyCanvas(true, true);
            }
            return result;
        };
    },
});
