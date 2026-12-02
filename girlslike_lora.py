import json
import re
from pathlib import Path

import folder_paths
from comfy_api.latest import io
from nodes import LoraLoader


NAME_MAP = {
    key.lower(): value
    for key, value in json.loads(
        Path(__file__).with_name("girlslike_names.json").read_text(encoding="utf-8")
    ).items()
}
MODEL_PREFIXES = {
    "Krea2": "girlslike_krea2_",
    "ZImage-Base": "girlslike_zi_",
    "ZImage-Turbo": "girlslikezit_",
    "Qwen": "girlslikeqweni_",
    "Flux": "girlslikeflux_",
}
EMPTY_CHOICE = "未找到本地 GirlsLike LoRA"


def available_loras():
    catalog = {base: {} for base in MODEL_PREFIXES}
    for filename in sorted(folder_paths.get_filename_list("loras"), key=str.casefold):
        basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
        for base, prefix in MODEL_PREFIXES.items():
            match = re.fullmatch(re.escape(prefix) + r"([a-z]+\d*)\.safetensors", basename, re.IGNORECASE)
            if match is None:
                continue
            tag = match.group(1)
            name = NAME_MAP.get(re.sub(r"\d+$", "", tag).lower(), tag)
            label = f"{name} [{tag}] — {filename}"
            catalog[base][label] = filename
            break
    return catalog


class GirlsLikeLoraLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        catalog = available_loras()
        return io.Schema(
            node_id="GirlsLikeLoraLoader",
            display_name="GirlsLike LoRA 按人名加载",
            category="missed-tool",
            inputs=[
                io.Model.Input("model"),
                io.DynamicCombo.Input("base_model", display_name="基础模型", options=[
                    io.DynamicCombo.Option(base, [
                        io.Combo.Input("person", display_name="人物 / 版本", options=list(entries) or [EMPTY_CHOICE]),
                    ])
                    for base, entries in catalog.items()
                ]),
                io.Float.Input("strength_model", default=1.0, min=-100.0, max=100.0, step=0.01),
                io.Float.Input("strength_clip", default=1.0, min=-100.0, max=100.0, step=0.01),
                io.Clip.Input("clip", optional=True),
            ],
            outputs=[io.Model.Output("model"), io.Clip.Output("clip"), io.String.Output("lora_name")],
        )

    @classmethod
    def execute(cls, model, base_model, strength_model, strength_clip, clip=None):
        base = base_model["base_model"]
        person = base_model["person"]
        filename = available_loras().get(base, {}).get(person)
        if filename is None:
            raise ValueError(f"找不到所选 {base} LoRA，请检查 ComfyUI 的 loras 目录并刷新节点列表。")
        folder_paths.get_full_path_or_raise("loras", filename)
        model_lora, clip_lora = LoraLoader().load_lora(
            model, clip, filename, strength_model, strength_clip if clip is not None else 0.0,
        )
        return io.NodeOutput(model_lora, clip_lora, filename)
