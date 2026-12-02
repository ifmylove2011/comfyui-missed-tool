# comfyui-missed-tool

A few tools for [ComfyUI](https://github.com/comfyanonymous/ComfyUI), perhaps one of them is exactly what you need.

## Installation

Clone the repository into `ComfyUI/custom_nodes` and install its dependencies:

```bash
git clone https://github.com/ifmylove2011/comfyui-missed-tool.git
cd comfyui-missed-tool
pip install -r requirements.txt
```

Restart ComfyUI and refresh the browser after installation or an update.

The plugin also imports MediaPipe at startup. Its face geometry nodes require a MediaPipe build that provides the Python `mediapipe.solutions` API.

## Table of contents

- [GirlsLike LoRA 按人名加载](#girlslike-lora-按人名加载)
- [XY Plot for Z-Image / Krea 2](#xy-plot-for-z-image--krea-2)
- [Image Queue Loader](#imagequeueloader)
- [Text Regex Selector](#text-regex-selector)
- [Image Sharpness Check](#image-sharpness-check)
- [Face Tilt Check and Face Paste Position](#face-tilt-check-and-face-paste-position)
- [Load Image Alpha](#loadimagealpha)
- [TrimBG](#trimbg)
- [TxtSave](#txtsave)
- [TextSplit](#textsplittolist)
- [ScaleMultiPixels](#scalemultipixels)
- [LoRA Merge](#loramerge)
- [Color Image Fill/Remove](#colorimagefillrm)
- [Face Similarity Check](#facesimilaritycheck)

## GirlsLike LoRA 按人名加载

在 `missed-tool` 分类添加 **GirlsLike LoRA 按人名加载**。连接 `MODEL`，选择基础模型和人物，调整 `strength_model`，将输出的 `MODEL` 接到采样器。需要加载文本编码器权重时连接可选的 `CLIP`，并使用输出的 `CLIP` 编码提示词；未连接时 `strength_clip` 不生效。

节点扫描 ComfyUI 的 `loras` 路径（含子目录和额外配置的路径），仅列出本地文件。支持 `girlslike_krea2_ch.safetensors`、`girlslike_zi_ch.safetensors`，以及图库中的 `girlslikezit_`、`girlslikeqweni_`、`girlslikeflux_` 前缀。先选择基础模型，再选择人物；基础模型选项用于筛选文件，输入的 MODEL 必须由工作流提供对应模型。

人物显示为 `ChenHong | 陈红 [ch] — 文件路径`。`ch1` 等数字版本和不同子目录中的文件分别列出；未登记的缩写直接显示缩写。`lora_name` 输出实际选中的相对文件路径。没有匹配文件时会显示提示，执行时给出错误。

`girlslike_names.json` 保存从图库 `GLOBAL_NAME_MAP` 提取的 173 条映射，可直接编辑以添加人物，不需要运行图库程序。添加 LoRA 后刷新节点定义（或重启 ComfyUI 并刷新页面）；修改人名映射后重启 ComfyUI。

## XY Plot for Z-Image / Krea 2

The independent XY Plot nodes are available under `missed tool/XY Plot`. They are designed around the standard KSampler workflow used by Z-Image and Krea 2, with optional support for custom `SAMPLER` and `SIGMAS` inputs.

![XY Plot KSampler example](./assets/xy_plot_grid.png)

### XY Plot KSampler - Z-Image / Krea 2

The main node samples every X/Y combination, decodes the results, and returns:

- `grid`: the completed labeled grid.
- `individual_images`: decoded images in row-major order for scoring or other per-image processing.
- `samples`: the generated latent batch.
- `plot_info`: fixed sampling and display information that can be passed to the footer composer.

Connect `MODEL`, positive/negative conditioning, a latent, and a VAE as with a normal KSampler. `clip (optional)` is required only when an `XY Prompt Axis` is used. The `x_axis`, `y_axis`, `custom_sampler`, and `custom_sigmas` sockets are also optional. If neither axis is connected, the node produces one base image.

Z-Image and Krea 2 can both use the normal KSampler controls on the node. For a SamplerCustom-style workflow, connect both `custom_sampler` and `custom_sigmas`; sampler and scheduler axes are available only in standard KSampler mode.

Axis labels appear above and to the left of the grid. `show_axis_labels` hides or shows them, while `top_label_height`, `left_label_width`, and `label_font_size` control their layout. Long labels wrap and shrink only when they still cannot fit. `extra_info` is display-only text for information such as model and VAE names; separate entries with semicolons:

```text
Model: z_image_turbo_bf16; VAE: flux-ae.safetensors; Note: comparison test
```

The information band also reports the decoded resolution and sampling parameters that are not controlled by an axis. Layout-only changes reuse cached samples, and changing the VAE re-decodes cached latents without sampling again.

### XY Axis

`XY Axis (Missed Tool)` supports these parameters:

- `seed`
- `steps`
- `cfg`
- `denoise`
- `sampler`
- `scheduler`

Enter multiple values on separate lines or separate them with commas or semicolons. The optional `values_list` socket accepts primitive values, tensors/arrays, and ComfyUI list outputs; a connected list overrides the text field.

`XY Sampler Axis` and `XY Scheduler Axis` provide dropdowns for valid ComfyUI choices plus an additional text list for exact names.

### XY LoRA Axis

`XY LoRA Axis` compares different LoRAs. Set `lora_count` from 1 to 100 and click `Update LoRA slots` to change the number of dropdowns. Reducing the count hides surplus selectors without discarding their values. Existing workflows made with the former eight fixed selectors are migrated automatically.

- `strength_model` is the default strength for dropdown selections.
- `compare_with_no_lora` adds a `No LoRA` coordinate. It does not remove LoRAs already applied upstream.
- `additional_loras` accepts an unlimited line-based list. Append `|weight` to override the default strength for that entry, for example `folder\\name.safetensors|0.8`.

Axis LoRAs are applied to `MODEL` only. `XY LoRA Weight Axis` instead selects one LoRA and varies its model strength; a strength of `0` represents no LoRA from that axis.

### XY Prompt Axis

`XY Prompt Axis` compares positive or negative prompts. Enter one prompt per line or connect a `STRING` list. Commas and semicolons remain part of the prompt. Connect `CLIP` to the main XY Plot node so each cell can be encoded independently.

### XY Cell Footer Composer

This node appends an additional image below every individual XY cell and then rebuilds the labeled grid. It is useful for similarity scores, quality metrics, captions, or other rendered metadata.

![XY Cell Footer Composer example](./assets/cell_footer_grid.png)

Connect the main node's `individual_images` to `images`, the rendered score/caption batch to `footer_images`, and the same X/Y axes to the composer. Connect `plot_info` to `common_info` if the final grid should retain the fixed-parameter band. One footer image is repeated for every cell; a footer batch is matched to cells in row-major order.

### Example workflow

- [Z-Image XY Plot with per-cell footers](./workflows/zimage_xyplot_with_footer.json) compares LoRAs and seeds in a labeled grid.
- [LoRA plot with AdaFace similarity](./workflows/loras_plot_face_similarity_check_adaface.json) compares LoRA outputs against reference faces. Set the reference directory to your own image collection before running.

The example compares LoRAs and seeds, evaluates each generated image, renders the report as an image, and attaches it below the corresponding cell. Replace its local model, LoRA, font, and reference-directory values with paths available in your installation. The scoring/text-rendering portion also uses nodes outside this plugin, so ComfyUI may prompt you to install those dependencies.

## Other nodes

### ImageQueueLoader

Choose `images` to load images and their generation metadata, or `txt` to read text files through the `text_content` output. The loader saves its position between runs. Change `reset_id` to restart the queue at the configured start index.

![Image Queue Loader](./assets/loadqueue.png)

### Text Regex Selector

Use `capture_regex` to extract text and `split_regex` to divide it into items. Choose sequential, random, indexed, or weighted selection and set `keep_count`. Connect `result` for the combined text or `selected_items` for the individual selections.

### Image Sharpness Check

Measure image sharpness with Laplacian variance, Tenengrad, or both. Adjust the thresholds using representative images and use `is_blurry` to filter results. The node also outputs the two numeric scores.

### Face Tilt Check and Face Paste Position

**Face Tilt Check** measures roll angle, face area in pixels, area ratio, and face center for each image in a batch. **Face Paste Position** uses source and target face geometry to calculate horizontal and vertical paste coordinates as percentages.

### LoadImagealpha

Load images with an alpha channel. ComfyUI's built-in Load Image node outputs RGB by default; it can also be used together with its mask output.

![Load alpha](./assets/loadtrim.png)

![Load alpha with mask](./assets/loadtrim1.png)

### TrimBG

Batch-read and process images. It works well with [Load Image List From Dir](https://github.com/ltdrdata/ComfyUI-Inspire-Pack?tab=readme-ov-file#image-util), using a list rather than a batch.

![TrimBG](./assets/trimbg1.png)

It can also be used with [ComfyUI_BiRefNet_ll](https://github.com/lldacing/ComfyUI_BiRefNet_ll).

![TrimBG with BiRefNet](./assets/load_biref_trim.png)

### TxtSave

Save text using an input file path and name when `src_mode` is enabled.

![TxtSave](./assets/txt_save.png)

### TextSplitToList

Split text into a list with a plain delimiter or regular expression, and return both the list and the text with delimiters removed.

![Text Split](./assets/text_split_to_list.png)

### ScaleMultiPixels

Scale an image to a multiple of the selected pixel value. For example, with a 533 × 433 input and `base_pixel` set to 100, the output is 500 × 400.

![Scale to multiple pixels](./assets/scale_multi_pixels.png)

### LoraMerge

Load, merge, and save LoRAs through three flexible nodes.

![LoRA Merge](./assets/lora_merge.png)

### ColorImageFillRm

Replace or remove pixels of a selected color, useful when mask images are overlaid with other layers.

![Color Image Fill/Remove](./assets/color_image_fill_rm.png)

### FaceSimilarityCheck

Compare an input face against images in a reference directory. The nodes return similarity scores, the best-matching filename, a readable Top-K report, and JSON results for downstream workflows. Reference embeddings are cached in `cache_dir` to speed up later runs.

- **Face Similarity TopK (dlib)** uses `face_recognition` embeddings and cosine similarity.
- **Face Similarity TopK (ArcFace)** uses the InsightFace `buffalo_l` model.
- **Face Similarity TopK (dlib + ArcFace)** ranks with `face_recognition` similarity and applies an ArcFace penalty to obvious mismatches. Configure `arcface_penalty_threshold` and `penalty_factor` for stricter rejection.
- **Face Similarity TopK (AdaFace)** ranks individual references using IR-101 WebFace12M (default) or IR-50 WebFace4M.
- **Face Identity Centroid (AdaFace)** compares each image to the normalized mean of the retained reference embeddings using the selected AdaFace model.
- **Face Identity Centroid (ArcFace)** builds a 512-dimensional identity centroid from `reference_dir`, can remove reference outliers, and returns `similarity`, `passed`, `best_match`, an aligned face crop, and a detailed report. This node requires the CUDA-enabled ONNX Runtime provider.

Set `source_dir` or `reference_dir` to a directory containing reference images. PNG, JPG, JPEG, WebP, and, where supported, BMP files are accepted. A clear, front-facing reference set generally produces the most stable results.

![Face Similarity Check](./assets/face_similarity_check.png)

## Contributing

Please fork the repository and create a pull request.

## License

comfyui-missed-tool is licensed under the MIT License. See [LICENSE](./LICENSE) for details.

## Contact

For questions or feedback, please open an issue on GitHub or contact the repository owner.
