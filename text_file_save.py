import logging
import os
import re
import random

logger = logging.getLogger("image_queue")


class TxtSave:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "filename": ("STRING", {"default": '001.txt', "multiline": False}),
                "src_mode": ("BOOLEAN", {"default": True}),
            }
        }

    OUTPUT_NODE = True
    RETURN_TYPES = ()
    FUNCTION = "save_txt_file"
    CATEGORY = "missed-tool"

    def save_txt_file(self, text, filename, encoding='utf-8', src_mode=True):

        fname, fext = os.path.splitext(filename)
        if not src_mode:
            fname = filename
        dirname = os.path.dirname(filename)

        if not os.path.exists(dirname):
            logger.error(f"The path `{dirname}` doesn't exist! Creating it...")
            try:
                os.makedirs(dirname, exist_ok=True)
            except OSError as e:
                logger.error(f"The path `{dirname}` could not be created! Is there write access?\n{e}")

        if text.strip() == '':
            logger.error(f"There is no text specified to save! Text is empty.")

        self.write_text_file(f'{fname}.txt', text, encoding)
        return (text, {"ui": {"string": text}})

    def write_text_file(self, file, content, encoding):
        try:
            with open(file, 'w', encoding=encoding, newline='\n') as f:
                f.write(content)
        except OSError:
            logger.error(f"Unable to save file `{file}`")


class TextSplitToList:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_text": ("STRING", {
                    "multiline": True,
                    "default": "",
                }),
                "delimiter": ("STRING", {
                    "multiline": False,
                    "default": ",",
                }),
                "use_regex": (["disable", "enable"], {
                    "default": "disable",
                }),
                "strip_whitespace": (["disable", "enable"], {
                    "default": "enable",
                }),
                "skip_empty": (["disable", "enable"], {
                    "default": "enable",
                }),
                "replace_delimiter_with": ("STRING", {
                    "multiline": False,
                    "default": " ",  # 可以换成 "" 或 " "
                    "tooltip": "What to replace the delimiter with in the cleaned text (e.g., space, comma, nothing)."
                }),
                "start_index": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 9999,
                }),
                "end_index": ("INT", {
                    "default": 1000,
                    "min": 1,
                    "max": 9999,
                }),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("string_list", "body_text", "item_count")
    OUTPUT_IS_LIST = (True, False, False)  # 只有第一个是列表
    FUNCTION = "split_and_clean"
    CATEGORY = "missed-tool"

    def split_and_clean(self, input_text, delimiter, use_regex, strip_whitespace, skip_empty,
                       replace_delimiter_with, start_index, end_index):
        # Step 1: Split the text
        if use_regex == "enable":
            try:
                items = re.split(delimiter, input_text)
            except re.error as e:
                raise ValueError(f"Invalid regular expression: {e}")
        else:
            items = input_text.split(delimiter)

        # Step 2: Process items for list output
        processed_items = []
        for item in items:
            if strip_whitespace == "enable":
                item = item.strip()
            if skip_empty == "enable" and not item:
                continue
            processed_items.append(item)

        # Step 3: Slice the list based on start/end index
        total_items = len(processed_items)
        start_idx = max(0, min(start_index, total_items - 1)) if total_items > 0 else 0
        end_idx = max(start_idx, min(end_index, total_items))
        selected_items = processed_items[start_idx:end_idx]
        item_count = len(selected_items)

        # Step 4: Generate clean body_text (single string, no delimiters)
        # Option 1: Replace delimiter in original text
        if use_regex == "enable":
            # For regex, we use re.sub to remove/replace all matches
            try:
                cleaned_text = re.sub(delimiter, replace_delimiter_with, input_text)
            except re.error as e:
                cleaned_text = input_text  # fallback
        else:
            cleaned_text = input_text.replace(delimiter, replace_delimiter_with)

        # Optional: Normalize whitespace (e.g., "  " → " ")
        import re as regex
        cleaned_text = regex.sub(r'\s+', ' ', cleaned_text).strip()

        return (selected_items, cleaned_text, item_count)


class TextRegexSelector:
    """
    高级正则捕获与选择节点
    - 自动提取标题（捕获块前内容）
    - 保留子项原始格式（不强制加 -）
    - 单项直接输出，多项智能拼接
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "输入文本，支持多行列表或纯文本"
                }),
                "capture_regex": ("STRING", {
                    "default": r"([\s\S]+)",
                    "multiline": False,
                    "tooltip": "正则表达式，必须包含一个捕获组 ()，用于提取要处理的文本块"
                }),
                "split_regex": ("STRING", {
                    "default": "\n",
                    "multiline": False,
                    "tooltip": "用于拆分捕获块的正则，如 \\n、[、，] 等"
                }),
                "mode": (["random", "sequential", "index", "semi_weighted_index"], {
                    "default": "random",
                    "tooltip": "选择模式"
                }),
                "keep_count": ("INT", {
                    "default": 1, "min": 1, "max": 50,
                    "tooltip": "保留的子项数量"
                }),
                "index_list": ("STRING", {
                    "default": "0",
                    "multiline": False,
                    "tooltip": "索引列表，如 0,2,-1"
                }),
                "boost_factor": ("FLOAT", {
                    "default": 3.0, "min": 1.0, "max": 10.0,
                    "tooltip": "加权模式下的增强因子"
                })
            },
            "optional": {
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 0xffffffffffffffff
                })
            },
            "output": {
                "text": ("STRING", {"multiline": True}),
                "selected": ("STRING", {"multiline": False}),
                "total_count": ("INT", {})
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "INT")
    RETURN_NAMES = ("result", "selected_items", "item_count")
    FUNCTION = "execute"
    CATEGORY = "missed-tool"

    def execute(self, text, capture_regex, split_regex, mode, keep_count, index_list, boost_factor, seed=0):
        if seed != 0:
            random.seed(seed)

        # 编译 capture_regex
        try:
            pattern = re.compile(capture_regex, re.DOTALL | re.MULTILINE | re.UNICODE)
        except re.error as e:
            print(f"[RegexCaptureAndSelectPro] 无效的 capture_regex: {e}")
            return (text, "", 0)

        match = pattern.search(text)
        if not match:
            print(f"[RegexCaptureAndSelectPro] 未匹配到内容: {capture_regex}")
            return (text, "", 0)

        try:
            captured_block = match.group(1)  # 保留原始格式
        except IndexError:
            print(f"[RegexCaptureAndSelectPro] 正则缺少捕获组，请使用 (...)")
            return (text, "", 0)

        if not captured_block.strip():
            return (text, "", 0)

        # --- 辅助函数：从 split_regex 提取实际分隔符 ---
        def extract_join_separator(pattern):
            escapes = {
                '\\n': '\n', '\\r': '\r', '\\t': '\t', '\\|': '|',
                '\\*': '*', '\\+': '+', '\\?': '?', '\\.': '.',
                '\\^': '^', '\\$': '$', '\\[': '[', '\\]': ']',
                '\\(': '(', '\\)': ')', '\\{': '{', '\\}': '}',
            }
            if pattern in escapes:
                return escapes[pattern]

            if len(pattern) >= 3 and pattern.startswith('[') and pattern.endswith(']'):
                inner = pattern[1:-1]
                if inner.startswith('^'):
                    inner = inner[1:]
                if inner and inner[0] not in escapes:
                    return inner[0]
                return '、'

            if pattern in ['\\,', r'\,']: return ','
            if pattern in ['\\;', r'\;']: return ';'
            if pattern in ['\\:', r'\:']: return ':'

            if re.fullmatch(r'[^\\\[\]\(\)\{\}\*\+\?\|\^\$\.]+', pattern):
                return pattern

            return '、'  # 默认

        # --- 拆分子项 ---
        try:
            # 尝试作为正则拆分
            raw_items = re.split(split_regex, captured_block)
            subitems = [item for item in raw_items if item.strip() != ""]
        except re.error:
            # 如果正则失败，当作纯字符串拆分
            raw_items = captured_block.split(split_regex)
            subitems = [item for item in raw_items if item.strip() != ""]

        if not subitems:
            return (text, "", 0)

        total_count = len(subitems)
        actual_keep = min(keep_count, total_count)

        # --- 解析索引 ---
        try:
            indices = []
            for part in index_list.strip().split(','):
                part = part.strip()
                if not part: continue
                idx = int(part)
                if idx < 0: idx = total_count + idx
                if 0 <= idx < total_count and idx not in indices:
                    indices.append(idx)
        except Exception as e:
            print(f"[RegexCaptureAndSelectPro] 索引解析失败: {e}")
            indices = [0]

        selected_items = []

        if mode == "random":
            selected_items = random.sample(subitems, k=actual_keep)
        elif mode == "sequential":
            start_idx = indices[0] if indices else 0
            for i in range(actual_keep):
                selected_items.append(subitems[(start_idx + i) % total_count])
        elif mode == "index":
            for i in range(actual_keep):
                if i >= len(indices): break
                selected_items.append(subitems[indices[i]])
        elif mode == "semi_weighted_index":
            all_indices = list(range(total_count))
            weights = [boost_factor if i in indices else 1.0 for i in all_indices]
            selected_indices = []
            available = all_indices[:]
            w = weights[:]
            for _ in range(actual_keep):
                if not available: break
                chosen = random.choices(available, weights=[w[i] for i in available])[0]
                selected_indices.append(chosen)
                idx = available.index(chosen)
                available.pop(idx)
                w.pop(idx)
            for i in selected_indices:
                selected_items.append(subitems[i])

        # --- 拼接选中项 ---
        start_pos = match.start(1)
        prefix = text[:start_pos]

        if len(selected_items) == 1:
            new_block = selected_items[0]  # 直接使用，不拼接
        else:
            # 使用 extract_join_separator 获取实际分隔符
            join_sep = extract_join_separator(split_regex)
            # 如果原始内容是多行，优先用换行
            if '\n' in captured_block or '\r' in captured_block:
                join_sep = '\n'
            new_block = join_sep.join(selected_items)

        # --- 重建结果 ---
        result = prefix + new_block
        selected_str = "; ".join([item.strip() for item in selected_items])

        return (result, selected_str, total_count)