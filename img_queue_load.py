import json
import os
import glob
import logging
import tempfile
import threading
import torch
from PIL import Image
from .image_transf import *

NODE_NAME = 'ImageQueueLoader'
ALLOWED_EXT = ('.jpeg', '.jpg', '.png', '.bmp', '.webp')
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, 'tool_data.json')

logger = logging.getLogger("image_queue")
STATE_LOCK = threading.Lock()


class ImageQueueLoader:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {"default": '', "multiline": False}),
                "file_type": (["images", "txt"], {"default": "images"}),
                "start": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
                "limit": ("INT", {"default": 10, "min": 1, "max": 9999, "step": 1}),
                "filename_reg": ("STRING", {"default": '*', "multiline": False}),
            },
            "optional": {
                "reset_id": ("INT", {"default": 0, "min": 0, "max": 999999,
                    "tooltip": "内部重置编号，由「从 start 重新开始」按钮控制。"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "METADATA_RAW", "STRING", "STRING", "INT", "INT", "STRING")
    RETURN_NAMES = ("image", "Metadata RAW", "filename", "text_content",
                    "current_index", "next_index", "queue_status")
    FUNCTION = "load_files"
    CATEGORY = "missed-tool"

    def _result(self, image, metadata, filename, content, current, next_index, status):
        logger.info(status)
        return {"ui": {"queue_status": [status]},
                "result": (image, metadata, filename, content, current, next_index, status)}

    def _empty(self, status):
        return self._result(torch.zeros(1, 64, 64, 3), {}, "", "", -1, -1, status)

    def load_files(self, path, file_type="images", start=0, limit=10, filename_reg='*',
                   reset_id=0, unique_id=None):
        with STATE_LOCK:
            return self._load_files(path, file_type, start, limit, filename_reg, reset_id, unique_id)

    def _load_files(self, path, file_type, start, limit, filename_reg, reset_id, unique_id):
        if os.path.isfile(path):
            path = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(path):
            return self._empty(f"路径不存在或不是目录：{path}")
        path = os.path.normcase(os.path.realpath(path))
        file_paths = sorted(
            (os.path.abspath(name) for name in glob.glob(os.path.join(glob.escape(path), filename_reg))
             if os.path.isfile(name) and
             (name.lower().endswith(ALLOWED_EXT) if file_type == "images"
              else name.lower().endswith('.txt'))),
            key=lambda name: (name.casefold(), name),
        )
        end = min(start + limit, len(file_paths))
        if not file_paths or start < 0 or start >= end:
            return self._empty(f"无可读取文件：共 {len(file_paths)} 个，start={start}，limit={limit}")
        local_data = self.get_local_data()
        queues = local_data.setdefault("image_queues", {})
        if not isinstance(queues, dict):
            raise ValueError("Invalid image_queues state")
        key = json.dumps([str(unique_id or "default"), path, file_type, filename_reg], ensure_ascii=False)
        config = {"start": start, "limit": limit, "reset_id": reset_id}
        state = queues.get(key, {})
        current = start
        if isinstance(state, dict) and state.get("config") == config:
            current = state.get("next_index", start)
        elif not state and "image_queue_version" not in local_data:
            # Migrate legacy cursor only if its source is identifiable and matches.
            old_path = local_data.get("path")
            if (isinstance(old_path, str) and os.path.normcase(os.path.realpath(old_path)) == path
                    and local_data.get("filename_reg", "*") == filename_reg
                    and local_data.get("limit", limit) == limit and reset_id == 0):
                current = local_data.get("start", start)
        if type(current) is not int or not start <= current < end:
            current = start
        file_path = file_paths[current]
        # Only advance after a successful read. Exceptions keep the cursor intact.
        if file_type == "txt":
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            image, metadata = torch.zeros(1, 64, 64, 3), {}
        else:
            with Image.open(file_path) as img:
                image, metadata = pil_to_tensor(img), self.get_metadata(img)
            content = ""
        next_index = current + 1 if current + 1 < end else start
        queues[key] = {"config": config, "next_index": next_index,
                       "last_index": current, "last_file": file_path}
        local_data["image_queue_version"] = 2
        self.set_local_data(local_data)
        status = (f"当前索引：{current}（第 {current + 1}/{len(file_paths)} 个）\n"
                  f"下次索引：{next_index} | 循环范围：{start}–{end - 1}（索引从 0 开始）\n"
                  f"文件：{os.path.basename(file_path)}")
        return self._result(image, metadata, file_path, content, current, next_index, status)

    def get_metadata(self, img):
        metadata = {}
        metadata_from_img = img.info

        for k, v in metadata_from_img.items():
            if k == "workflow":
                try:
                    metadata["workflow"] = json.loads(metadata_from_img["workflow"])
                except Exception:
                    metadata["workflow"] = None
            elif k == "prompt":
                try:
                    metadata["prompt"] = json.loads(metadata_from_img["prompt"])
                except Exception:
                    metadata["prompt"] = None
            else:
                try:
                    metadata[str(k)] = json.loads(v)
                except Exception as e:
                    logger.debug(f"Error parsing {k} as json, trying as string: {e}")
                    try:
                        metadata[str(k)] = str(v)
                    except Exception as e:
                        logger.debug(f"Error parsing {k} it will be skipped: {e}")
        return metadata

    def get_local_data(self):
        try:
            with open(DATA_PATH, "r", encoding="utf-8") as json_file:
                data = json.load(json_file)
            if not isinstance(data, dict):
                raise ValueError("Queue state must be a JSON object")
            return data
        except FileNotFoundError:
            return {}
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"无法读取队列进度文件 {DATA_PATH}：{exc}") from exc

    def set_local_data(self, data):
        fd, temp_path = tempfile.mkstemp(prefix=".image_queue_", suffix=".json",
                                         dir=os.path.dirname(DATA_PATH))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as json_file:
                json.dump(data, json_file, ensure_ascii=False, indent=2)
                json_file.flush()
                os.fsync(json_file.fileno())
            os.replace(temp_path, DATA_PATH)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")
