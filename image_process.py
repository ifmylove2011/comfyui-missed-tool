import math
import cv2
import numpy as np


def tensor_to_gray(img_tensor):
    """Convert ComfyUI tensor (B,H,W,C) float32 0~1 to gray uint8"""
    if img_tensor.dim() == 4:
        img_tensor = img_tensor[0]
    img_np = (img_tensor.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    return gray


# -----------------------
# Laplacian 计算
# -----------------------
def laplacian_sharpness(gray):
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


# -----------------------
# Tenengrad 计算
# -----------------------
def tenengrad_sharpness(gray):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    fm = gx ** 2 + gy ** 2
    return float(fm.mean())


# -----------------------
# 节点主函数
# -----------------------
def image_sharpness_check(img_tensor, lap_threshold=100.0, ten_threshold=50.0, mode="both"):
    """
    Parameters:
        img_tensor: IMAGE tensor (B,H,W,C or CHW)
        lap_threshold: Laplacian 阈值
        ten_threshold: Tenengrad 阈值
        mode: 'laplacian', 'tenengrad', 'both'
    Returns:
        is_blurry: bool
        lap_score: float
        ten_score: float
    """
    gray = tensor_to_gray(img_tensor)
    lap_score = laplacian_sharpness(gray)
    ten_score = tenengrad_sharpness(gray)

    # 根据 mode 选择判定逻辑
    if mode == "laplacian":
        is_blurry = lap_score < lap_threshold
    elif mode == "tenengrad":
        is_blurry = ten_score < ten_threshold
    elif mode == "both":
        # 原来默认 OR 逻辑：只要任意一个大于阈值就算清晰
        is_blurry = not (lap_score >= lap_threshold or ten_score >= ten_threshold)
    else:
        # fallback: 默认 both
        is_blurry = not (lap_score >= lap_threshold or ten_score >= ten_threshold)

    return bool(is_blurry), float(lap_score), float(ten_score)


# -----------------------
# ComfyUI Node 定义
# -----------------------
class ImageSharpnessCheck:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "lap_threshold": (
                    "FLOAT",
                    {"default": 150.0, "min": 0.0, "max": 1000.0, "step": 10.0, "tooltip": "一般小于80为模糊，大于150为清晰"}),
                "ten_threshold": (
                    "FLOAT", {"default": 5000.0, "min": 0.0, "max": 50000.0, "step": 100.0, "tooltip": "一般大于5000为清晰"}),
                "mode": (["laplacian", "tenengrad", "both"], {"default": "laplacian"}),
            }
        }

    RETURN_TYPES = ("BOOLEAN", "FLOAT", "FLOAT")
    RETURN_NAMES = ("is_blurry", "lap_score", "ten_score")
    FUNCTION = "execute"
    CATEGORY = "missed-tool"

    def execute(self, image, lap_threshold, ten_threshold, mode):
        return image_sharpness_check(image,
                                     lap_threshold=float(lap_threshold),
                                     ten_threshold=float(ten_threshold),
                                     mode=mode)


class ScaleMultilplePixels:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "position": (
                    ["top-left", "top-center", "top-right", "right-center", "bottom-right", "bottom-center",
                     "bottom-left",
                     "left-center", "center"], {"default": "center"}),
                "base_pixels": ("INT", {"default": 8, "min": 1, "step": 1, }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "missed-tool"

    def execute(self, image, base_pixels, position):
        _, oh, ow, _ = image.shape

        width = math.floor(ow / base_pixels) * base_pixels
        height = math.floor(oh / base_pixels) * base_pixels

        x = 0
        y = 0

        if "center" in position:
            x = round((ow - width) / 2)
            y = round((oh - height) / 2)
        if "top" in position:
            y = 0
        if "bottom" in position:
            y = oh - height
        if "left" in position:
            x = 0
        if "right" in position:
            x = ow - width

        x2 = x + width
        y2 = y + height

        if x2 > ow:
            x2 = ow
        if x < 0:
            x = 0
        if y2 > oh:
            y2 = oh
        if y < 0:
            y = 0

        image = image[:, y:y2, x:x2, :]

        return (image,)
