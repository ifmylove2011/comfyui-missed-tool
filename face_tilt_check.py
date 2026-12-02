import torch
import numpy as np
import cv2
import math
import json
import mediapipe as mp


class FaceTiltAndAreaDetector:
    def __init__(self):
        # 初始化 FaceMesh（用于角度 + 眼睛中心）
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )

        # 初始化 FaceDetection（用于面积）
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )

    def detect_roll_angle_and_center(self, image_np, w, h):
        """
        同时计算 roll 角度和双眼中心（归一化百分比）
        """
        results = self.face_mesh.process(image_np)
        if not results.multi_face_landmarks:
            return None, None, None  # angle, x%, y%

        landmarks = results.multi_face_landmarks[0].landmark

        # --- 计算 roll 角度 ---
        left_eye_outer = landmarks[263]  # 左眼外角
        right_eye_outer = landmarks[33]  # 右眼外角

        x1, y1 = int(left_eye_outer.x * w), int(left_eye_outer.y * h)
        x2, y2 = int(right_eye_outer.x * w), int(right_eye_outer.y * h)

        dx = x2 - x1
        dy = y2 - y1
        angle_deg = math.degrees(math.atan2(dy, dx))

        # 归一化到 [-90, 90]
        if angle_deg > 90:
            angle_deg -= 180
        elif angle_deg < -90:
            angle_deg += 180

        # --- 计算双眼中心（更鲁棒）---
        # 使用左右眼多个点求平均（避免单点漂移）
        LEFT_EYE_IDXS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        RIGHT_EYE_IDXS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

        def get_eye_center(idx_list):
            xs = [landmarks[i].x for i in idx_list]
            ys = [landmarks[i].y for i in idx_list]
            return sum(xs) / len(xs), sum(ys) / len(ys)

        left_cx, left_cy = get_eye_center(LEFT_EYE_IDXS)
        right_cx, right_cy = get_eye_center(RIGHT_EYE_IDXS)

        # 双眼中心 = (left + right) / 2
        center_x_norm = (left_cx + right_cx) / 2  # [0.0, 1.0]
        center_y_norm = (left_cy + right_cy) / 2  # [0.0, 1.0]

        x_percent = center_x_norm * 100.0
        y_percent = center_y_norm * 100.0

        return angle_deg, x_percent, y_percent

    def get_face_area_info(self, image_np, w, h):
        image_area = w * h
        results = self.face_detection.process(image_np)
        if not results.detections:
            return 0, image_area, 0.0

        detection = results.detections[0]
        bbox = detection.location_data.relative_bounding_box

        width_px = int(bbox.width * w)
        height_px = int(bbox.height * h)
        face_area = max(0, width_px) * max(0, height_px)
        ratio = face_area / image_area if image_area > 0 else 0.0

        return face_area, image_area, ratio


class FaceTiltAndAreaNode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),  # [B, H, W, C], float32, [0,1], RGB
                "roll_threshold_degrees": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 90.0, "step": 0.5}),
            },
        }

    RETURN_TYPES = ("FLOAT", "INT", "FLOAT", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = (
        "roll_angle_deg",
        "face_pixel_area",
        "face_area_ratio",
        "center_x_percent",
        "center_y_percent",
        "batch_results"
    )
    OUTPUT_IS_LIST = (True, True, True, True, True, True)
    FUNCTION = "detect"
    CATEGORY = "missed-tool"

    def __init__(self):
        self.detector = FaceTiltAndAreaDetector()

    def _detect_single(self, image, roll_threshold_degrees=10.0):
        # 处理 batch 中的第一张图
        img_tensor = image[0]  # [H, W, C]
        h, w = img_tensor.shape[:2]

        # 转为 uint8 [0,255] RGB（MediaPipe 需要）
        img_np = (img_tensor.detach().cpu().numpy() * 255).astype(np.uint8)

        # 检测角度和中心
        angle, x_pct, y_pct = self.detector.detect_roll_angle_and_center(img_np, w, h)
        if angle is None:
            # 无人脸：返回默认值
            detail = {
                "image_index": 1, "detected": False, "roll_angle_deg": 0.0,
                "face_pixel_area": 0, "face_area_ratio": 0.0,
                "center_x_percent": 50.0, "center_y_percent": 50.0,
                "roll_within_threshold": False,
            }
            return (0.0, 0, 0.0, 50.0, 50.0, json.dumps(detail, ensure_ascii=False))

        # 检测面积
        face_area, _, ratio = self.detector.get_face_area_info(img_np, w, h)

        detail = {
            "image_index": 1, "detected": True, "roll_angle_deg": float(angle),
            "face_pixel_area": int(face_area), "face_area_ratio": float(ratio),
            "center_x_percent": float(x_pct), "center_y_percent": float(y_pct),
            "roll_within_threshold": abs(float(angle)) <= roll_threshold_degrees,
        }
        return (
            float(angle), int(face_area), float(ratio), float(x_pct), float(y_pct),
            json.dumps(detail, ensure_ascii=False),
        )

    def detect(self, image, roll_threshold_degrees=10.0):
        """Return one aligned measurement set per IMAGE batch element."""
        if torch.is_tensor(image) and image.ndim >= 4:
            slices = [image[index:index + 1] for index in range(image.shape[0])]
        else:
            slices = [image]
        results = [self._detect_single(item, roll_threshold_degrees) for item in slices]
        return tuple([result[output] for result in results] for output in range(6))


import math


class FacePastePositionCalculator:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "src_roll_angle_deg": ("FLOAT", {"default": 0.0, "min": -90.0, "max": 90.0, "step": 0.1}),
                "src_center_x_percent": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "src_center_y_percent": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 0.1}),

                "dst_roll_angle_deg": ("FLOAT", {"default": 0.0, "min": -90.0, "max": 90.0, "step": 0.1}),
                "dst_center_x_percent": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 0.1}),
                "dst_center_y_percent": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("FLOAT", "FLOAT")
    RETURN_NAMES = ("paste_x_percent", "paste_y_percent")
    FUNCTION = "calculate"
    CATEGORY = "face/alignment"
    DESCRIPTION = "计算源人脸应贴到目标图中的百分比位置（考虑倾斜角与中心偏移）"

    def calculate(
            self,
            src_roll_angle_deg,
            src_center_x_percent,
            src_center_y_percent,
            dst_roll_angle_deg,
            dst_center_x_percent,
            dst_center_y_percent
    ):
        """
        计算贴图位置，使源人脸语义中心对齐目标人脸语义中心，
        并考虑源图自身的倾斜导致的内部偏移。
        """
        # 1. 计算源图语义中心相对于其几何中心的偏移（单位：%）
        offset_x_src = src_center_x_percent - 50.0
        offset_y_src = src_center_y_percent - 50.0

        # 2. 将该偏移从源图的局部倾斜坐标系转换到全局正立坐标系
        angle_rad = math.radians(src_roll_angle_deg)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        # 逆旋转：把源图内部的偏移向量“扶正”到全局坐标
        global_offset_x = offset_x_src * cos_a - offset_y_src * sin_a
        global_offset_y = offset_x_src * sin_a + offset_y_src * cos_a

        # 3. 贴图位置 = 目标中心 - 源的全局偏移
        paste_x = dst_center_x_percent - global_offset_x
        paste_y = dst_center_y_percent - global_offset_y

        return (float(paste_x), float(paste_y))
