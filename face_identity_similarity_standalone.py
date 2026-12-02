r"""Standalone buffalo_l identity-similarity diagnostic.

Example (run with ComfyUI's Python):
  J:\ComfyUI-aki-v3\python\python.exe face_identity_similarity_standalone.py ^
    --input D:\images\test.png --reference-dir D:\images\person
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else None


def cosine(a, b):
    return float(np.dot(a, b))  # Embeddings passed here are L2-normalized.


def largest_face(faces):
    return max(
        faces,
        key=lambda face: max(0.0, float(face.bbox[2] - face.bbox[0]))
        * max(0.0, float(face.bbox[3] - face.bbox[1])),
        default=None,
    )


def expanded_box(bbox, width, height, scale):
    x1, y1, x2, y2 = map(float, bbox)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half_w = max(1.0, (x2 - x1) * scale / 2.0)
    half_h = max(1.0, (y2 - y1) * scale / 2.0)
    return (
        max(0, int(cx - half_w)),
        max(0, int(cy - half_h)),
        min(width, int(cx + half_w)),
        min(height, int(cy + half_h)),
    )


def create_app(det_size):
    available = ort.get_available_providers()
    print(f"ONNX Runtime: {ort.__version__}")
    print(f"Available providers: {available}")
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError("CUDAExecutionProvider is unavailable")

    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CUDAExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(det_size, det_size))
    active = {
        name: model.session.get_providers()
        for name, model in app.models.items()
        if getattr(model, "session", None) is not None
    }
    print(f"Active model providers: {json.dumps(active, ensure_ascii=False)}")
    for required in ("detection", "recognition"):
        providers = active.get(required, [])
        if not providers or providers[0] != "CUDAExecutionProvider":
            raise RuntimeError(
                f"buffalo_l model '{required}' is not using CUDA: {providers}"
            )
    return app, active


def read_image(path):
    # imdecode supports Unicode paths more reliably than cv2.imread on Windows.
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot decode image: {path}")
    return image


def extract(app, image_bgr, area_ratio, expand):
    height, width = image_bgr.shape[:2]
    face = largest_face(app.get(image_bgr))
    if face is None:
        return None, None, {"detected": False, "closeup_rescue": False}

    fw = max(0.0, float(face.bbox[2] - face.bbox[0]))
    fh = max(0.0, float(face.bbox[3] - face.bbox[1]))
    ratio = (fw * fh) / max(1.0, float(width * height))
    box = expanded_box(face.bbox, width, height, expand)
    crop = image_bgr[box[1] : box[3], box[0] : box[2]].copy()
    embedding = normalize(getattr(face, "normed_embedding", None))
    rescued = False

    if ratio < area_ratio and crop.size:
        rescued_face = largest_face(app.get(crop))
        if rescued_face is not None:
            rescued_embedding = normalize(
                getattr(rescued_face, "normed_embedding", None)
            )
            if rescued_embedding is not None:
                embedding = rescued_embedding
                rescued = True

    if embedding is None or embedding.shape != (512,):
        embedding = None
    return embedding, crop, {
        "detected": True,
        "face_area_ratio": ratio,
        "closeup_rescue": rescued,
        "bbox": [float(value) for value in face.bbox],
    }


def cached_reference(app, path, cache_dir, area_ratio, expand):
    stat = path.stat()
    identity = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, area_ratio, expand)
    cache_path = cache_dir / (hashlib.sha1(repr(identity).encode()).hexdigest() + ".npy")
    if cache_path.is_file():
        embedding = normalize(np.load(cache_path))
        if embedding is not None and embedding.shape == (512,):
            return embedding, True
    embedding, _, _ = extract(app, read_image(path), area_ratio, expand)
    if embedding is not None:
        np.save(cache_path, embedding)
    return embedding, False


def clean_references(records, outlier_threshold, loo_threshold):
    if len(records) < 2:
        return records, []
    centroid = normalize(np.mean([item["embedding"] for item in records], axis=0))
    kept, removed = [], []
    for item in records:
        score = cosine(item["embedding"], centroid)
        item["centroid_similarity_before_cleaning"] = score
        (kept if score >= outlier_threshold else removed).append(item)

    if len(kept) >= 2:
        loo_kept = []
        for index, item in enumerate(kept):
            others = [other["embedding"] for i, other in enumerate(kept) if i != index]
            loo_centroid = normalize(np.mean(others, axis=0))
            score = cosine(item["embedding"], loo_centroid)
            item["loo_similarity"] = score
            (loo_kept if score >= loo_threshold else removed).append(item)
        kept = loo_kept
    return kept, [item["name"] for item in removed]


def collect_inputs(values):
    paths = []
    for value in values:
        path = Path(value).expanduser()
        if path.is_dir():
            paths.extend(
                item for item in sorted(path.iterdir())
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            )
        elif path.is_file():
            paths.append(path)
        else:
            raise RuntimeError(f"Input path does not exist: {path}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Input image(s) or directory")
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--output-dir", default="./face_identity_output")
    parser.add_argument("--cache-dir", default="./face_identity_cache")
    parser.add_argument("--pass-threshold", type=float, default=0.45)
    parser.add_argument("--outlier-threshold", type=float, default=0.30)
    parser.add_argument("--loo-threshold", type=float, default=0.35)
    parser.add_argument("--closeup-area-ratio", type=float, default=0.035)
    parser.add_argument("--closeup-expand", type=float, default=2.2)
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args()

    reference_dir = Path(args.reference_dir).expanduser()
    if not reference_dir.is_dir():
        raise RuntimeError(f"Reference directory does not exist: {reference_dir}")
    output_dir, cache_dir = Path(args.output_dir), Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    app, active_providers = create_app(args.det_size)
    reference_paths = [
        path for path in sorted(reference_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    records, skipped = [], []
    for path in reference_paths:
        try:
            embedding, cache_hit = cached_reference(
                app, path, cache_dir, args.closeup_area_ratio, args.closeup_expand
            )
            if embedding is None:
                skipped.append({"name": path.name, "reason": "no valid 512D face"})
            else:
                records.append({"name": path.name, "embedding": embedding, "cache_hit": cache_hit})
        except Exception as error:
            skipped.append({"name": path.name, "reason": str(error)})
    if not records:
        raise RuntimeError("No valid reference face embeddings")

    removed = []
    if not args.no_clean:
        records, removed = clean_references(
            records, args.outlier_threshold, args.loo_threshold
        )
    if not records:
        raise RuntimeError("Reference cleaning removed every embedding")
    centroid = normalize(np.mean([item["embedding"] for item in records], axis=0))

    results = []
    for index, path in enumerate(collect_inputs(args.input)):
        embedding, crop, metadata = extract(
            app, read_image(path), args.closeup_area_ratio, args.closeup_expand
        )
        item = {"input": str(path), **metadata}
        if embedding is None:
            item.update(similarity=0.0, passed=False, best_match="", error="No valid face")
        else:
            matches = [(record["name"], cosine(embedding, record["embedding"])) for record in records]
            best_name, best_score = max(matches, key=lambda value: value[1])
            similarity = cosine(embedding, centroid)
            item.update(
                similarity=similarity,
                passed=similarity >= args.pass_threshold,
                best_match=best_name,
                best_match_similarity=best_score,
            )
        if crop is not None and crop.size:
            crop_path = output_dir / f"{index:03d}_{path.stem}_face.jpg"
            cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(crop_path))
            item["face_crop"] = str(crop_path.resolve())
        results.append(item)
        print(json.dumps(item, ensure_ascii=False, indent=2))

    report = {
        "model": "buffalo_l",
        "embedding_dimensions": 512,
        "active_providers": active_providers,
        "reference_count": len(records),
        "references_kept": [item["name"] for item in records],
        "removed_by_cleaning": removed,
        "skipped": skipped,
        "settings": vars(args),
        "results": results,
    }
    report["settings"]["input"] = [str(value) for value in args.input]
    report_path = output_dir / "result.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFull report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
