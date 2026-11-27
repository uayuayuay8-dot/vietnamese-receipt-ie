"""FastAPI backend for Vietnamese Receipt Information Extraction & Anomaly Checking.

Features:
- One-time startup initialization (`lifespan`) of `ReceiptPreprocessor` and GPU FP16
  `ReceiptExtractor` with CUDA/ONNX kernel warm-up.
- `POST /api/extract` (`multipart/form-data`) returning structured extracted fields
  (`SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`), confidence scores, normalized
  `[x_min, y_min, x_max, y_max]` bounding boxes, anomaly flags, `latency_ms`, and
  base64-encoded cleaned receipt image.
- Sample receipt endpoints (`/api/samples`, `/api/samples/{filename}`) for 1-click UI demos.
- CORS enabled + `frontend/` mounted as the default static web interface.
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import io
from pathlib import Path
import sys
import time
from typing import Any

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageOps
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.receipt_extractor import (  # noqa: E402
    ReceiptExtractor,
    TARGET_FIELDS,
)
from src.preprocessing.image_cleaner import (  # noqa: E402
    ReceiptPreprocessor,
    SUPPORTED_EXTENSIONS,
)

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

CURATED_SAMPLES: list[dict[str, str]] = [
    {
        "filename": "mcocr_public_145013arxqp.jpg",
        "title": "Mẫu 1: VinMart+",
        "subtitle": "Hóa đơn siêu thị chuẩn",
    },
    {
        "filename": "mcocr_public_145013cxcei.jpg",
        "title": "Mẫu 2: Nhà sách Cẩm Phả",
        "subtitle": "Hóa đơn bán lẻ in nhiệt",
    },
    {
        "filename": "mcocr_public_145013atlmq.jpg",
        "title": "Mẫu 3: Minimart AnAn",
        "subtitle": "Kiểm tra đối chiếu tổng tiền",
    },
]


def _encode_bgr_to_base64_jpeg(image_bgr: np.ndarray, quality: int = 92) -> str:
    """Encode a BGR numpy image into a `data:image/jpeg;base64,...` URI."""
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode cleaned receipt image.")
    b64_str = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64_str}"


def _decode_upload_to_bgr(raw_bytes: bytes) -> np.ndarray:
    """Safely decode uploaded image bytes (with EXIF orientation) to 3-channel BGR."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _union_bbox(boxes: list[list[float]]) -> list[float] | None:
    if not boxes:
        return None
    return [
        round(min(b[0] for b in boxes), 6),
        round(min(b[1] for b in boxes), 6),
        round(max(b[2] for b in boxes), 6),
        round(max(b[3] for b in boxes), 6),
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize preprocessor & GPU FP16 ReceiptExtractor once at server startup."""
    preprocessor = ReceiptPreprocessor(
        max_skew_angle=15.0,
        min_skew_angle=0.5,
        clahe_clip_limit=1.6,
        normalize_illumination=False,
        denoise_method="bilateral",
        bilateral_d=5,
        bilateral_sigma_color=15.0,
        bilateral_sigma_space=15.0,
        preserve_color=True,
        binarize=False,
    )
    extractor = ReceiptExtractor()

    # Warm up CUDA FP16 & ONNXRuntime kernels so the first user request has minimal latency
    dummy = np.full((256, 256, 3), 240, dtype=np.uint8)
    cv2.putText(dummy, "VN RECEIPT", (25, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    _ = extractor.extract(dummy)

    app.state.preprocessor = preprocessor
    app.state.extractor = extractor
    yield


app = FastAPI(
    title="Vietnamese Receipt Information Extraction & Anomaly Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check(request: Request) -> dict[str, Any]:
    extractor: ReceiptExtractor = request.app.state.extractor
    cuda_active = extractor.device.startswith("cuda") and torch.cuda.is_available()
    return {
        "status": "ok",
        "device": extractor.device,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_active else None,
        "fp16_enabled": cuda_active,
        "kie_model_loaded": extractor.kie_model is not None,
    }


@app.get("/api/samples")
async def list_sample_receipts() -> list[dict[str, str]]:
    """Return up to 3 sample receipts available in `data/raw/` for 1-click UI testing."""
    available: list[dict[str, str]] = []
    used_names: set[str] = set()

    for item in CURATED_SAMPLES:
        candidate = RAW_DATA_DIR / item["filename"]
        if candidate.is_file():
            available.append(
                {
                    **item,
                    "url": f"/api/samples/{item['filename']}",
                }
            )
            used_names.add(item["filename"])

    if len(available) < 3 and RAW_DATA_DIR.is_dir():
        for fallback in sorted(RAW_DATA_DIR.iterdir()):
            if (
                fallback.is_file()
                and fallback.suffix.lower() in SUPPORTED_EXTENSIONS
                and fallback.name not in used_names
            ):
                idx = len(available) + 1
                available.append(
                    {
                        "filename": fallback.name,
                        "title": f"Mẫu {idx}: {fallback.stem[-6:]}",
                        "subtitle": "Hóa đơn thực tế từ data/raw/",
                        "url": f"/api/samples/{fallback.name}",
                    }
                )
                used_names.add(fallback.name)
                if len(available) >= 3:
                    break

    return available[:3]


@app.get("/api/samples/{filename}")
async def get_sample_receipt_image(filename: str) -> FileResponse:
    """Serve a raw sample receipt image safely from `data/raw/`."""
    safe_name = Path(filename).name
    if safe_name != filename or Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid sample filename.")

    target = RAW_DATA_DIR / safe_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Sample receipt not found: {safe_name}")

    return FileResponse(target)


@app.post("/api/extract")
async def extract_receipt_endpoint(
    request: Request,
    file: UploadFile = File(..., description="Receipt image file (JPEG/PNG/WebP/BMP)"),
) -> dict[str, Any]:
    """Run full Phase 1 preprocessing + Phase 2 OCR, KIE & Anomaly Checking on an image."""
    raw_bytes = await file.read()
    try:
        raw_bgr = _decode_upload_to_bgr(raw_bytes)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=400,
            detail=f"Không thể đọc file ảnh tải lên: {exc}",
        ) from exc

    preprocessor: ReceiptPreprocessor = request.app.state.preprocessor
    extractor: ReceiptExtractor = request.app.state.extractor

    t_total_start = time.perf_counter()

    # 1. Phase 1 Image Cleaning (deskew + LAB-CLAHE RGB + bilateral sigmaColor=15)
    t_prep_start = time.perf_counter()
    cleaned_bgr = preprocessor.preprocess(raw_bgr)
    deskew_angle = round(float(preprocessor.last_applied_angle), 3)
    preprocessing_ms = round((time.perf_counter() - t_prep_start) * 1000.0, 2)

    # 2. Phase 2 OCR + KIE + Post-processing Anomaly Verification
    extraction = extractor.extract(cleaned_bgr)
    display_cleaned_bgr = (
        extractor.last_upright_bgr
        if extractor.last_upright_bgr is not None
        else cleaned_bgr
    )

    total_latency_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
    cleaned_h, cleaned_w = display_cleaned_bgr.shape[:2]
    raw_h, raw_w = raw_bgr.shape[:2]

    # Build structured per-field response with text, confidence & normalized bboxes
    structured_fields: dict[str, dict[str, Any]] = {}
    entity_boxes: list[dict[str, Any]] = []

    for fld in TARGET_FIELDS:
        matched = [ln for ln in extraction.lines if ln.label == fld and ln.text.strip()]
        box_items = [
            {
                "text": ln.text,
                "confidence": round(float(ln.confidence), 4),
                "bbox": ln.bbox,
            }
            for ln in matched
        ]
        for b_item in box_items:
            entity_boxes.append({"label": fld, **b_item})

        mean_conf = (
            round(float(np.mean([ln.confidence for ln in matched])), 4)
            if matched
            else 0.0
        )
        structured_fields[fld] = {
            "text": extraction.fields.get(fld, ""),
            "confidence": mean_conf,
            "bbox": _union_bbox([ln.bbox for ln in matched]),
            "boxes": box_items,
        }

    cleaned_b64 = _encode_bgr_to_base64_jpeg(display_cleaned_bgr)

    return {
        "filename": file.filename or "uploaded_receipt.jpg",
        "latency_ms": total_latency_ms,
        "latency_breakdown_ms": {
            "preprocessing_ms": preprocessing_ms,
            "ocr_and_kie_ms": round(extraction.latency_ms, 2),
        },
        "image_info": {
            "raw_width": raw_w,
            "raw_height": raw_h,
            "cleaned_width": cleaned_w,
            "cleaned_height": cleaned_h,
            "deskew_angle_deg": deskew_angle,
            "detected_ocr_lines": len(extraction.lines),
        },
        "fields": structured_fields,
        "entities": entity_boxes,
        "parsed_total_vnd": extraction.parsed_total_vnd,
        "parsed_timestamp_iso": extraction.parsed_timestamp_iso,
        "is_anomalous": extraction.is_anomalous,
        "anomalies": [
            {
                "code": flag.code,
                "severity": flag.severity,
                "field": flag.field,
                "message": flag.message,
            }
            for flag in extraction.anomalies
        ],
        "cleaned_image_base64": cleaned_b64,
    }


FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.main:app", host="127.0.0.1", port=8000, reload=False)
