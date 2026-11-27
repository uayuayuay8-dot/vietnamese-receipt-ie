# VN-Receipt IE: End-to-End Vietnamese Retail Receipt Information Extraction & Anomaly Verification

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA FP16](https://img.shields.io/badge/PyTorch-CUDA%20FP16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Dataset: MC-OCR](https://img.shields.io/badge/Benchmark-MC--OCR%20Vietnamese%20Receipts-2563EB)](#experimental-results-validation--ablation-study)

> **Tóm tắt Dự án (Vietnamese Summary):**
> **VN-Receipt IE** là hệ thống nghiên cứu & triển khai End-to-End cho bài toán **Trích xuất thông tin trọng yếu (Key Information Extraction — KIE)** và **Kiểm tra bất thường tự động** trên hóa đơn bán lẻ in nhiệt tiếng Việt (bộ dữ liệu chuẩn **MC-OCR**, `1,153` hóa đơn toàn khung). Hệ thống kết hợp tiền xử lý thị giác máy tính chuyên biệt (**Deskewing + LAB-CLAHE bảo toàn 3 kênh RGB + Bilateral Filtering nhẹ**), phát hiện vùng chữ đa hướng (**PP-OCRv4 DBNet**), nhận dạng tiếng Việt có dấu tăng tốc GPU FP16 (**VietOCR Seq2Seq**), mô hình phân loại ngữ cảnh dòng (**Supervised Row-Context KIE**) cho 4 thực thể (`SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`), cùng bộ quy tắc hậu kiểm toán học & định dạng thời gian thực qua **FastAPI + Web Demo tương tác**.

![Interactive Web Demo Result](docs/demo_result.png)

---

## 1. Problem Statement & Motivation

Smartphone-captured Vietnamese thermal receipts pose compounding challenges for standard OCR and document understanding pipelines:
1. **Severe Physical & Photometric Degradations:** Faded thermal ink, crumpled paper folds, uneven hand shadows, perspective tilt, and arbitrary `90°`/`180°` camera orientations.
2. **Dense Vietnamese Diacritics & Typography Variance:** Vietnamese scripts carry stacked vowel + tone diacritics (`ấ, ể, ộ, ữ, đ`) across heterogeneous fonts — ranging from stylized merchant logos (`VinCommerce`, `Saigon Co.op`) to ultra-small **8pt condensed dot-matrix addresses**.
3. **Layout Ambiguity & Financial Integrity:** Monetary values appear across item rows, discounts, cash tendered (`Tiền khách trả`), change due (`Tiền trả lại`), and grand totals (`Tổng thanh toán`). Reliable extraction requires **horizontal row context** and **post-extraction mathematical verification** to flag corrupted or anomalous receipts.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Raw Receipt Image"] --> B["Phase 1: Image Cleaner (Deskew + LAB-CLAHE RGB + Bilateral σ=15)"]
    B --> C["PP-OCRv4 DBNet Detector + 90°/180° Orientation Fix"]
    C --> D["VietOCR Seq2Seq (CUDA FP16 Width-Bucketed Batch)"]
    D --> E["Supervised Row-Context KIE Classifier (SELLER, ADDRESS, TIMESTAMP, TOTAL_COST)"]
    E --> F["Anomaly Verification (Date/Time, Total & Line-Item Math)"]
    F --> G["FastAPI JSON + SVG Web UI"]
```

### Pipeline Components
1. **Color-Preserving Receipt Preprocessing (`src/preprocessing/image_cleaner.py`):**
   - **Hybrid Skew Correction (`deskew`):** Estimates text-line tilt via horizontal morphological closing + Probabilistic Hough Transform (`HoughLinesP`) cross-checked with version-invariant `minAreaRect` long-edge vectors; straightens tilts within `[-15°, +15°]` (`|θ| ≥ 0.5°`) with non-cropping bound expansion.
   - **Luminance Contrast Enhancement (`enhance_contrast`):** Applies localized CLAHE (`clipLimit=1.6, tileGridSize=(8,8)`) strictly on the **`L` channel in CIE-LAB color space**, boosting faded thermal ink without clipping bright paper highlights while **preserving all 3 RGB channels**.
   - **Fine-Stroke Denoising (`denoise_and_binarize`):** Uses gentle 3-channel edge-preserving `cv2.bilateralFilter(d=5, sigmaColor=15, sigmaSpace=15)` (with optional Non-Local Means and Gaussian/Sauvola adaptive binarization).
2. **Text Detection & Diacritic-Safe Recognition (`src/models/receipt_extractor.py`):**
   - **PP-OCRv4 DBNet (`RapidOCR` ONNX):** Extracts 4-point oriented text polygons and automatically corrects `90°`/`180°` sideways or upside-down photos via lightweight text-orientation voting.
   - **Perspective Crop Padding + Batched FP16 `VietOCR` (`vgg_seq2seq`):** Expands vertical crop bounds by `14%` along local quad axes so upper/lower Vietnamese tonal marks are never clipped, then groups crops into quantized width buckets (`height=32`) for `torch.inference_mode()` + CUDA `FP16` autocast decoding.
3. **Supervised Row-Context KIE Classifier (`src/models/artifacts/kie_classifier.joblib`):**
   - Clusters OCR boxes into non-overlapping horizontal receipt rows and extracts word/char-wb TF-IDF features across `(box_text, full_row_text, prev_row, next_row)` fused with **29 normalized spatial & lexical features** (`rel_y` within receipt text span, horizontal alignment, currency/date/header indicators).
   - Trained strictly on the `80%` training split (`922` receipts) using balanced `LogisticRegression` + structured row-pair completion for split key-value rows (e.g., `"Tổng cộng"` ↔ `"127,000"`).
4. **Deterministic Anomaly Verification:**
   - Audits extracted outputs for `MISSING_SELLER`, `MISSING_TIMESTAMP`, `INVALID_DATE_FORMAT`, `INVALID_CALENDAR_DATE`, `INVALID_TIME_VALUE`, `IMPLAUSIBLE_YEAR`, `MISSING_TOTAL_COST`, `UNPARSEABLE_TOTAL_COST`, `LINE_ITEM_SUM_MISMATCH`, `SUBTOTAL_DISCOUNT_MISMATCH`, and `CASH_CHANGE_MISMATCH`.

### Repository Structure
```text
vn-receipt-ie/
├── data/
│   ├── raw/                        # Raw full-frame receipt images (git-ignored)
│   ├── processed/                  # Cleaned RGB receipt images (git-ignored)
│   └── annotations/
│       └── eval_metrics.json       # Reproducible validation & ablation metrics
├── docs/
│   └── demo_result.png             # Live FastAPI Web Demo screenshot
├── frontend/
│   └── index.html                  # Single-page Tailwind CSS + SVG KIE Web UI
├── notebooks/
│   ├── preprocessing_sample.png    # Side-by-side Before vs. After visual grid
│   └── error_analysis.md           # Top-20 worst validation cases & root causes
├── src/
│   ├── preprocessing/
│   │   ├── image_cleaner.py        # ReceiptPreprocessor class & batch CLI
│   │   ├── visualize_comparison.py # Visual QA grid generator
│   │   ├── convert_mcocr.py        # Official MC-OCR CSV -> JSON & Label Studio converter
│   │   └── split_dataset.py        # Stratified 80/20 train/val splitter
│   ├── models/
│   │   ├── receipt_extractor.py    # End-to-end OCR + Row-KIE + Anomaly engine
│   │   ├── evaluate.py             # Validation, Phase 1 ablation & error report CLI
│   │   └── artifacts/
│   │       └── kie_classifier.joblib
│   └── api/
│       └── main.py                 # FastAPI server (GPU FP16 startup + /api/extract)
└── requirements.txt
```

---

## 3. Experimental Results: Validation & Ablation Study

All evaluations were conducted on the held-out **20% validation set (`231` full-frame receipts)** stratified from `1,153` valid annotated MC-OCR receipts (`922` train / `231` val, zero data leakage) on an **NVIDIA GeForce RTX 3050 (6 GB) Laptop GPU**. Metrics report token-level **Precision (%)**, **Recall (%)**, **F1-Score (%)**, and normalized **Character Similarity (%)** from [`data/annotations/eval_metrics.json`](data/annotations/eval_metrics.json).

### Per-Field Extraction Performance & Preprocessing Ablation

| Field | Raw Precision (%) | Raw Recall (%) | Raw F1 (%) | Phase 1 v1 F1 (%) *(Grayscale, σ=45)* | **Phase 1 v2 Precision (%)** *(RGB, σ=15)* | **Phase 1 v2 Recall (%)** *(RGB, σ=15)* | **Phase 1 v2 F1 (%)** *(RGB, σ=15)* | **Δ F1 (`v2 - Raw`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SELLER` | 64.08 | 81.34 | 71.68 | 68.02 | **69.07** | 80.99 | **74.55** | **+2.87%** |
| `ADDRESS` | 68.39 | 70.97 | 69.66 | 63.17 | 67.64 | **71.22** | **69.39** *(CharSim 78.08%)* | -0.27% *(+6.22% vs. v1)* |
| `TIMESTAMP` | 76.15 | 89.37 | 82.23 | 79.66 | 74.89 | 88.09 | **80.95** | -1.28% *(+1.29% vs. v1)* |
| `TOTAL_COST` | 68.94 | 74.51 | 71.61 | 72.89 | **69.40** | **76.33** | **72.70** | **+1.09%** |
| **Macro Average** | 69.39 | 79.05 | 73.80 | 70.94 | **70.25** | **79.16** | **74.40** | **+0.60%** *(+3.46% vs. v1)* |
| **Micro Average** | 70.07 | 77.20 | 73.46 | 69.93 | 70.04 | **77.35** | **73.51** | **+0.05%** *(+3.58% vs. v1)* |

### Latency & Anomaly Detection Impact (`val.json`, 231 Receipts)

| Pipeline Variant | Mean Latency (`ms/img`) | Median Latency (`ms/img`) | P95 Latency (`ms/img`) | `UNPARSEABLE_TOTAL_COST` Cases | Total Receipts Flagged Anomalous |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Raw Baseline (`data/raw/`)** | 780.77 ms | 764.46 ms | 1,071.17 ms | 24 | 123 / 231 |
| **Phase 1 v2 (`data/processed/`, RGB + σ=15)** | 881.78 ms | 845.99 ms | 1,305.22 ms | **13 (-45.8%)** | **113 / 231** |

![Preprocessing Visual Comparison](notebooks/preprocessing_sample.png)

---

## 4. Key Findings & Error Analysis

Detailed side-by-side inspection of the 20 lowest-scoring validation receipts ([`notebooks/error_analysis.md`](notebooks/error_analysis.md)) revealed three critical engineering insights:

1. **Why 3-Channel RGB + `bilateralFilter(sigmaColor=15)` Outperforms Aggressive Grayscale Smoothing:**
   - In **Phase 1 v1** (single-channel grayscale + morphological background division + `bilateralFilter(d=7, sigmaColor=45)`), bold bottom-of-receipt payment lines (`TOTAL_COST`) improved by `+1.28%` F1, **but `ADDRESS` dropped by `-6.49%` F1 (`69.66% → 63.17%`) and `SELLER` dropped by `-3.66%` F1 (`71.68% → 68.02%`)**.
   - **Root Cause:** Vietnamese supermarket chains (e.g., `VinMart+`) print multi-line store addresses in **8pt condensed thermal fonts** with ~`1.5 px` stroke widths on blue-tinted paper, alongside stylized brand logos (`VinCommerce`). Collapsing chromatic channels to grayscale and applying a wide radiometric range (`sigmaColor=45`) blurred sub-pixel inter-character gaps. On `VietOCR`'s attention-based `vgg_seq2seq` decoder, merged strokes caused cursive `VinCommerce` to be misread as `UnCommerce` and triggered autoregressive repetition loops (`THỊ THỊ THỊ...`) on degraded address lines.
   - **Resolution (Phase 1 v2):** Applying CLAHE (`clipLimit=1.6`) exclusively on the `L` channel in `LAB` space while **retaining all 3 RGB channels** and tightening `bilateralFilter` to `sigmaColor=15` (plus raising `min_skew_angle` to `0.5°` to avoid sub-degree bicubic resampling blur) yielded a **`+6.53%` F1 jump on `SELLER` (`74.55%`, `+2.87%` above raw)** and a **`+6.22%` F1 recovery on `ADDRESS` (`69.39%`, lifting Recall to `71.22%` and Character Similarity to `78.08%`, both exceeding raw)**, while cutting `UNPARSEABLE_TOTAL_COST` failures by **45.8%** (`24 → 13`).

2. **Upstream Ground-Truth Noise in MC-OCR:**
   - Several `0%` F1 outliers in the validation tail (e.g., `mcocr_public_145014cmdbw.jpg`, `mcocr_public_145014tsvjp.jpg`) are **correctly extracted by `ReceiptExtractor`**, where upstream crowd-annotated labels in MC-OCR either omitted `SELLER`/`ADDRESS`/`TIMESTAMP` or concatenated `TOTAL_COST` tokens into the `TIMESTAMP` annotation.

3. **Remaining Bottlenecks & Future Work:**
   - Severely crumpled or motion-blurred receipts (`anno_image_quality < 0.35`) still challenge generic pretrained `vgg_seq2seq` weights. Fine-tuning `VietOCR` (`vgg_transformer`) directly on cropped polygons from `train.json` and distilling the DBNet detector to TensorRT/CUDA ONNX are direct next steps to push Macro F1 beyond `82%+` at `<150 ms/image`.

---

## 5. Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/uayuayuay8-dot/vietnamese-receipt-ie.git
cd vietnamese-receipt-ie

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install PyTorch (CUDA 12.4 build recommended for NVIDIA GPUs) + project dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Run the Interactive FastAPI Web Demo
```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
- **Web UI Dashboard:** Open [http://127.0.0.1:8000](http://127.0.0.1:8000) — drag & drop any receipt image (or click the sample receipt buttons if `data/raw/` is populated) to inspect side-by-side raw vs. LAB-CLAHE cleaned images, color-coded KIE bounding boxes, confidence scores, latency, and anomaly alerts.
- **Interactive OpenAPI Docs:** Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### 3. Query `POST /api/extract` via CLI
```bash
curl -X POST "http://127.0.0.1:8000/api/extract" \
  -F "file=@path/to/receipt.jpg"
```

### 4. Reproduce Dataset Preprocessing & Phase 2 Ablation (Optional, requires MC-OCR data)
```bash
# 1. Clean raw receipt images (LAB-CLAHE RGB + bilateral sigmaColor=15 + deskew)
python src/preprocessing/image_cleaner.py --input-dir data/raw --output-dir data/processed

# 2. Generate Before-vs-After visual sample grid
python src/preprocessing/visualize_comparison.py

# 3. Convert MC-OCR CSV annotations & create stratified 80/20 split
python src/preprocessing/convert_mcocr.py
python src/preprocessing/split_dataset.py

# 4. Run validation evaluation, raw-vs-processed ablation & top-20 error analysis
python src/models/evaluate.py
```
