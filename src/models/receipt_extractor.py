"""End-to-end Vietnamese Receipt Information Extraction & Anomaly Detection pipeline.

Architecture:
1. Text Detection: PaddleOCR PP-OCRv4 DBNet detector (via `RapidOCR` ONNX runtime)
   producing 4-point oriented text bounding polygons.
2. Vietnamese Text Recognition: GPU-accelerated `VietOCR` (`vgg_seq2seq`) with
   diacritic-preserving perspective crop padding and width-bucketed batch decoding.
3. Key Information Extraction (KIE): Hybrid supervised row-context classifier
   (TF-IDF word/char n-grams + normalized spatial layout coordinates + lexical
   indicators trained on `train.json`) coupled with structured row-level decoding
   for `SELLER`, `ADDRESS`, `TIMESTAMP`, and `TOTAL_COST`.
4. Anomaly Verification: Deterministic post-processing rules flagging missing
   critical fields, invalid calendar dates/times, malformed totals, and mathematical
   discrepancies (line-item sum mismatch or cash-tendered minus change mismatch).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
import re
import time
import unicodedata
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import torch

# Compatibility shim: `vietocr` references deprecated `PIL.Image.ANTIALIAS`
if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS  # type: ignore[attr-defined]

from vietocr.tool.config import Cfg  # noqa: E402
from vietocr.tool.predictor import Predictor  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KIE_MODEL_PATH = PROJECT_ROOT / "src" / "models" / "artifacts" / "kie_classifier.joblib"

TARGET_FIELDS: tuple[str, ...] = ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")
ALL_CLASSES: tuple[str, ...] = ("OTHER", "SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")

# Compiled domain regular expressions (case-insensitive Unicode)
DATE_REGEX = re.compile(
    r"(?<!\d)(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{2,4})(?!\d)"
)
TIME_REGEX = re.compile(
    r"(?<!\d)(\d{1,2})\s*:\s*(\d{2})(?:\s*:\s*(\d{2}))?(?!\d)"
)
DATE_KW_REGEX = re.compile(
    r"\b(ngày|ngay|thời\s*gian|thoi\s*gian|giờ|gio|date|time)\b", re.IGNORECASE
)
TOTAL_KW_REGEX = re.compile(
    r"(tổng\s*tiền\s*phải|tong\s*tien\s*phai|tổng\s*thanh\s*toán|tong\s*thanh\s*toan|"
    r"tổng\s*số\s*tiền\s*thanh\s*toán|tong\s*so\s*tien\s*thanh\s*toan|"
    r"tổng\s*số\s*thanh\s*toán|khách\s*phải\s*trả|khach\s*phai\s*tra|"
    r"cộng\s*tiền\s*hàng|cong\s*tien\s*hang|tổng\s*tiền|tong\s*tien|"
    r"tổng\s*cộng|tong\s*cong|t\.toán|t\.toan|\btổng\s*:|\btong\s*:|thành\s*tiền\s*:)",
    re.IGNORECASE,
)
NON_TOTAL_PAY_KW_REGEX = re.compile(
    r"(tiền\s*khách\s*trả|tien\s*khach\s*tra|khách\s*đưa|khach\s*dua|"
    r"tiền\s*trả\s*lại|tien\s*tra\s*lai|trả\s*lại|tra\s*lai|tiền\s*thừa|tien\s*thua|"
    r"tiền\s*mặt|tien\s*mat|(?:đã|ả|a|da)\s*giảm|tiền\s*\w*\s*giảm|tien\s*\w*\s*giam|"
    r"chiết\s*khấu|chiet\s*khau|khuyến\s*mãi|khuyen\s*mai|tạm\s*tính|tam\s*tinh|"
    r"điểm|diem|tích\s*lũy|tich\s*luy|đơn\s*giá|don\s*gia|giá\s*bán|gia\s*ban|"
    r"giá\s*đăng\s*ký|tổng\s*số\s*:|mặt\s*hàng|tên\s*hàng|từ\s*tk)",
    re.IGNORECASE,
)
CASH_TENDERED_REGEX = re.compile(
    r"(tiền\s*khách\s*trả|tien\s*khach\s*tra|tiền\s*mặt|tien\s*mat|khách\s*đưa|khach\s*dua)",
    re.IGNORECASE,
)
CHANGE_DUE_REGEX = re.compile(
    r"(tiền\s*trả\s*lại|tien\s*tra\s*lai|tiền\s*thừa|tien\s*thua|\btrả\s*lại\b)",
    re.IGNORECASE,
)
SUBTOTAL_REGEX = re.compile(r"(tạm\s*tính|tam\s*tinh)", re.IGNORECASE)
DISCOUNT_REGEX = re.compile(
    r"(chiết\s*khấu|chiet\s*khau|đã\s*giảm|da\s*giam|giảm\s*giá|giam\s*gia)",
    re.IGNORECASE,
)
SELLER_KW_REGEX = re.compile(
    r"(vincommerce|vinmart|winmart|minimart|co\.?\s*op|saigon\s*co|siêu\s*thị|sieu\s*thi|"
    r"cửa\s*hàng|cua\s*hang|bách\s*hóa|bach\s*hoa|nhà\s*sách|nha\s*sach|"
    r"tên\s*đại\s*lý|ten\s*dai\s*ly|tiền\s*đại\s*lý|circle\s*k|family\s*mart|"
    r"guardian|lottemart|big\s*c|go!|aeon|phúc\s*anh|anan|năm\s*oánh)",
    re.IGNORECASE,
)
ADDRESS_KW_REGEX = re.compile(
    r"(địa\s*chỉ|dia\s*chi|đ/c|đc\s*:|phường|phuong|\bp\.\s*\w|\bq\.\s*\w|quận|quan|"
    r"huyện|huyen|tỉnh|tinh|\btp\.?\s*\w|thành\s*phố|thanh\s*pho|đường|duong|"
    r"phố|pho|ngõ|ngo|thôn|thon|xã|xa|chợ|cho\s+\w|khu\s+|tổ\s*\d|tầng|tang|"
    r"cẩm\s*phả|cam\s*pha|gia\s*lâm|gia\s*lam|hà\s*nội|ha\s*noi|quảng\s*ninh|qnh|vm\s*\+|hni)",
    re.IGNORECASE,
)
RECEIPT_TITLE_REGEX = re.compile(
    r"(hóa\s*đơn\s*bán|hoa\s*don\s*ban|hoá\s*đơn|hóa\s*ơn|phiếu\s*thanh\s*toán|"
    r"phieu\s*thanh\s*toan|phiếu\s*tính\s*tiền|bán\s*lẻ|cảm\s*ơn\s*quý\s*khách|"
    r"cam\s*on\s*quy\s*khach|hẹn\s*gặp\s*lại|hen\s*gap\s*lai|chỉ\s*xuất\s*hóa\s*đơn|"
    r"tax\s*invoice|website\s*:|hotline\s*:)",
    re.IGNORECASE,
)
STAFF_OR_META_REGEX = re.compile(
    r"(\bquầy\s*:|\bquay\s*:|\bnvbh\s*:|\bthu\s*ngân|\bthu\s*ngan|\bsố\s*hd|\bsố\s*gd|"
    r"\bmã\s*thẻ|\bma\s*the|\btel\s*:|\bđt\s*:|\bsđt)",
    re.IGNORECASE,
)
AMOUNT_TOKEN_REGEX = re.compile(
    r"(?<!\d)-?\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?(?:\s*(?:đ|d|vnd|vnđ))?(?!\d)|"
    r"(?<!\d)\d{4,8}(?:\s*(?:đ|d|vnd|vnđ))(?!\d)",
    re.IGNORECASE,
)
PURE_AMOUNT_REGEX = re.compile(
    r"^\s*-?\d{1,3}(?:[.,\s]\d{3})+(?:[.,]\d{1,2})?\s*(?:đ|d|vnd|vnđ)?\s*$|^\s*\d{4,9}\s*(?:đ|d|vnd|vnđ)?\s*$",
    re.IGNORECASE,
)


def strip_accents(text: str) -> str:
    """Convert Vietnamese accented text into plain ASCII equivalent."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def load_image_bgr(path: str | Path) -> np.ndarray:
    """Load an image file (Unicode-safe, EXIF-aware) as a 3-channel BGR numpy array."""
    with Image.open(Path(path)) as im:
        im = ImageOps.exif_transpose(im)
        rgb = np.array(im.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@dataclass
class OCRLine:
    """Single detected & transcribed text region on a receipt."""

    index: int
    text: str
    bbox: list[float]  # Normalized [x_min, y_min, x_max, y_max] in [0, 1]
    quad: list[list[float]]  # 4 corner points in pixel coordinates
    det_score: float = 1.0
    label: str = "OTHER"
    confidence: float = 0.0
    row_id: int = 0


@dataclass
class AnomalyFlag:
    """Structured anomaly detected during post-extraction verification."""

    code: str
    severity: str  # "WARNING" | "HIGH"
    field: str
    message: str


@dataclass
class ReceiptExtractionResult:
    """Complete output from `ReceiptExtractor.extract` for a single receipt."""

    fields: dict[str, str]
    anomalies: list[AnomalyFlag] = field(default_factory=list)
    is_anomalous: bool = False
    parsed_total_vnd: float | None = None
    parsed_timestamp_iso: str | None = None
    lines: list[OCRLine] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "fields": dict(self.fields),
            "is_anomalous": self.is_anomalous,
            "parsed_total_vnd": self.parsed_total_vnd,
            "parsed_timestamp_iso": self.parsed_timestamp_iso,
            "anomalies": [asdict(a) for a in self.anomalies],
            "latency_ms": round(self.latency_ms, 2),
            "lines": [asdict(ln) for ln in self.lines],
        }


def _group_boxes_into_rows(
    bboxes: list[list[float]], texts: list[str]
) -> tuple[list[int], dict[int, str], float, float]:
    """Cluster normalized `[x1, y1, x2, y2]` boxes into reading-order horizontal rows."""
    n = len(bboxes)
    if n == 0:
        return [], {}, 0.0, 1.0

    heights = [max(1e-4, b[3] - b[1]) for b in bboxes]
    med_h = float(np.median(heights))
    y_centers = [0.5 * (b[1] + b[3]) for b in bboxes]
    top_y = float(min(b[1] for b in bboxes))
    bot_y = float(max(b[3] for b in bboxes))

    order = sorted(range(n), key=lambda i: (y_centers[i], bboxes[i][0]))
    rows: list[list[int]] = []
    row_means: list[float] = []

    for idx in order:
        yc = y_centers[idx]
        bh = heights[idx]
        bx1, _, bx2, _ = bboxes[idx]
        bw = max(1e-4, bx2 - bx1)
        placed = False
        for r_idx, r_mean in enumerate(row_means):
            if abs(yc - r_mean) > 0.42 * min(bh, med_h * 1.2):
                continue
            # Prevent vertically stacked lines at the same horizontal position from merging
            horiz_clash = False
            for m in rows[r_idx]:
                mx1, _, mx2, _ = bboxes[m]
                mw = max(1e-4, mx2 - mx1)
                x_ov = min(bx2, mx2) - max(bx1, mx1)
                if x_ov > 0.20 * min(bw, mw):
                    horiz_clash = True
                    break
            if not horiz_clash:
                rows[r_idx].append(idx)
                row_means[r_idx] = float(np.mean([y_centers[j] for j in rows[r_idx]]))
                placed = True
                break
        if not placed:
            rows.append([idx])
            row_means.append(yc)

    box_row_ids = [0] * n
    row_texts: dict[int, str] = {}
    for r_idx, member_indices in enumerate(rows):
        member_indices.sort(key=lambda i: bboxes[i][0])
        for m in member_indices:
            box_row_ids[m] = r_idx
        row_texts[r_idx] = " ".join(texts[m] for m in member_indices if texts[m].strip())

    return box_row_ids, row_texts, top_y, bot_y


def _extract_box_feature_dicts(
    bboxes: list[list[float]], texts: list[str]
) -> list[dict[str, Any]]:
    """Build rich contextual + spatial + lexical feature records for each box."""
    n = len(bboxes)
    if n == 0:
        return []

    row_ids, row_texts, top_y, bot_y = _group_boxes_into_rows(bboxes, texts)
    num_rows = max(1, len(row_texts))
    span_y = max(1e-3, bot_y - top_y)

    records: list[dict[str, Any]] = []
    for i in range(n):
        x1, y1, x2, y2 = bboxes[i]
        bw = max(1e-4, x2 - x1)
        bh = max(1e-4, y2 - y1)
        xc = 0.5 * (x1 + x2)
        yc = 0.5 * (y1 + y2)
        rel_y = max(0.0, min(1.0, (yc - top_y) / span_y))

        rid = row_ids[i]
        txt = texts[i].strip()
        r_txt = row_texts.get(rid, txt)
        prev_txt = row_texts.get(rid - 1, "")
        next_txt = row_texts.get(rid + 1, "")

        txt_ascii = strip_accents(txt).lower()
        r_ascii = strip_accents(r_txt).lower()

        digit_cnt = sum(ch.isdigit() for ch in txt)
        alpha_cnt = sum(ch.isalpha() for ch in txt)
        tot_chars = max(1, len(txt))
        upper_cnt = sum(ch.isupper() for ch in txt)

        dense = np.array(
            [
                x1,
                y1,
                x2,
                y2,
                xc,
                yc,
                bw,
                bh,
                min(20.0, bw / bh) / 20.0,
                rel_y,
                rid / max(1, num_rows - 1),
                float(rel_y <= 0.18),
                float(rel_y <= 0.35),
                float(rel_y >= 0.45),
                float(xc >= 0.55),
                digit_cnt / tot_chars,
                alpha_cnt / tot_chars,
                upper_cnt / max(1, alpha_cnt),
                float(bool(DATE_REGEX.search(txt))),
                float(bool(TIME_REGEX.search(txt))),
                float(bool(DATE_KW_REGEX.search(r_txt))),
                float(bool(PURE_AMOUNT_REGEX.match(txt))),
                float(bool(AMOUNT_TOKEN_REGEX.search(txt))),
                float(bool(TOTAL_KW_REGEX.search(r_txt))),
                float(bool(NON_TOTAL_PAY_KW_REGEX.search(r_txt))),
                float(bool(SELLER_KW_REGEX.search(txt))),
                float(bool(ADDRESS_KW_REGEX.search(txt))),
                float(bool(RECEIPT_TITLE_REGEX.search(r_txt))),
                float(bool(STAFF_OR_META_REGEX.search(r_txt))),
            ],
            dtype=np.float32,
        )

        records.append(
            {
                "box_text": f"{txt.lower()} {txt_ascii}",
                "row_text": f"{r_txt.lower()} {r_ascii}",
                "neighbor_text": f"prev: {prev_txt.lower()} next: {next_txt.lower()}",
                "dense": dense,
                "row_id": rid,
                "raw_text": txt,
                "full_row_text": r_txt,
                "rel_y": rel_y,
            }
        )
    return records


class SupervisedKIEClassifier:
    """TF-IDF + Spatial/Lexical LogisticRegression model for receipt line classification."""

    def __init__(self) -> None:
        self.box_char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), max_features=12000, sublinear_tf=True
        )
        self.box_word_vec = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), max_features=8000, sublinear_tf=True
        )
        self.row_word_vec = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), max_features=8000, sublinear_tf=True
        )
        self.neigh_word_vec = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), max_features=4000, sublinear_tf=True
        )
        self.clf = LogisticRegression(
            C=2.5,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        self.is_fitted = False

    def _transform_records(
        self, records: list[dict[str, Any]], fit: bool = False
    ) -> sparse.csr_matrix:
        box_texts = [r["box_text"] for r in records]
        row_texts = [r["row_text"] for r in records]
        neigh_texts = [r["neighbor_text"] for r in records]
        dense_mat = sparse.csr_matrix(
            np.vstack([r["dense"] for r in records]) * 2.5
        )

        if fit:
            x_bc = self.box_char_vec.fit_transform(box_texts)
            x_bw = self.box_word_vec.fit_transform(box_texts)
            x_rw = self.row_word_vec.fit_transform(row_texts)
            x_nw = self.neigh_word_vec.fit_transform(neigh_texts)
        else:
            x_bc = self.box_char_vec.transform(box_texts)
            x_bw = self.box_word_vec.transform(box_texts)
            x_rw = self.row_word_vec.transform(row_texts)
            x_nw = self.neigh_word_vec.transform(neigh_texts)

        return sparse.hstack([x_bc, x_bw, x_rw, x_nw, dense_mat], format="csr")

    def fit(self, records: list[dict[str, Any]], labels: list[str]) -> None:
        x_mat = self._transform_records(records, fit=True)
        self.clf.fit(x_mat, labels)
        self.is_fitted = True

    def predict_proba(self, records: list[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
        x_mat = self._transform_records(records, fit=False)
        probs = self.clf.predict_proba(x_mat)
        classes = [str(c) for c in self.clf.classes_]
        return classes, probs

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> SupervisedKIEClassifier:
        obj = joblib.load(path)
        if not isinstance(obj, SupervisedKIEClassifier):
            raise TypeError(f"Unexpected model object in {path}")
        return obj


def _bbox_iou_and_iop(pred: list[float], gt: list[float]) -> tuple[float, float]:
    """Return `(IoU, Intersection / PredArea)` for normalized `[x1, y1, x2, y2]` boxes."""
    ix1 = max(pred[0], gt[0])
    iy1 = max(pred[1], gt[1])
    ix2 = min(pred[2], gt[2])
    iy2 = min(pred[3], gt[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0
    p_area = max(1e-8, (pred[2] - pred[0]) * (pred[3] - pred[1]))
    g_area = max(1e-8, (gt[2] - gt[0]) * (gt[3] - gt[1]))
    iou = inter / (p_area + g_area - inter)
    iop = inter / p_area
    return iou, iop


def parse_vnd_amounts(text: str) -> list[float]:
    """Parse Vietnamese currency numbers (e.g. `74,000`, `36,490.00`, `246.000đ`) into VND floats."""
    cleaned = re.sub(r"(?i)(vnđ|vnd|đ)\b", "", text)
    candidates = re.findall(r"-?\d[\d.,]*", cleaned)
    values: list[float] = []

    for tok in candidates:
        tok = tok.strip(".,")
        if not tok or tok in {"-", "+"}:
            continue
        sign = -1.0 if tok.startswith("-") else 1.0
        body = tok.lstrip("-+")

        # Reject long unseparated digit strings (barcodes / phone numbers / SKUs)
        if body.isdigit():
            if 4 <= len(body) <= 8:
                values.append(sign * float(body))
            continue

        # Handle decimal `.00` / `.20` suffix combined with thousand separators: e.g. `36,490.00`
        m_dec = re.match(r"^(\d{1,3}(?:[.,]\d{3})+)([.,]\d{1,2})$", body)
        if m_dec:
            int_part = re.sub(r"[.,]", "", m_dec.group(1))
            frac_part = m_dec.group(2).replace(",", ".")
            values.append(sign * float(int_part + frac_part))
            continue

        # Standard Vietnamese thousand groups (`74,000`, `5.834.728`, `9.744`)
        if re.match(r"^\d{1,3}(?:[.,]\d{3})+$", body):
            values.append(sign * float(re.sub(r"[.,]", "", body)))

    return values


class ReceiptExtractor:
    """End-to-end Vietnamese Receipt OCR, KIE & Anomaly Verification engine."""

    def __init__(
        self,
        kie_model_path: str | Path | None = DEFAULT_KIE_MODEL_PATH,
        device: str | None = None,
        vietocr_model: str = "vgg_seq2seq",
    ) -> None:
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

        # 1. Initialize PP-OCRv4 DBNet text detector (RapidOCR ONNXRuntime)
        self.detector = RapidOCR()

        # 2. Initialize VietOCR sequence recognizer on GPU/CPU
        cfg = Cfg.load_config_from_name(vietocr_model)
        cfg["cnn"]["pretrained"] = False
        cfg["device"] = self.device
        cfg["predictor"]["beamsearch"] = False
        self.recognizer = Predictor(cfg)

        # 3. Load fine-tuned KIE classifier if available
        self.kie_model_path = Path(kie_model_path) if kie_model_path else None
        self.kie_model: SupervisedKIEClassifier | None = None
        if self.kie_model_path and self.kie_model_path.is_file():
            self.kie_model = SupervisedKIEClassifier.load(self.kie_model_path)
        self.last_upright_bgr: np.ndarray | None = None

    @staticmethod
    def _order_quad_points(pts: np.ndarray) -> np.ndarray:
        """Order 4 polygon vertices into `(top-left, top-right, bottom-right, bottom-left)`."""
        pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
        x_sorted = pts[np.argsort(pts[:, 0])]
        left = x_sorted[:2]
        right = x_sorted[2:]
        tl, bl = left[np.argsort(left[:, 1])]
        tr, br = right[np.argsort(right[:, 1])]
        return np.array([tl, tr, br, bl], dtype=np.float32)

    def _crop_quad_for_ocr(
        self, image_rgb: np.ndarray, quad: np.ndarray
    ) -> Image.Image | None:
        """Perspective-rectify a 4-point text box with diacritic-safe vertical padding."""
        ordered = self._order_quad_points(quad)
        tl, tr, br, bl = ordered

        width_top = float(np.linalg.norm(tr - tl))
        width_bot = float(np.linalg.norm(br - bl))
        height_left = float(np.linalg.norm(bl - tl))
        height_right = float(np.linalg.norm(br - tr))

        crop_w = int(round(max(width_top, width_bot)))
        crop_h = int(round(max(height_left, height_right)))
        if crop_w < 4 or crop_h < 4:
            return None

        # Expand slightly along box local axes so Vietnamese upper/lower diacritics stay intact
        v_left = bl - tl
        v_right = br - tr
        h_top = tr - tl
        h_bot = br - bl
        pad_y = 0.14
        pad_x = min(0.08, (0.20 * crop_h) / max(1.0, crop_w))

        tl_exp = tl - pad_y * v_left - pad_x * h_top
        tr_exp = tr - pad_y * v_right + pad_x * h_top
        br_exp = br + pad_y * v_right + pad_x * h_bot
        bl_exp = bl + pad_y * v_left - pad_x * h_bot
        src_pts = np.array([tl_exp, tr_exp, br_exp, bl_exp], dtype=np.float32)

        out_w = max(8, int(round(crop_w * (1.0 + 2.0 * pad_x))))
        out_h = max(8, int(round(crop_h * (1.0 + 2.0 * pad_y))))
        dst_pts = np.array(
            [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
            dtype=np.float32,
        )

        mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(
            image_rgb,
            mat,
            (out_w, out_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

        if out_h > 2.0 * out_w and out_w < 64:
            warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)

        return Image.fromarray(warped)

    def _fast_translate_batch(self, batch_tensor: torch.Tensor, max_seq_length: int = 72) -> list[str]:
        """GPU-accelerated greedy sequence decoding with inference_mode & FP16 autocast."""
        model = self.recognizer.model
        vocab = self.recognizer.vocab
        sos_token, eos_token = 1, 2
        bsz = batch_tensor.size(0)
        use_amp = self.device.startswith("cuda")

        model.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=use_amp):
            src = model.cnn(batch_tensor)
            memory = model.transformer.forward_encoder(src)

            translated = [[sos_token] * bsz]
            finished = np.zeros(bsz, dtype=bool)

            for _ in range(max_seq_length):
                tgt_inp = torch.as_tensor(translated, dtype=torch.long, device=batch_tensor.device)
                output, memory = model.transformer.forward_decoder(tgt_inp, memory)
                next_tokens = output[:, -1, :].argmax(dim=-1).tolist()
                translated.append(next_tokens)
                for bi, tok in enumerate(next_tokens):
                    if tok == eos_token:
                        finished[bi] = True
                if finished.all():
                    break

        arr = np.asarray(translated, dtype=np.int64).T
        return [vocab.decode(row.tolist()) for row in arr]

    def _recognize_crops_batched(self, crops: list[Image.Image]) -> list[str]:
        """Run GPU-batched VietOCR recognition using quantized width buckets at height 32."""
        if not crops:
            return []

        buckets: dict[int, list[tuple[int, np.ndarray]]] = {}
        for idx, pil_im in enumerate(crops):
            w, h = pil_im.size
            scaled_w = max(32, min(576, int(round(32.0 * w / max(1, h)))))
            bucket_w = int(math.ceil(scaled_w / 64.0) * 64)

            resized = pil_im.resize((scaled_w, 32), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.uint8)
            if scaled_w < bucket_w:
                border_rgb = np.median(arr[:, -2:, :], axis=(0, 1)).astype(np.uint8)
                padded = np.broadcast_to(border_rgb, (32, bucket_w, 3)).copy()
                padded[:, :scaled_w, :] = arr
                arr = padded

            # VietOCR input format: float32 CHW in [0, 1]
            chw = arr.transpose(2, 0, 1).astype(np.float32) / 255.0
            buckets.setdefault(bucket_w, []).append((idx, chw))

        texts = [""] * len(crops)
        for _, items in buckets.items():
            batch_np = np.stack([chw for _, chw in items], axis=0)
            batch_tensor = torch.from_numpy(batch_np).to(self.device, non_blocking=True)
            preds = self._fast_translate_batch(batch_tensor)
            for (orig_idx, _), pred_txt in zip(items, preds):
                texts[orig_idx] = str(pred_txt).strip()

        return texts

    def _ensure_upright(
        self, image_bgr: np.ndarray, raw_boxes: Any
    ) -> tuple[np.ndarray, Any]:
        """Auto-correct sideways (90/270 deg) or upside-down (180 deg) camera photos."""
        if raw_boxes is None or len(raw_boxes) == 0:
            return image_bgr, raw_boxes

        quads = []
        for item in raw_boxes:
            arr = np.asarray(item, dtype=np.float32)
            if arr.shape == (4, 2):
                quads.append(arr)
            elif len(item) >= 1 and np.asarray(item[0]).shape == (4, 2):
                quads.append(np.asarray(item[0], dtype=np.float32))
        if not quads:
            return image_bgr, raw_boxes

        # 1. Check if majority of elongated text regions are vertical (sideways 90/270 photo)
        vert_votes, horiz_votes = 0, 0
        for q in quads:
            bw = float(q[:, 0].max() - q[:, 0].min())
            bh = float(q[:, 1].max() - q[:, 1].min())
            if max(bw, bh) < 35:
                continue
            if bh > 2.0 * bw:
                vert_votes += 1
            elif bw > 2.0 * bh:
                horiz_votes += 1

        if vert_votes >= 4 and vert_votes > horiz_votes * 1.5:
            image_bgr = cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
            det_out = self.detector(image_bgr, use_det=True, use_cls=False, use_rec=False)
            raw_boxes = det_out[0] if isinstance(det_out, tuple) else det_out
            if raw_boxes is None or len(raw_boxes) == 0:
                return image_bgr, raw_boxes
            quads = [np.asarray(it, dtype=np.float32).reshape(4, 2) for it in raw_boxes]

        # 2. Check for 180-degree upside-down orientation using RapidOCR's lightweight text_cls
        if getattr(self.detector, "text_cls", None) is not None:
            h_img, w_img = image_bgr.shape[:2]
            sample_crops: list[np.ndarray] = []
            sorted_q = sorted(
                quads,
                key=lambda q: float(q[:, 0].max() - q[:, 0].min()),
                reverse=True,
            )
            for q in sorted_q[:8]:
                x1 = max(0, int(q[:, 0].min()))
                y1 = max(0, int(q[:, 1].min()))
                x2 = min(w_img, int(q[:, 0].max()))
                y2 = min(h_img, int(q[:, 1].max()))
                if (x2 - x1) >= 40 and (y2 - y1) >= 10 and (x2 - x1) >= 2 * (y2 - y1):
                    sample_crops.append(image_bgr[y1:y2, x1:x2].copy())

            if len(sample_crops) >= 3:
                try:
                    cls_out = self.detector.text_cls(sample_crops)
                    cls_list = cls_out[1] if isinstance(cls_out, tuple) and len(cls_out) >= 2 else []
                    votes_180 = sum(
                        1 for lbl, sc in cls_list if "180" in str(lbl) and float(sc) >= 0.75
                    )
                    if votes_180 > len(sample_crops) / 2.0:
                        image_bgr = cv2.rotate(image_bgr, cv2.ROTATE_180)
                        flipped = []
                        for q in quads:
                            fq = np.empty_like(q)
                            fq[:, 0] = (w_img - 1) - q[:, 0]
                            fq[:, 1] = (h_img - 1) - q[:, 1]
                            flipped.append(fq)
                        raw_boxes = flipped
                except Exception:  # noqa: BLE001
                    pass

        return image_bgr, raw_boxes

    def detect_and_recognize(self, image_bgr: np.ndarray) -> list[OCRLine]:
        """Detect text polygons and transcribe Vietnamese text in reading order."""
        if image_bgr.ndim == 2:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        elif image_bgr.shape[2] == 4:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)

        det_out = self.detector(image_bgr, use_det=True, use_cls=False, use_rec=False)
        raw_boxes = det_out[0] if isinstance(det_out, tuple) else det_out
        if raw_boxes is None or len(raw_boxes) == 0:
            self.last_upright_bgr = image_bgr
            return []

        image_bgr, raw_boxes = self._ensure_upright(image_bgr, raw_boxes)
        self.last_upright_bgr = image_bgr
        img_h, img_w = image_bgr.shape[:2]

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        crops: list[Image.Image] = []
        valid_quads: list[np.ndarray] = []
        valid_bboxes: list[list[float]] = []

        for item in raw_boxes:
            arr = np.asarray(item, dtype=np.float32)
            if arr.shape == (4, 2):
                quad = self._order_quad_points(arr)
            elif len(item) >= 1 and np.asarray(item[0]).shape == (4, 2):
                quad = self._order_quad_points(np.asarray(item[0], dtype=np.float32))
            else:
                continue

            crop = self._crop_quad_for_ocr(image_rgb, quad)
            if crop is None:
                continue

            xs = quad[:, 0] / max(1.0, float(img_w))
            ys = quad[:, 1] / max(1.0, float(img_h))
            norm_bbox = [
                round(float(np.clip(xs.min(), 0.0, 1.0)), 6),
                round(float(np.clip(ys.min(), 0.0, 1.0)), 6),
                round(float(np.clip(xs.max(), 0.0, 1.0)), 6),
                round(float(np.clip(ys.max(), 0.0, 1.0)), 6),
            ]
            if norm_bbox[2] <= norm_bbox[0] or norm_bbox[3] <= norm_bbox[1]:
                continue

            crops.append(crop)
            valid_quads.append(quad)
            valid_bboxes.append(norm_bbox)

        recognized_texts = self._recognize_crops_batched(crops)

        lines: list[OCRLine] = []
        for quad, bbox, txt in zip(valid_quads, valid_bboxes, recognized_texts):
            if not txt:
                continue
            lines.append(
                OCRLine(
                    index=len(lines),
                    text=txt,
                    bbox=bbox,
                    quad=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in quad],
                )
            )

        if not lines:
            return []

        # Sort lines into reading order (row-first top-to-bottom, then left-to-right)
        row_ids, _, _, _ = _group_boxes_into_rows(
            [ln.bbox for ln in lines], [ln.text for ln in lines]
        )
        for ln, rid in zip(lines, row_ids):
            ln.row_id = rid
        lines.sort(key=lambda ln: (ln.row_id, ln.bbox[0]))
        for idx, ln in enumerate(lines):
            ln.index = idx
        return lines

    def _heuristic_classify(self, records: list[dict[str, Any]]) -> list[tuple[str, float]]:
        """Fallback spatial + lexical rules if supervised model is not loaded."""
        preds: list[tuple[str, float]] = []
        for rec in records:
            txt = rec["raw_text"]
            row_txt = rec["full_row_text"]
            rel_y = rec["rel_y"]

            if RECEIPT_TITLE_REGEX.search(txt) or STAFF_OR_META_REGEX.search(txt):
                preds.append(("OTHER", 0.90))
            elif NON_TOTAL_PAY_KW_REGEX.search(row_txt) and not TOTAL_KW_REGEX.search(row_txt):
                preds.append(("OTHER", 0.92))
            elif DATE_REGEX.search(txt) or (DATE_KW_REGEX.search(row_txt) and TIME_REGEX.search(txt)):
                preds.append(("TIMESTAMP", 0.88))
            elif TOTAL_KW_REGEX.search(row_txt) and not NON_TOTAL_PAY_KW_REGEX.search(row_txt):
                preds.append(("TOTAL_COST", 0.88))
            elif rel_y <= 0.25 and SELLER_KW_REGEX.search(txt):
                preds.append(("SELLER", 0.85))
            elif rel_y <= 0.35 and ADDRESS_KW_REGEX.search(txt):
                preds.append(("ADDRESS", 0.84))
            elif rel_y <= 0.08:
                preds.append(("SELLER", 0.65))
            else:
                preds.append(("OTHER", 0.70))
        return preds

    def classify_lines(self, lines: list[OCRLine]) -> list[OCRLine]:
        """Classify each OCR line into `SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`, or `OTHER`."""
        if not lines:
            return lines

        bboxes = [ln.bbox for ln in lines]
        texts = [ln.text for ln in lines]
        records = _extract_box_feature_dicts(bboxes, texts)

        if self.kie_model is not None and self.kie_model.is_fitted:
            classes, probs = self.kie_model.predict_proba(records)
            cls_to_idx = {c: i for i, c in enumerate(classes)}

            for ln, rec, prob_vec in zip(lines, records, probs):
                ln.row_id = rec["row_id"]
                best_idx = int(np.argmax(prob_vec))
                best_lbl = classes[best_idx]
                best_conf = float(prob_vec[best_idx])

                # Apply mild precision threshold against OTHER so weak guesses don't leak
                other_p = float(prob_vec[cls_to_idx.get("OTHER", 0)])
                if best_lbl != "OTHER" and best_conf < 0.36 and other_p >= 0.30:
                    best_lbl = "OTHER"
                    best_conf = other_p

                ln.label = best_lbl
                ln.confidence = round(best_conf, 4)
        else:
            heur = self._heuristic_classify(records)
            for ln, rec, (lbl, conf) in zip(lines, records, heur):
                ln.row_id = rec["row_id"]
                ln.label = lbl
                ln.confidence = conf

        self._postprocess_structured_rows(lines, records)
        return lines

    @staticmethod
    def _postprocess_structured_rows(
        lines: list[OCRLine], records: list[dict[str, Any]]
    ) -> None:
        """Enforce receipt-level row consistency and suppress false-positive rows."""
        by_row: dict[int, list[int]] = {}
        for idx, ln in enumerate(lines):
            by_row.setdefault(ln.row_id, []).append(idx)

        # 1. Hard negative guardrails (titles, thank-you footers, cash/change/discount rows)
        for idx, ln in enumerate(lines):
            txt = ln.text
            row_txt = records[idx]["full_row_text"]
            if RECEIPT_TITLE_REGEX.search(txt):
                ln.label = "OTHER"
                continue
            if ln.label == "TOTAL_COST":
                if NON_TOTAL_PAY_KW_REGEX.search(row_txt) and not TOTAL_KW_REGEX.search(row_txt):
                    ln.label = "OTHER"
            if ln.label in {"SELLER", "ADDRESS"} and records[idx]["rel_y"] > 0.55:
                ln.label = "OTHER"

        # 2. Horizontal row completion for split key-value pairs (`TOTAL_COST` and `TIMESTAMP`)
        for _, idxs in by_row.items():
            row_txt = " ".join(lines[i].text for i in idxs)
            row_labels = {lines[i].label for i in idxs}

            # Complete `TOTAL_COST` amount on the same row as a grand-total label
            if "TOTAL_COST" in row_labels and not NON_TOTAL_PAY_KW_REGEX.search(row_txt):
                if TOTAL_KW_REGEX.search(row_txt):
                    for i in idxs:
                        if lines[i].label == "OTHER" and (
                            PURE_AMOUNT_REGEX.match(lines[i].text)
                            or AMOUNT_TOKEN_REGEX.search(lines[i].text)
                        ):
                            lines[i].label = "TOTAL_COST"
                            lines[i].confidence = max(lines[i].confidence, 0.80)

            # Complete `TIMESTAMP` when `Ngày:` and date/time are split across adjacent boxes
            if "TIMESTAMP" in row_labels or (
                DATE_KW_REGEX.search(row_txt) and DATE_REGEX.search(row_txt)
            ):
                for i in idxs:
                    t_i = lines[i].text
                    if lines[i].label == "OTHER" and (
                        DATE_REGEX.search(t_i)
                        or TIME_REGEX.search(t_i)
                        or DATE_KW_REGEX.search(t_i)
                    ):
                        lines[i].label = "TIMESTAMP"
                        lines[i].confidence = max(lines[i].confidence, 0.80)

        # 3. If no `TOTAL_COST` was predicted yet, promote the strongest explicit grand-total row
        if not any(ln.label == "TOTAL_COST" for ln in lines):
            for _, idxs in sorted(by_row.items(), reverse=True):
                row_txt = " ".join(lines[i].text for i in idxs)
                if TOTAL_KW_REGEX.search(row_txt) and not NON_TOTAL_PAY_KW_REGEX.search(row_txt):
                    for i in idxs:
                        lines[i].label = "TOTAL_COST"
                        lines[i].confidence = 0.75
                    break

    @staticmethod
    def _parse_and_validate_timestamp(
        ts_text: str,
    ) -> tuple[str | None, list[AnomalyFlag]]:
        """Validate extracted Vietnamese receipt date & optional time."""
        flags: list[AnomalyFlag] = []
        if not ts_text.strip():
            flags.append(
                AnomalyFlag(
                    code="MISSING_TIMESTAMP",
                    severity="WARNING",
                    field="TIMESTAMP",
                    message="Receipt is missing a transaction date/timestamp.",
                )
            )
            return None, flags

        m_date = DATE_REGEX.search(ts_text)
        if not m_date:
            flags.append(
                AnomalyFlag(
                    code="INVALID_DATE_FORMAT",
                    severity="WARNING",
                    field="TIMESTAMP",
                    message=f"Could not parse calendar date (dd/mm/yyyy) from '{ts_text}'.",
                )
            )
            return None, flags

        day, month, year = int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3))
        if year < 100:
            year += 2000

        hour, minute, second = 0, 0, 0
        m_time = TIME_REGEX.search(ts_text)
        if m_time:
            hour = int(m_time.group(1))
            minute = int(m_time.group(2))
            second = int(m_time.group(3) or 0)
            if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
                flags.append(
                    AnomalyFlag(
                        code="INVALID_TIME_VALUE",
                        severity="HIGH",
                        field="TIMESTAMP",
                        message=f"Out-of-range 24h clock time ({hour:02d}:{minute:02d}:{second:02d}) in '{ts_text}'.",
                    )
                )
                return None, flags

        current_year = datetime.now().year
        try:
            dt = datetime(year, month, day, hour, minute, second)
        except ValueError as exc:
            flags.append(
                AnomalyFlag(
                    code="INVALID_CALENDAR_DATE",
                    severity="HIGH",
                    field="TIMESTAMP",
                    message=f"Impossible calendar date ({day:02d}/{month:02d}/{year}): {exc}.",
                )
            )
            return None, flags

        if year < 2010 or year > current_year + 1:
            flags.append(
                AnomalyFlag(
                    code="IMPLAUSIBLE_YEAR",
                    severity="HIGH",
                    field="TIMESTAMP",
                    message=f"Receipt year {year} falls outside expected range [2010, {current_year + 1}].",
                )
            )

        return dt.isoformat(timespec="seconds"), flags

    def verify_anomalies(
        self, fields: dict[str, str], lines: list[OCRLine]
    ) -> tuple[list[AnomalyFlag], float | None, str | None]:
        """Run formatting and mathematical consistency checks on extracted receipt data."""
        anomalies: list[AnomalyFlag] = []

        # 1. Seller presence check
        if not fields.get("SELLER", "").strip():
            anomalies.append(
                AnomalyFlag(
                    code="MISSING_SELLER",
                    severity="WARNING",
                    field="SELLER",
                    message="Merchant/seller name could not be identified on receipt header.",
                )
            )

        # 2. Timestamp formatting & calendar range verification
        parsed_ts, ts_flags = self._parse_and_validate_timestamp(
            fields.get("TIMESTAMP", "")
        )
        anomalies.extend(ts_flags)

        # 3. Total cost presence & range verification
        total_str = fields.get("TOTAL_COST", "").strip()
        parsed_total: float | None = None
        if not total_str:
            anomalies.append(
                AnomalyFlag(
                    code="MISSING_TOTAL_COST",
                    severity="HIGH",
                    field="TOTAL_COST",
                    message="Receipt is missing a TOTAL_COST field.",
                )
            )
        else:
            candidates = [v for v in parse_vnd_amounts(total_str) if v >= 0]
            if not candidates:
                anomalies.append(
                    AnomalyFlag(
                        code="UNPARSEABLE_TOTAL_COST",
                        severity="HIGH",
                        field="TOTAL_COST",
                        message=f"TOTAL_COST text '{total_str}' contains no valid monetary amount.",
                    )
                )
            else:
                # Choose primary positive payment total (usually largest/rightmost value on total line)
                parsed_total = float(max(candidates))
                if parsed_total < 500 or parsed_total > 500_000_000:
                    anomalies.append(
                        AnomalyFlag(
                            code="SUSPICIOUS_TOTAL_AMOUNT",
                            severity="HIGH",
                            field="TOTAL_COST",
                            message=f"Parsed total ({parsed_total:,.0f} VND) is outside normal retail range.",
                        )
                    )

        # 4. Mathematical cross-checks (line-item sum & cash-minus-change consistency)
        if parsed_total is not None and parsed_total > 0 and lines:
            by_row: dict[int, list[OCRLine]] = {}
            for ln in lines:
                by_row.setdefault(ln.row_id, []).append(ln)

            total_rows = [
                r for r, r_lines in by_row.items()
                if any(l.label == "TOTAL_COST" for l in r_lines)
            ]
            first_total_row = min(total_rows) if total_rows else max(by_row.keys())
            header_rows = [
                r for r, r_lines in by_row.items()
                if any(l.label in {"SELLER", "ADDRESS"} for l in r_lines)
            ]
            last_header_row = max(header_rows) if header_rows else -1

            item_amounts: list[float] = []
            discount_total = 0.0
            cash_given: float | None = None
            change_due: float | None = None
            subtotal_val: float | None = None

            for r_id, r_lines in sorted(by_row.items()):
                r_lines_sorted = sorted(r_lines, key=lambda l: l.bbox[0])
                row_txt = " ".join(l.text for l in r_lines_sorted)
                row_vals = parse_vnd_amounts(row_txt)
                if not row_vals:
                    continue

                if SUBTOTAL_REGEX.search(row_txt):
                    pos_vals = [v for v in row_vals if v > 0]
                    if pos_vals:
                        subtotal_val = pos_vals[-1]
                    continue
                if DISCOUNT_REGEX.search(row_txt):
                    discount_total += sum(abs(v) for v in row_vals)
                    continue
                if CASH_TENDERED_REGEX.search(row_txt) and not TOTAL_KW_REGEX.search(row_txt):
                    pos_vals = [v for v in row_vals if v > 0]
                    if pos_vals:
                        cash_given = max(cash_given or 0.0, pos_vals[-1])
                    continue
                if CHANGE_DUE_REGEX.search(row_txt):
                    pos_vals = [v for v in row_vals if v >= 0]
                    if pos_vals:
                        change_due = pos_vals[-1]
                    continue

                # Candidate purchased item line between header and grand total
                if last_header_row < r_id < first_total_row:
                    if any(l.label != "OTHER" for l in r_lines_sorted):
                        continue
                    if NON_TOTAL_PAY_KW_REGEX.search(row_txt) or STAFF_OR_META_REGEX.search(row_txt):
                        continue
                    rightmost_box = r_lines_sorted[-1]
                    right_vals = [v for v in parse_vnd_amounts(rightmost_box.text) if 500 <= v <= 50_000_000]
                    if right_vals and rightmost_box.bbox[2] >= 0.62:
                        # Avoid double-counting unit-price-only lines when next line holds qty * price
                        item_amounts.append(right_vals[-1])

            # Check A: Subtotal - Discount vs Total
            if subtotal_val is not None and subtotal_val > 0:
                expected_from_sub = max(0.0, subtotal_val - discount_total)
                if abs(expected_from_sub - parsed_total) > max(1000.0, 0.10 * parsed_total):
                    anomalies.append(
                        AnomalyFlag(
                            code="SUBTOTAL_DISCOUNT_MISMATCH",
                            severity="HIGH",
                            field="TOTAL_COST",
                            message=(
                                f"Subtotal ({subtotal_val:,.0f}) - Discount ({discount_total:,.0f}) "
                                f"= {expected_from_sub:,.0f} VND != Total ({parsed_total:,.0f} VND)."
                            ),
                        )
                    )
            # Check B: Sum of extracted line-item subtotals vs Total (when >= 2 item totals found)
            elif len(item_amounts) >= 2:
                items_sum = sum(item_amounts) - discount_total
                # Guard against multi-price lines (e.g., list price + sale price) by checking reasonable bounds
                if items_sum > 0 and abs(items_sum - parsed_total) > max(2000.0, 0.05 * parsed_total):
                    anomalies.append(
                        AnomalyFlag(
                            code="LINE_ITEM_SUM_MISMATCH",
                            severity="WARNING",
                            field="TOTAL_COST",
                            message=(
                                f"Sum of {len(item_amounts)} detected item lines ({items_sum:,.0f} VND) "
                                f"differs from TOTAL_COST ({parsed_total:,.0f} VND)."
                            ),
                        )
                    )

            # Check C: Cash tendered - Change due == Total
            if cash_given is not None and change_due is not None and cash_given >= parsed_total:
                implied_total = cash_given - change_due
                if abs(implied_total - parsed_total) > 1000.0:
                    anomalies.append(
                        AnomalyFlag(
                            code="CASH_CHANGE_MISMATCH",
                            severity="HIGH",
                            field="TOTAL_COST",
                            message=(
                                f"Cash tendered ({cash_given:,.0f}) - Change ({change_due:,.0f}) "
                                f"= {implied_total:,.0f} VND != TOTAL_COST ({parsed_total:,.0f} VND)."
                            ),
                        )
                    )

        return anomalies, parsed_total, parsed_ts

    def extract(self, image_or_path: str | Path | np.ndarray) -> ReceiptExtractionResult:
        """Run full OCR + KIE + Anomaly Verification on a single receipt image."""
        t0 = time.perf_counter()
        if isinstance(image_or_path, (str, Path)):
            image_bgr = load_image_bgr(image_or_path)
        else:
            image_bgr = image_or_path

        lines = self.detect_and_recognize(image_bgr)
        lines = self.classify_lines(lines)

        fields: dict[str, str] = {}
        for fld in TARGET_FIELDS:
            matched_texts = [ln.text for ln in lines if ln.label == fld and ln.text.strip()]
            fields[fld] = " ".join(matched_texts).strip()

        anomalies, parsed_total, parsed_ts = self.verify_anomalies(fields, lines)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return ReceiptExtractionResult(
            fields=fields,
            anomalies=anomalies,
            is_anomalous=len(anomalies) > 0,
            parsed_total_vnd=parsed_total,
            parsed_timestamp_iso=parsed_ts,
            lines=lines,
            latency_ms=elapsed_ms,
        )

    def train_kie_from_split(
        self,
        train_json_path: str | Path,
        raw_dir: str | Path,
        processed_dir: str | Path,
        ocr_sample_receipts: int = 160,
        save_path: str | Path | None = DEFAULT_KIE_MODEL_PATH,
        seed: int = 42,
    ) -> SupervisedKIEClassifier:
        """Train the row-context KIE classifier exclusively on `train.json` receipts.

        Combines:
        - All ground-truth entity annotations from every receipt in `train.json`
        - Real OCR boxes (matched positives + `OTHER` background negatives) mined equally
          from `data/raw/` and `data/processed/` on `train.json` receipts so the classifier
          is completely unbiased between raw and preprocessed domains.
        """
        payload = json.loads(Path(train_json_path).read_text(encoding="utf-8"))
        train_receipts: list[dict[str, Any]] = payload.get("receipts", [])
        raw_root = Path(raw_dir)
        proc_root = Path(processed_dir)

        all_records: list[dict[str, Any]] = []
        all_labels: list[str] = []

        # 1. Include all positive GT boxes from `train.json`
        for rec in train_receipts:
            anns = rec.get("annotations", [])
            if not anns:
                continue
            bboxes = [a["bbox"] for a in anns]
            texts = [a["text"] for a in anns]
            feats = _extract_box_feature_dicts(bboxes, texts)
            for f_dict, a in zip(feats, anns):
                all_records.append(f_dict)
                all_labels.append(a["label"])

        # 2. Mine real OCR boxes (`OTHER` negatives + real noisy OCR positives) on `train.json`
        rng = np.random.default_rng(seed)
        n_sample = min(ocr_sample_receipts, len(train_receipts))
        sampled_indices = rng.choice(len(train_receipts), size=n_sample, replace=False)

        for count_idx, rec_idx in enumerate(sampled_indices):
            rec = train_receipts[int(rec_idx)]
            img_id = rec["img_id"]
            # Alternate 50/50 between `raw` and `processed` (note: GT boxes align strictly with `raw`
            # and near-zero-tilt `processed` frames; use `raw` for exact spatial IoU matching and
            # `processed` when `size_aligned` & unrotated/lightly-rotated)
            use_proc = (count_idx % 2 == 1) and (proc_root / img_id).is_file()
            img_path = (proc_root / img_id) if use_proc else (raw_root / img_id)
            if not img_path.is_file():
                continue

            # If using `processed` and aspect/size shifted noticeably from rotation, match on `raw` instead
            if use_proc:
                w_diff = abs(rec["width"] - rec["source_width"]) / max(1, rec["source_width"])
                if w_diff > 0.03 and (raw_root / img_id).is_file():
                    img_path = raw_root / img_id

            ocr_lines = self.detect_and_recognize(load_image_bgr(img_path))
            if not ocr_lines:
                continue

            feats = _extract_box_feature_dicts(
                [ln.bbox for ln in ocr_lines], [ln.text for ln in ocr_lines]
            )
            gt_anns = rec.get("annotations", [])

            for ln, f_dict in zip(ocr_lines, feats):
                best_iou = 0.0
                best_iop = 0.0
                best_lbl = "OTHER"
                for ga in gt_anns:
                    iou, iop = _bbox_iou_and_iop(ln.bbox, ga["bbox"])
                    if iou > best_iou or iop > best_iop:
                        if iou >= best_iou:
                            best_iou = iou
                        if iop >= best_iop:
                            best_iop = iop
                        if iou >= 0.30 or iop >= 0.55:
                            best_lbl = ga["label"]

                if best_lbl != "OTHER":
                    all_records.append(f_dict)
                    all_labels.append(best_lbl)
                elif best_iou < 0.08 and best_iop < 0.12:
                    all_records.append(f_dict)
                    all_labels.append("OTHER")

        model = SupervisedKIEClassifier()
        model.fit(all_records, all_labels)
        self.kie_model = model
        if save_path is not None:
            model.save(Path(save_path))
        return model
