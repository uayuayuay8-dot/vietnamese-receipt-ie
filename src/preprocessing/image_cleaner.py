"""Image preprocessing pipeline for Vietnamese thermal retail receipts.

Handles common real-world degradations in smartphone-captured receipts:
- Text skew / camera tilt (`deskew` using hybrid Hough + `minAreaRect` within [-15, 15] deg)
- Faded thermal ink & uneven shadows (`enhance_contrast` via LAB-space CLAHE on L channel)
- Sensor grain, paper texture & binarization (`denoise_and_binarize` with edge-preserving
  denoising and optional Gaussian / Sauvola adaptive thresholding)
- Batch directory processing with `tqdm` progress bar and detailed statistical logging.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from datetime import datetime
import logging
import math
from pathlib import Path
import time
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.filters import threshold_sauvola
from tqdm import tqdm

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)


@dataclass
class ImageProcessRecord:
    """Metadata captured while preprocessing a single receipt image."""

    relative_path: str
    status: Literal["SUCCESS", "ERROR"]
    input_width: int = 0
    input_height: int = 0
    output_width: int = 0
    output_height: int = 0
    detected_angle_deg: float = 0.0
    applied_angle_deg: float = 0.0
    was_rotated: bool = False
    elapsed_ms: float = 0.0
    error_message: str = ""


def load_image_safe(path: str | Path) -> np.ndarray:
    """Load an image in BGR format with Windows Unicode path & EXIF orientation support."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    with Image.open(file_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode == "L":
            return np.array(pil_img, dtype=np.uint8)
        rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def save_image_safe(path: str | Path, image: np.ndarray) -> None:
    """Save an image to disk supporting Unicode/Vietnamese file paths on Windows."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower() or ".png"

    encode_params: list[int] = []
    if suffix in {".jpg", ".jpeg"}:
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif suffix == ".png":
        encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    ok, encoded = cv2.imencode(suffix, image, encode_params)
    if not ok:
        raise IOError(f"Failed to encode output image for path: {out_path}")
    encoded.tofile(str(out_path))


class ReceiptPreprocessor:
    """End-to-end image cleaner tailored for degraded Vietnamese thermal receipts."""

    def __init__(
        self,
        max_skew_angle: float = 15.0,
        min_skew_angle: float = 0.5,
        clahe_clip_limit: float = 1.6,
        clahe_tile_grid_size: tuple[int, int] = (8, 8),
        normalize_illumination: bool = False,
        denoise_method: Literal["bilateral", "nlmeans"] = "bilateral",
        nlmeans_h: float = 7.0,
        bilateral_d: int = 5,
        bilateral_sigma_color: float = 15.0,
        bilateral_sigma_space: float = 15.0,
        preserve_color: bool = True,
        binarize: bool = False,
        threshold_method: Literal["gaussian", "sauvola"] = "gaussian",
        adaptive_block_size: int = 31,
        adaptive_c: int = 12,
    ) -> None:
        if max_skew_angle <= 0:
            raise ValueError("max_skew_angle must be positive.")
        if adaptive_block_size < 3 or adaptive_block_size % 2 == 0:
            raise ValueError("adaptive_block_size must be an odd integer >= 3.")
        if denoise_method not in {"bilateral", "nlmeans"}:
            raise ValueError("denoise_method must be 'bilateral' or 'nlmeans'.")
        if threshold_method not in {"gaussian", "sauvola"}:
            raise ValueError("threshold_method must be 'gaussian' or 'sauvola'.")

        self.max_skew_angle = float(max_skew_angle)
        self.min_skew_angle = float(min_skew_angle)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.normalize_illumination = normalize_illumination
        self.denoise_method = denoise_method
        self.nlmeans_h = float(nlmeans_h)
        self.bilateral_d = int(bilateral_d)
        self.bilateral_sigma_color = float(bilateral_sigma_color)
        self.bilateral_sigma_space = float(bilateral_sigma_space)
        self.preserve_color = preserve_color
        self.binarize = binarize
        self.threshold_method = threshold_method
        self.adaptive_block_size = int(adaptive_block_size)
        self.adaptive_c = int(adaptive_c)

        # Diagnostic state from the most recent `deskew` call
        self.last_detected_angle: float = 0.0
        self.last_applied_angle: float = 0.0

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image must be a non-empty numpy.ndarray.")
        if image.ndim not in (2, 3):
            raise ValueError(f"Unsupported image dimensions: {image.shape}")

    @staticmethod
    def _to_grayscale(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image.copy()
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        raise ValueError(f"Unsupported channel count: {image.shape}")

    @staticmethod
    def _robust_weighted_angle(
        angles: list[float], weights: list[float]
    ) -> float | None:
        """Compute an outlier-rejected weighted median/mean angle in degrees."""
        if not angles:
            return None
        arr = np.asarray(angles, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)

        order = np.argsort(arr)
        arr_sorted = arr[order]
        w_sorted = w[order]
        cum_w = np.cumsum(w_sorted)
        median_angle = float(arr_sorted[np.searchsorted(cum_w, 0.5 * cum_w[-1])])

        # Reject outliers farther than max(2.5 deg, 1.5 * MAD) from the weighted median
        abs_dev = np.abs(arr - median_angle)
        mad = float(np.median(abs_dev))
        tolerance = max(2.5, 1.5 * mad * 1.4826)
        inliers = abs_dev <= tolerance
        if not np.any(inliers):
            return median_angle
        return float(np.average(arr[inliers], weights=w[inliers]))

    def detect_skew_angle(self, image: np.ndarray) -> float:
        """Estimate text line skew angle (degrees) using binary Hough + `minAreaRect`.

        Positive angles indicate text sloping downward to the right (clockwise tilt),
        matching the counter-clockwise corrective rotation angle for `getRotationMatrix2D`.
        """
        self._validate_image(image)
        gray = self._to_grayscale(image)
        h, w = gray.shape[:2]

        # Downscale very high-resolution images during angle detection for speed & stability
        max_dim = max(h, w)
        if max_dim > 1600:
            scale = 1600.0 / max_dim
            gray = cv2.resize(
                gray,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            h, w = gray.shape[:2]

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        binary_inv = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            15,
        )

        # Clear outer 3% margin so torn receipt edges or dark backgrounds don't bias skew
        margin_y = max(2, int(0.03 * h))
        margin_x = max(2, int(0.03 * w))
        if 2 * margin_y < h and 2 * margin_x < w:
            binary_inv[:margin_y, :] = 0
            binary_inv[-margin_y:, :] = 0
            binary_inv[:, :margin_x] = 0
            binary_inv[:, -margin_x:] = 0

        # Merge characters & Vietnamese diacritics horizontally into continuous text lines
        kernel_w = max(15, min(45, w // 25))
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
        text_lines_mask = cv2.morphologyEx(
            binary_inv, cv2.MORPH_CLOSE, horiz_kernel, iterations=1
        )

        # 1) Probabilistic Hough Transform on connected text-line edges
        edges = cv2.Canny(text_lines_mask, 50, 150, apertureSize=3)
        min_line_len = max(30, w // 10)
        lines = cv2.HoughLinesP(
            edges,
            rho=1.0,
            theta=np.pi / 720.0,  # 0.25-degree angular resolution
            threshold=30,
            minLineLength=min_line_len,
            maxLineGap=max(10, w // 40),
        )

        hough_angles: list[float] = []
        hough_weights: list[float] = []
        if lines is not None:
            for line in lines[:, 0, :]:
                x1, y1, x2, y2 = map(float, line)
                dx = x2 - x1
                dy = y2 - y1
                if dx < 0:
                    dx, dy = -dx, -dy
                length = math.hypot(dx, dy)
                if length < min_line_len or dx == 0:
                    continue
                angle = math.degrees(math.atan2(dy, dx))
                if -45.0 <= angle <= 45.0:
                    hough_angles.append(angle)
                    hough_weights.append(length)

        # 2) Contour-level `minAreaRect` on horizontal binary text-line blobs
        contours, _ = cv2.findContours(
            text_lines_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        rect_angles: list[float] = []
        rect_weights: list[float] = []
        min_box_w = max(25.0, 0.08 * w)

        for cnt in contours:
            if len(cnt) < 5:
                continue
            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), _ = rect
            long_side = max(rw, rh)
            short_side = max(1.0, min(rw, rh))
            if long_side < min_box_w or (long_side / short_side) < 2.0:
                continue

            # Extract orientation directly from the longest edge of `boxPoints(rect)`
            # so angle sign & range are invariant across all OpenCV versions.
            box = cv2.boxPoints(rect)
            best_len = -1.0
            best_dx, best_dy = 1.0, 0.0
            for idx in range(4):
                p1 = box[idx]
                p2 = box[(idx + 1) % 4]
                dx = float(p2[0] - p1[0])
                dy = float(p2[1] - p1[1])
                edge_len = math.hypot(dx, dy)
                if edge_len > best_len:
                    best_len = edge_len
                    best_dx, best_dy = dx, dy

            if best_dx < 0:
                best_dx, best_dy = -best_dx, -best_dy
            if best_dx == 0:
                continue
            angle = math.degrees(math.atan2(best_dy, best_dx))
            if -45.0 <= angle <= 45.0:
                rect_angles.append(angle)
                rect_weights.append(best_len)

        hough_est = (
            self._robust_weighted_angle(hough_angles, hough_weights)
            if len(hough_angles) >= 4
            else None
        )
        rect_est = (
            self._robust_weighted_angle(rect_angles, rect_weights)
            if len(rect_angles) >= 3
            else None
        )

        if hough_est is not None and rect_est is not None:
            # Blend both estimators when consistent; prefer the one with stronger support otherwise
            if abs(hough_est - rect_est) <= 2.0:
                return 0.6 * hough_est + 0.4 * rect_est
            return hough_est if len(hough_angles) >= len(rect_angles) else rect_est
        if hough_est is not None:
            return hough_est
        if rect_est is not None:
            return rect_est

        fallback = self._robust_weighted_angle(
            hough_angles + rect_angles, hough_weights + rect_weights
        )
        return 0.0 if fallback is None else fallback

    @staticmethod
    def _rotate_bound(image: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotate an image counter-clockwise by `angle_deg` without cropping corners."""
        h, w = image.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

        abs_cos = abs(rot_mat[0, 0])
        abs_sin = abs(rot_mat[0, 1])
        new_w = int(round(h * abs_sin + w * abs_cos))
        new_h = int(round(h * abs_cos + w * abs_sin))

        rot_mat[0, 2] += (new_w / 2.0) - cx
        rot_mat[1, 2] += (new_h / 2.0) - cy

        return cv2.warpAffine(
            image,
            rot_mat,
            (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def deskew(self, image: np.ndarray) -> np.ndarray:
        """Detect text tilt and straighten receipt if skew lies within [-15, 15] degrees."""
        self._validate_image(image)
        detected_angle = self.detect_skew_angle(image)
        self.last_detected_angle = detected_angle

        if (
            -self.max_skew_angle <= detected_angle <= self.max_skew_angle
            and abs(detected_angle) >= self.min_skew_angle
        ):
            self.last_applied_angle = detected_angle
            return self._rotate_bound(image, detected_angle)

        self.last_applied_angle = 0.0
        return image.copy()

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance faded thermal characters in LAB color space using CLAHE on L channel."""
        self._validate_image(image)
        input_was_gray = image.ndim == 2
        has_alpha = image.ndim == 3 and image.shape[2] == 4
        alpha_channel: np.ndarray | None = None

        if input_was_gray:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif has_alpha:
            alpha_channel = image[:, :, 3]
            bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        else:
            bgr = image

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)

        if self.normalize_illumination:
            # Estimate low-frequency illumination/wrinkle envelope so dark shadows are lifted
            # gently without clipping bright white paper highlights (target scale = 238 < 255).
            short_dim = min(l_chan.shape[:2])
            ksize = max(21, (short_dim // 15) | 1)
            morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            bg_envelope = cv2.morphologyEx(l_chan, cv2.MORPH_CLOSE, morph_kernel)
            bg_envelope = cv2.GaussianBlur(bg_envelope, (0, 0), sigmaX=ksize * 0.5)
            bg_safe = np.maximum(bg_envelope, 30)
            l_flat = cv2.divide(l_chan, bg_safe, scale=238.0)
            l_chan = cv2.addWeighted(l_chan, 0.45, l_flat, 0.55, 0)

        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid_size,
        )
        l_enhanced = clahe.apply(l_chan)

        lab_enhanced = cv2.merge((l_enhanced, a_chan, b_chan))
        bgr_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

        if input_was_gray:
            return cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2GRAY)
        if has_alpha and alpha_channel is not None:
            return cv2.merge((*cv2.split(bgr_enhanced), alpha_channel))
        return bgr_enhanced

    def denoise_and_binarize(
        self,
        image: np.ndarray,
        binarize: bool | None = None,
        denoise_method: Literal["bilateral", "nlmeans"] | None = None,
        preserve_color: bool | None = None,
    ) -> np.ndarray:
        """Remove paper/sensor grain while preserving sharp character strokes.

        Args:
            image: Input BGR or grayscale receipt image.
            binarize: If True, apply adaptive thresholding; if False, output clean
                3-channel RGB/BGR (when `preserve_color=True`) or grayscale.
            denoise_method: Override `'bilateral'` or `'nlmeans'` denoiser.
            preserve_color: Keep 3-channel color output after LAB-CLAHE so tiny 8pt
                strokes and colored logos stay crisp for downstream OCR.
        """
        self._validate_image(image)
        method = self.denoise_method if denoise_method is None else denoise_method
        use_binarize = self.binarize if binarize is None else binarize
        keep_color = (
            self.preserve_color if preserve_color is None else preserve_color
        ) and not use_binarize

        if keep_color and image.ndim == 3 and image.shape[2] in (3, 4):
            has_alpha = image.shape[2] == 4
            alpha = image[:, :, 3] if has_alpha else None
            bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if has_alpha else image

            if method == "nlmeans":
                denoised_bgr = cv2.fastNlMeansDenoisingColored(
                    bgr,
                    None,
                    h=self.nlmeans_h,
                    hColor=self.nlmeans_h,
                    templateWindowSize=7,
                    searchWindowSize=21,
                )
            elif method == "bilateral":
                denoised_bgr = cv2.bilateralFilter(
                    bgr,
                    d=self.bilateral_d,
                    sigmaColor=self.bilateral_sigma_color,
                    sigmaSpace=self.bilateral_sigma_space,
                )
            else:
                raise ValueError(f"Unsupported denoise_method: {method}")

            if has_alpha and alpha is not None:
                return cv2.merge((*cv2.split(denoised_bgr), alpha))
            return denoised_bgr

        gray = self._to_grayscale(image)
        if method == "nlmeans":
            denoised = cv2.fastNlMeansDenoising(
                gray,
                None,
                h=self.nlmeans_h,
                templateWindowSize=7,
                searchWindowSize=21,
            )
        elif method == "bilateral":
            denoised = cv2.bilateralFilter(
                gray,
                d=self.bilateral_d,
                sigmaColor=self.bilateral_sigma_color,
                sigmaSpace=self.bilateral_sigma_space,
            )
        else:
            raise ValueError(f"Unsupported denoise_method: {method}")

        if not use_binarize:
            return denoised

        if self.threshold_method == "sauvola":
            thresh = threshold_sauvola(
                denoised, window_size=self.adaptive_block_size, k=0.18
            )
            return ((denoised > thresh) * 255).astype(np.uint8)

        return cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            self.adaptive_block_size,
            self.adaptive_c,
        )

    def preprocess(
        self, image: np.ndarray, binarize: bool | None = None
    ) -> np.ndarray:
        """Run the complete thermal-receipt preprocessing pipeline on one image."""
        deskewed = self.deskew(image)
        contrasted = self.enhance_contrast(deskewed)
        return self.denoise_and_binarize(contrasted, binarize=binarize)

    def _preprocess_with_record(
        self, image: np.ndarray, relative_path: str
    ) -> tuple[np.ndarray, ImageProcessRecord]:
        t0 = time.perf_counter()
        in_h, in_w = image.shape[:2]

        cleaned = self.preprocess(image)
        out_h, out_w = cleaned.shape[:2]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        record = ImageProcessRecord(
            relative_path=relative_path,
            status="SUCCESS",
            input_width=in_w,
            input_height=in_h,
            output_width=out_w,
            output_height=out_h,
            detected_angle_deg=round(self.last_detected_angle, 3),
            applied_angle_deg=round(self.last_applied_angle, 3),
            was_rotated=abs(self.last_applied_angle) > 0.0,
            elapsed_ms=round(elapsed_ms, 2),
        )
        return cleaned, record

    def process_batch(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        log_file: str | Path | None = None,
        subset_json: str | Path | None = None,
    ) -> dict[str, Any]:
        """Batch-process receipt images in `input_dir` (optionally filtered by `subset_json`)."""
        in_root = Path(input_dir)
        out_root = Path(output_dir)
        if not in_root.exists():
            raise FileNotFoundError(f"Input directory does not exist: {in_root}")
        out_root.mkdir(parents=True, exist_ok=True)

        log_path = (
            Path(log_file)
            if log_file is not None
            else out_root / "preprocessing_stats.log"
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)

        allowed_names: set[str] | None = None
        if subset_json is not None:
            import json

            sub_payload = json.loads(Path(subset_json).read_text(encoding="utf-8"))
            recs = sub_payload.get("receipts", sub_payload) if isinstance(sub_payload, dict) else sub_payload
            allowed_names = {str(r["img_id"]) for r in recs if isinstance(r, dict) and "img_id" in r}

        image_files = sorted(
            p
            for p in in_root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
            and (allowed_names is None or p.name in allowed_names)
        )

        records: list[ImageProcessRecord] = []
        success_count = 0
        error_count = 0

        progress = tqdm(
            image_files,
            desc="Preprocessing receipts",
            unit="img",
            dynamic_ncols=True,
        )
        for img_path in progress:
            rel_path = img_path.relative_to(in_root)
            dst_path = out_root / rel_path
            try:
                raw_img = load_image_safe(img_path)
                cleaned_img, rec = self._preprocess_with_record(
                    raw_img, rel_path.as_posix()
                )
                save_image_safe(dst_path, cleaned_img)
                records.append(rec)
                success_count += 1
            except Exception as exc:  # noqa: BLE001
                error_count += 1
                records.append(
                    ImageProcessRecord(
                        relative_path=rel_path.as_posix(),
                        status="ERROR",
                        error_message=f"{type(exc).__name__}: {exc}",
                    )
                )
            progress.set_postfix(ok=success_count, err=error_count)

        ok_records = [r for r in records if r.status == "SUCCESS"]
        rotated_records = [r for r in ok_records if r.was_rotated]

        avg_in_w = (
            float(np.mean([r.input_width for r in ok_records])) if ok_records else 0.0
        )
        avg_in_h = (
            float(np.mean([r.input_height for r in ok_records])) if ok_records else 0.0
        )
        avg_out_w = (
            float(np.mean([r.output_width for r in ok_records])) if ok_records else 0.0
        )
        avg_out_h = (
            float(np.mean([r.output_height for r in ok_records]))
            if ok_records
            else 0.0
        )
        applied_angles = [r.applied_angle_deg for r in ok_records]
        rotated_angles = [abs(r.applied_angle_deg) for r in rotated_records]

        summary: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "input_dir": str(in_root.resolve()),
            "output_dir": str(out_root.resolve()),
            "total_images": len(image_files),
            "success_count": success_count,
            "error_count": error_count,
            "avg_input_resolution": f"{avg_in_w:.1f} x {avg_in_h:.1f}",
            "avg_output_resolution": f"{avg_out_w:.1f} x {avg_out_h:.1f}",
            "rotated_images_count": len(rotated_records),
            "mean_abs_adjusted_angle_deg": (
                round(float(np.mean(rotated_angles)), 3) if rotated_angles else 0.0
            ),
            "min_adjusted_angle_deg": (
                round(float(np.min(applied_angles)), 3) if applied_angles else 0.0
            ),
            "max_adjusted_angle_deg": (
                round(float(np.max(applied_angles)), 3) if applied_angles else 0.0
            ),
            "log_file": str(log_path.resolve()),
            "records": [asdict(r) for r in records],
        }

        self._write_batch_log(log_path, summary, records)
        return summary

    def _write_batch_log(
        self,
        log_path: Path,
        summary: dict[str, Any],
        records: list[ImageProcessRecord],
    ) -> None:
        lines: list[str] = [
            "=" * 84,
            "VIETNAMESE RECEIPT PREPROCESSING - BATCH STATISTICS LOG",
            "=" * 84,
            f"Timestamp                 : {summary['timestamp']}",
            f"Input Directory           : {summary['input_dir']}",
            f"Output Directory          : {summary['output_dir']}",
            f"Config                    : max_skew=+-{self.max_skew_angle} deg | "
            f"CLAHE(clip={self.clahe_clip_limit}, grid={self.clahe_tile_grid_size}) | "
            f"denoise={self.denoise_method}(sigmaColor={self.bilateral_sigma_color}) | "
            f"preserve_color={self.preserve_color} | binarize={self.binarize} ({self.threshold_method})",
            "-" * 84,
            f"Total Images Discovered   : {summary['total_images']}",
            f"Successful Images         : {summary['success_count']}",
            f"Failed Images             : {summary['error_count']}",
            f"Average Input Resolution  : {summary['avg_input_resolution']} px (W x H)",
            f"Average Output Resolution : {summary['avg_output_resolution']} px (W x H)",
            f"Deskewed Images Count     : {summary['rotated_images_count']} / {summary['success_count']}",
            f"Mean |Adjusted Angle|     : {summary['mean_abs_adjusted_angle_deg']:.3f} deg (among rotated)",
            f"Adjusted Angle Range      : [{summary['min_adjusted_angle_deg']:.3f}, {summary['max_adjusted_angle_deg']:.3f}] deg",
            "-" * 84,
            "PER-IMAGE DETAILS:",
            f"{'STATUS':<9} | {'INPUT WxH':<13} | {'DETECTED':>9} | {'APPLIED':>9} | {'TIME(ms)':>9} | FILE",
            "-" * 84,
        ]

        if not records:
            lines.append("(No supported images found in input directory)")
        else:
            for r in records:
                if r.status == "SUCCESS":
                    dim_str = f"{r.input_width}x{r.input_height}"
                    lines.append(
                        f"{r.status:<9} | {dim_str:<13} | "
                        f"{r.detected_angle_deg:>+8.3f}° | {r.applied_angle_deg:>+8.3f}° | "
                        f"{r.elapsed_ms:>9.2f} | {r.relative_path}"
                    )
                else:
                    lines.append(
                        f"{r.status:<9} | {'N/A':<13} | {'N/A':>9} | {'N/A':>9} | "
                        f"{'N/A':>9} | {r.relative_path} -> {r.error_message}"
                    )

        lines.append("=" * 84)
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_arg_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Preprocess Vietnamese thermal receipt images in batch."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_root / "data" / "raw",
        help="Directory containing raw receipt images (default: data/raw).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "processed",
        help="Directory to write processed receipt images (default: data/processed).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional path for the batch statistics log file.",
    )
    parser.add_argument(
        "--denoise-method",
        choices=["bilateral", "nlmeans"],
        default="bilateral",
        help="Edge-preserving denoising method (default: bilateral).",
    )
    parser.add_argument(
        "--subset-json",
        type=Path,
        default=None,
        help="Optional annotation JSON (e.g. data/annotations/val.json) to process only matching images.",
    )
    parser.add_argument(
        "--bilateral-sigma-color",
        type=float,
        default=15.0,
        help="Bilateral filter sigmaColor strength (default: 15.0 to preserve 8pt fonts).",
    )
    parser.add_argument(
        "--grayscale",
        action="store_true",
        help="Convert output to single-channel grayscale instead of keeping 3-channel RGB.",
    )
    parser.add_argument(
        "--binarize",
        action="store_true",
        help="Enable adaptive thresholding instead of clean color/grayscale output.",
    )
    parser.add_argument(
        "--threshold-method",
        choices=["gaussian", "sauvola"],
        default="gaussian",
        help="Adaptive thresholding algorithm when --binarize is set.",
    )
    parser.add_argument(
        "--max-skew-angle",
        type=float,
        default=15.0,
        help="Maximum absolute skew angle in degrees allowed for rotation (default: 15.0).",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    preprocessor = ReceiptPreprocessor(
        max_skew_angle=args.max_skew_angle,
        denoise_method=args.denoise_method,
        bilateral_sigma_color=args.bilateral_sigma_color,
        bilateral_sigma_space=args.bilateral_sigma_color,
        preserve_color=not args.grayscale,
        binarize=args.binarize,
        threshold_method=args.threshold_method,
    )
    summary = preprocessor.process_batch(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        log_file=args.log_file,
        subset_json=args.subset_json,
    )
    print(
        f"\n[Done] Processed {summary['success_count']}/{summary['total_images']} images "
        f"(Errors: {summary['error_count']}, Rotated: {summary['rotated_images_count']})."
    )
    print(f"[Log]  Statistics saved to: {summary['log_file']}")


if __name__ == "__main__":
    main()
