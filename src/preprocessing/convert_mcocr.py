"""Convert MC-OCR ground-truth CSV annotations into unified JSON & Label Studio formats.

Workflow:
1. Inspect exact column names and sample rows from `data/annotations/mcocr_train_df.csv`.
2. Map MC-OCR category IDs (`15 -> SELLER`, `16 -> ADDRESS`, `17 -> TIMESTAMP`,
   `18 -> TOTAL_COST`) and convert polygon segmentation coordinates into normalized
   `[x_min, y_min, x_max, y_max]` bounding boxes in `[0.0, 1.0]`.
3. Match entries against `data/processed/` images and export:
   - `data/annotations/ground_truth.json` (complete unified dataset)
   - `data/annotations/label_studio_preview.json` (20-image sample for visual QA)
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import random
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CATEGORY_ID_TO_LABEL: dict[int, str] = {
    15: "SELLER",
    16: "ADDRESS",
    17: "TIMESTAMP",
    18: "TOTAL_COST",
}

TEXT_DELIMITER = "|||"


def inspect_csv_schema(csv_path: Path, num_samples: int = 2) -> list[str]:
    """Print exact column names and parsed sample rows from the MC-OCR CSV file."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        sample_rows = [ row for _, row in zip(range(num_samples), reader) ]

    print("=" * 84)
    print("1. MC-OCR CSV SCHEMA INSPECTION")
    print("=" * 84)
    print(f"CSV File     : {csv_path}")
    print(f"Column Names : {fieldnames}")
    print("-" * 84)

    for idx, row in enumerate(sample_rows, start=1):
        polygons = ast.literal_eval(row["anno_polygons"]) if row["anno_polygons"].strip() else []
        texts = row["anno_texts"].split(TEXT_DELIMITER) if row["anno_texts"] else []
        raw_labels = row["anno_labels"].split(TEXT_DELIMITER) if row["anno_labels"] else []

        print(
            f"Sample Row #{idx}: img_id='{row['img_id']}' | anno_num={row['anno_num']} "
            f"| quality={float(row['anno_image_quality']):.4f}"
        )
        if polygons:
            p0 = polygons[0]
            print(f"  Polygon keys : {list(p0.keys())}")
            print(
                f"  First entity : category_id={p0.get('category_id')} "
                f"({CATEGORY_ID_TO_LABEL.get(p0.get('category_id'), 'UNKNOWN')}) | "
                f"raw_label='{raw_labels[0] if raw_labels else ''}' | "
                f"text='{texts[0] if texts else ''}'"
            )
            print(
                f"  First coords : canvas=({p0.get('width')}x{p0.get('height')}), "
                f"segmentation={p0.get('segmentation')}"
            )
    print("=" * 84)
    return fieldnames


def polygon_to_normalized_bbox(
    poly_obj: dict[str, Any],
) -> list[float] | None:
    """Convert a polygon annotation object into normalized `[x_min, y_min, x_max, y_max]`."""
    width = float(poly_obj.get("width", 0))
    height = float(poly_obj.get("height", 0))
    if width <= 0 or height <= 0:
        return None

    xs: list[float] = []
    ys: list[float] = []
    segmentation = poly_obj.get("segmentation") or []
    for segment in segmentation:
        if isinstance(segment, (list, tuple)) and len(segment) >= 4:
            xs.extend(float(v) for v in segment[0::2])
            ys.extend(float(v) for v in segment[1::2])

    # Fallback to COCO `[x, y, w, h]` bbox if segmentation points are missing
    if not xs or not ys:
        raw_bbox = poly_obj.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            bx, by, bw, bh = map(float, raw_bbox)
            xs = [bx, bx + bw]
            ys = [by, by + bh]
        else:
            return None

    x_min = max(0.0, min(1.0, min(xs) / width))
    y_min = max(0.0, min(1.0, min(ys) / height))
    x_max = max(0.0, min(1.0, max(xs) / width))
    y_max = max(0.0, min(1.0, max(ys) / height))

    if x_max <= x_min or y_max <= y_min:
        return None

    return [
        round(x_min, 6),
        round(y_min, 6),
        round(x_max, 6),
        round(y_max, 6),
    ]


def _resolve_processed_image(processed_dir: Path, img_id: str) -> Path | None:
    """Match `img_id` to its corresponding file in `data/processed/`."""
    direct = processed_dir / img_id
    if direct.is_file():
        return direct

    stem = Path(img_id).stem
    for candidate in processed_dir.glob(f"{stem}.*"):
        if candidate.is_file():
            return candidate
    return None


def build_label_studio_task(receipt: dict[str, Any]) -> dict[str, Any]:
    """Format a single unified receipt entry as a Label Studio pre-annotated import task."""
    rel_posix = receipt["image_path"]
    proc_w = int(receipt["width"])
    proc_h = int(receipt["height"])
    img_stem = Path(receipt["img_id"]).stem

    results: list[dict[str, Any]] = []
    for ann in receipt["annotations"]:
        x_min, y_min, x_max, y_max = ann["bbox"]
        x_pct = round(x_min * 100.0, 4)
        y_pct = round(y_min * 100.0, 4)
        w_pct = round((x_max - x_min) * 100.0, 4)
        h_pct = round((y_max - y_min) * 100.0, 4)
        region_id = f"{img_stem}_r{ann['id']}"

        # Bounding box label region (RectangleLabels)
        results.append(
            {
                "id": region_id,
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": proc_w,
                "original_height": proc_h,
                "image_rotation": 0,
                "value": {
                    "x": x_pct,
                    "y": y_pct,
                    "width": w_pct,
                    "height": h_pct,
                    "rotation": 0,
                    "rectanglelabels": [ann["label"]],
                },
            }
        )

        # Linked OCR text transcript for the same region ID (TextArea)
        results.append(
            {
                "id": region_id,
                "from_name": "transcription",
                "to_name": "image",
                "type": "textarea",
                "original_width": proc_w,
                "original_height": proc_h,
                "image_rotation": 0,
                "value": {
                    "x": x_pct,
                    "y": y_pct,
                    "width": w_pct,
                    "height": h_pct,
                    "rotation": 0,
                    "text": [ann["text"]],
                },
            }
        )

    return {
        "data": {
            "image": f"/data/local-files/?d={rel_posix}",
            "img_id": receipt["img_id"],
            "source_size": f"{receipt['source_width']}x{receipt['source_height']}",
            "processed_size": f"{proc_w}x{proc_h}",
            "size_aligned": receipt["size_aligned"],
            "image_quality": receipt["image_quality"],
        },
        "annotations": [
            {
                "result": results,
            }
        ],
    }


def convert_mcocr_dataset(
    csv_path: Path,
    processed_dir: Path,
    ground_truth_out: Path,
    ls_preview_out: Path,
    preview_count: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Parse MC-OCR CSV, match against `processed_dir`, and export JSON artifacts."""
    inspect_csv_schema(csv_path, num_samples=2)

    if not processed_dir.is_dir():
        raise FileNotFoundError(f"Processed images directory not found: {processed_dir}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    receipts: list[dict[str, Any]] = []
    label_counts: Counter[str] = Counter({lbl: 0 for lbl in CATEGORY_ID_TO_LABEL.values()})

    missing_image_count = 0
    empty_annotation_count = 0
    unknown_category_count = 0
    size_aligned_count = 0

    for row in rows:
        img_id = row["img_id"].strip()
        proc_path = _resolve_processed_image(processed_dir, img_id)
        if proc_path is None:
            missing_image_count += 1
            continue

        raw_polys = row.get("anno_polygons", "").strip()
        polygons: list[dict[str, Any]] = ast.literal_eval(raw_polys) if raw_polys else []
        texts = row["anno_texts"].split(TEXT_DELIMITER) if row.get("anno_texts") else []

        if not polygons:
            empty_annotation_count += 1
            continue

        with Image.open(proc_path) as im:
            proc_w, proc_h = im.size

        src_w = int(polygons[0].get("width", proc_w))
        src_h = int(polygons[0].get("height", proc_h))

        # Check whether processed image dimensions stay within ~5% of CSV canvas dimensions
        # (accounts for minor deskew expansion vs. pre-cropped receipt images)
        w_ratio = abs(proc_w - src_w) / max(1, src_w)
        h_ratio = abs(proc_h - src_h) / max(1, src_h)
        size_aligned = w_ratio <= 0.08 and h_ratio <= 0.08

        parsed_annotations: list[dict[str, Any]] = []
        for idx, poly in enumerate(polygons):
            cat_id = int(poly.get("category_id", -1))
            label = CATEGORY_ID_TO_LABEL.get(cat_id)
            if label is None:
                unknown_category_count += 1
                continue

            norm_bbox = polygon_to_normalized_bbox(poly)
            if norm_bbox is None:
                continue

            transcript = texts[idx].strip() if idx < len(texts) else ""
            parsed_annotations.append(
                {
                    "id": len(parsed_annotations),
                    "category_id": cat_id,
                    "label": label,
                    "text": transcript,
                    "bbox": norm_bbox,
                }
            )
            label_counts[label] += 1

        if not parsed_annotations:
            empty_annotation_count += 1
            continue

        if size_aligned:
            size_aligned_count += 1

        try:
            rel_image_path = proc_path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            rel_image_path = proc_path.as_posix()

        quality_str = row.get("anno_image_quality", "").strip()
        quality_val = round(float(quality_str), 6) if quality_str else None

        receipts.append(
            {
                "img_id": img_id,
                "image_path": rel_image_path,
                "width": proc_w,
                "height": proc_h,
                "source_width": src_w,
                "source_height": src_h,
                "size_aligned": size_aligned,
                "image_quality": quality_val,
                "num_annotations": len(parsed_annotations),
                "annotations": parsed_annotations,
            }
        )

    ordered_label_counts = {
        CATEGORY_ID_TO_LABEL[cid]: int(label_counts[CATEGORY_ID_TO_LABEL[cid]])
        for cid in sorted(CATEGORY_ID_TO_LABEL)
    }

    summary = {
        "total_csv_rows": len(rows),
        "matched_processed_images": len(receipts) + empty_annotation_count,
        "valid_annotated_receipts": len(receipts),
        "skipped_missing_images": missing_image_count,
        "skipped_empty_annotations": empty_annotation_count,
        "skipped_unknown_categories": unknown_category_count,
        "size_aligned_receipts": size_aligned_count,
        "size_mismatched_receipts": len(receipts) - size_aligned_count,
        "total_annotations": sum(ordered_label_counts.values()),
        "label_counts": ordered_label_counts,
    }

    ground_truth_payload = {
        "dataset": "MC-OCR Vietnamese Retail Receipts",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "bbox_format": "normalized [x_min, y_min, x_max, y_max] in [0.0, 1.0]",
        "category_mapping": {str(k): v for k, v in CATEGORY_ID_TO_LABEL.items()},
        "summary": summary,
        "receipts": receipts,
    }

    ground_truth_out.parent.mkdir(parents=True, exist_ok=True)
    ground_truth_out.write_text(
        json.dumps(ground_truth_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Sample up to `preview_count` valid receipts for Label Studio visual verification
    rng = random.Random(seed)
    sample_size = min(preview_count, len(receipts))
    sampled_receipts = rng.sample(receipts, k=sample_size)
    ls_tasks = [build_label_studio_task(rec) for rec in sampled_receipts]

    ls_preview_out.parent.mkdir(parents=True, exist_ok=True)
    ls_preview_out.write_text(
        json.dumps(ls_tasks, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n2. CONVERSION SUMMARY")
    print("=" * 84)
    print(f"Total CSV Rows               : {summary['total_csv_rows']}")
    print(f"Matched in data/processed/   : {summary['matched_processed_images']}")
    print(f"Skipped (missing image)      : {summary['skipped_missing_images']}")
    print(f"Skipped (empty annotations)  : {summary['skipped_empty_annotations']}")
    print(f"Valid Annotated Receipts     : {summary['valid_annotated_receipts']}")
    print(f"Total Entity Bounding Boxes  : {summary['total_annotations']}")
    print(
        f"Canvas Dimension Alignment   : {summary['size_aligned_receipts']} aligned / "
        f"{summary['size_mismatched_receipts']} cropped-or-resized vs. CSV source"
    )
    print("-" * 84)
    print("LABEL COUNTS PER CLASS:")
    for cid, label_name in sorted(CATEGORY_ID_TO_LABEL.items()):
        print(f"  [{cid}] {label_name:<12} : {ordered_label_counts[label_name]:>6}")
    print("-" * 84)
    print(f"Saved Ground Truth JSON      : {ground_truth_out}")
    print(f"Saved Label Studio Preview   : {ls_preview_out} ({len(ls_tasks)} tasks)")
    print("=" * 84)

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert MC-OCR CSV annotations to normalized ground_truth.json and Label Studio preview."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "annotations" / "mcocr_train_df.csv",
        help="Path to MC-OCR training CSV (default: data/annotations/mcocr_train_df.csv).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory containing processed receipt images (default: data/processed).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "annotations" / "ground_truth.json",
        help="Output path for unified ground truth JSON (default: data/annotations/ground_truth.json).",
    )
    parser.add_argument(
        "--preview-output",
        type=Path,
        default=PROJECT_ROOT / "data" / "annotations" / "label_studio_preview.json",
        help="Output path for Label Studio preview JSON (default: data/annotations/label_studio_preview.json).",
    )
    parser.add_argument(
        "--preview-count",
        type=int,
        default=20,
        help="Number of receipts to export in Label Studio preview file (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling Label Studio preview tasks (default: 42).",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    convert_mcocr_dataset(
        csv_path=args.csv_path,
        processed_dir=args.processed_dir,
        ground_truth_out=args.output,
        ls_preview_out=args.preview_output,
        preview_count=args.preview_count,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
