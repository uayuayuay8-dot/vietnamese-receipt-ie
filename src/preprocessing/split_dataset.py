"""Deterministic 80/20 train-validation split for `ground_truth.json`."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import random
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELS = ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")


def _summarize_subset(
    receipts: list[dict[str, Any]], split_name: str
) -> dict[str, Any]:
    counts: Counter[str] = Counter({lbl: 0 for lbl in LABELS})
    for rec in receipts:
        for ann in rec.get("annotations", []):
            lbl = ann.get("label")
            if lbl in counts:
                counts[lbl] += 1

    ordered = {lbl: int(counts[lbl]) for lbl in LABELS}
    return {
        "split": split_name,
        "valid_annotated_receipts": len(receipts),
        "total_annotations": sum(ordered.values()),
        "label_counts": ordered,
    }


def split_ground_truth(
    ground_truth_path: Path,
    train_out: Path,
    val_out: Path,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split `ground_truth.json` into stratified 80% train and 20% val JSON files."""
    if not ground_truth_path.is_file():
        raise FileNotFoundError(f"Ground truth file not found: {ground_truth_path}")

    payload = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    receipts: list[dict[str, Any]] = list(payload.get("receipts", []))
    if not receipts:
        raise ValueError("No receipts found inside ground_truth.json.")

    # Group by label-presence signature so rare missing-field cases are balanced across splits
    buckets: dict[tuple[bool, ...], list[dict[str, Any]]] = {}
    for rec in sorted(receipts, key=lambda r: r["img_id"]):
        present = {ann["label"] for ann in rec.get("annotations", [])}
        sig = tuple(lbl in present for lbl in LABELS)
        buckets.setdefault(sig, []).append(rec)

    rng = random.Random(seed)
    train_receipts: list[dict[str, Any]] = []
    val_receipts: list[dict[str, Any]] = []

    for sig in sorted(buckets.keys()):
        group = list(buckets[sig])
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * (1.0 - train_ratio)))) if len(group) >= 5 else int(round(len(group) * (1.0 - train_ratio)))
        val_receipts.extend(group[:n_val])
        train_receipts.extend(group[n_val:])

    # Adjust exact 80/20 count if bucket rounding drifted by 1-2 items
    target_train = int(round(len(receipts) * train_ratio))
    rng.shuffle(train_receipts)
    rng.shuffle(val_receipts)
    while len(train_receipts) > target_train and val_receipts is not None:
        val_receipts.append(train_receipts.pop())
    while len(train_receipts) < target_train and val_receipts:
        train_receipts.append(val_receipts.pop())

    train_receipts.sort(key=lambda r: r["img_id"])
    val_receipts.sort(key=lambda r: r["img_id"])

    now_iso = datetime.now().isoformat(timespec="seconds")
    base_meta = {
        "dataset": payload.get("dataset", "MC-OCR Vietnamese Retail Receipts"),
        "generated_at": now_iso,
        "seed": seed,
        "bbox_format": payload.get(
            "bbox_format", "normalized [x_min, y_min, x_max, y_max] in [0.0, 1.0]"
        ),
        "category_mapping": payload.get("category_mapping", {}),
    }

    train_summary = _summarize_subset(train_receipts, "train")
    val_summary = _summarize_subset(val_receipts, "val")

    train_payload = {
        **base_meta,
        "split": "train",
        "summary": train_summary,
        "receipts": train_receipts,
    }
    val_payload = {
        **base_meta,
        "split": "val",
        "summary": val_summary,
        "receipts": val_receipts,
    }

    train_out.parent.mkdir(parents=True, exist_ok=True)
    val_out.parent.mkdir(parents=True, exist_ok=True)
    train_out.write_text(
        json.dumps(train_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    val_out.write_text(
        json.dumps(val_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"[Split Complete] Total={len(receipts)} -> "
        f"Train={len(train_receipts)} ({len(train_receipts)/len(receipts)*100:.1f}%) | "
        f"Val={len(val_receipts)} ({len(val_receipts)/len(receipts)*100:.1f}%)"
    )
    print(f"  Train labels : {train_summary['label_counts']}")
    print(f"  Val labels   : {val_summary['label_counts']}")
    return train_summary, val_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Split ground_truth.json into 80/20 train & val sets.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "annotations" / "ground_truth.json",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=PROJECT_ROOT / "data" / "annotations" / "train.json",
    )
    parser.add_argument(
        "--val-out",
        type=Path,
        default=PROJECT_ROOT / "data" / "annotations" / "val.json",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_ground_truth(
        ground_truth_path=args.input,
        train_out=args.train_out,
        val_out=args.val_out,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
