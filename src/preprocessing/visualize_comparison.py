"""Visual side-by-side comparison utility for receipt preprocessing inspection.

Randomly samples up to 4 receipt images from `data/raw/` together with their
corresponding processed outputs in `data/processed/`, composes a Before-After
comparison grid, and saves it to `notebooks/preprocessing_sample.png`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

# Ensure `src` package is importable when running the script directly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.image_cleaner import (  # noqa: E402
    ReceiptPreprocessor,
    SUPPORTED_EXTENSIONS,
)


def find_matching_pairs(
    raw_dir: Path, processed_dir: Path
) -> list[tuple[Path, Path]]:
    """Match raw images in `raw_dir` with their processed counterparts in `processed_dir`."""
    if not raw_dir.exists() or not processed_dir.exists():
        return []

    processed_by_rel: dict[str, Path] = {}
    processed_by_stem: dict[str, Path] = {}
    for proc_file in sorted(processed_dir.rglob("*")):
        if proc_file.is_file() and proc_file.suffix.lower() in SUPPORTED_EXTENSIONS:
            rel = proc_file.relative_to(processed_dir).as_posix()
            stem_key = proc_file.relative_to(processed_dir).with_suffix("").as_posix()
            processed_by_rel[rel] = proc_file
            processed_by_stem.setdefault(stem_key, proc_file)

    pairs: list[tuple[Path, Path]] = []
    for raw_file in sorted(raw_dir.rglob("*")):
        if not raw_file.is_file() or raw_file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = raw_file.relative_to(raw_dir).as_posix()
        stem_key = raw_file.relative_to(raw_dir).with_suffix("").as_posix()
        proc_match = processed_by_rel.get(rel) or processed_by_stem.get(stem_key)
        if proc_match is not None:
            pairs.append((raw_file, proc_match))

    return pairs


def _load_rgb_for_display(path: Path, target_height: int) -> tuple[Image.Image, tuple[int, int]]:
    """Load an image with EXIF orientation applied and resize proportionally to `target_height`."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        orig_size = img.size  # (W, H)
        rgb = img.convert("RGB")
        scale = target_height / max(1, rgb.height)
        new_w = max(1, int(round(rgb.width * scale)))
        resized = rgb.resize((new_w, target_height), Image.Resampling.LANCZOS)
        return resized, orig_size


def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _render_pair_card(
    raw_path: Path,
    proc_path: Path,
    sample_idx: int,
    target_img_height: int = 760,
) -> Image.Image:
    """Create a single side-by-side 'Before | After' comparison card."""
    raw_vis, raw_orig = _load_rgb_for_display(raw_path, target_img_height)
    proc_vis, proc_orig = _load_rgb_for_display(proc_path, target_img_height)

    pad = 20
    col_gap = 20
    header_h = 46
    sub_h = 34

    card_w = pad * 2 + raw_vis.width + col_gap + proc_vis.width
    card_h = pad * 2 + header_h + sub_h + target_img_height

    card = Image.new("RGB", (card_w, card_h), color=(248, 250, 252))
    draw = ImageDraw.Draw(card)

    title_font = _get_font(18, bold=True)
    label_font = _get_font(15, bold=True)
    meta_font = _get_font(13, bold=False)

    # Outer card border & top bar
    draw.rectangle(
        [0, 0, card_w - 1, header_h],
        fill=(30, 41, 59),
    )
    draw.rectangle(
        [0, 0, card_w - 1, card_h - 1],
        outline=(203, 213, 225),
        width=2,
    )

    display_name = raw_path.name
    if len(display_name) > 48:
        display_name = display_name[:45] + "..."
    draw.text(
        (pad, 12),
        f"#{sample_idx}  {display_name}",
        fill=(248, 250, 252),
        font=title_font,
    )

    y_label = header_h + 10
    y_img = header_h + sub_h + 6
    x_raw = pad
    x_proc = pad + raw_vis.width + col_gap

    # Before & After column captions
    draw.text(
        (x_raw, y_label),
        f"BEFORE (Raw: {raw_orig[0]}x{raw_orig[1]})",
        fill=(180, 83, 9),
        font=label_font,
    )
    draw.text(
        (x_proc, y_label),
        f"AFTER (Processed: {proc_orig[0]}x{proc_orig[1]})",
        fill=(21, 128, 61),
        font=label_font,
    )

    # Paste images with subtle 1px border
    card.paste(raw_vis, (x_raw, y_img))
    draw.rectangle(
        [x_raw - 1, y_img - 1, x_raw + raw_vis.width, y_img + raw_vis.height],
        outline=(203, 213, 225),
        width=1,
    )

    card.paste(proc_vis, (x_proc, y_img))
    draw.rectangle(
        [x_proc - 1, y_img - 1, x_proc + proc_vis.width, y_img + proc_vis.height],
        outline=(134, 239, 172),
        width=2,
    )

    # Divider line between Before and After
    div_x = x_raw + raw_vis.width + col_gap // 2
    draw.line(
        [(div_x, y_label), (div_x, y_img + target_img_height)],
        fill=(226, 232, 240),
        width=2,
    )
    _ = meta_font
    return card


def create_comparison_grid(
    raw_dir: str | Path,
    processed_dir: str | Path,
    output_path: str | Path,
    max_samples: int = 4,
    seed: int | None = None,
    auto_process_missing: bool = False,
    target_img_height: int = 760,
) -> Path:
    """Sample up to `max_samples` receipt pairs and save a Before-After grid image."""
    raw_root = Path(raw_dir)
    proc_root = Path(processed_dir)
    out_file = Path(output_path)

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw directory does not exist: {raw_root}")

    if auto_process_missing:
        raw_images = [
            p
            for p in raw_root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if raw_images and not find_matching_pairs(raw_root, proc_root):
            print("[Info] Running ReceiptPreprocessor on raw images first...")
            ReceiptPreprocessor().process_batch(raw_root, proc_root)

    pairs = find_matching_pairs(raw_root, proc_root)
    if not pairs:
        raise FileNotFoundError(
            f"No matching (raw, processed) image pairs found between '{raw_root}' "
            f"and '{proc_root}'. Place receipt images in '{raw_root}' and run "
            f"`python src/preprocessing/image_cleaner.py` first."
        )

    rng = random.Random(seed)
    k = min(max_samples, len(pairs))
    sampled_pairs = rng.sample(pairs, k=k)

    cards = [
        _render_pair_card(
            raw_path=raw_p,
            proc_path=proc_p,
            sample_idx=idx + 1,
            target_img_height=target_img_height,
        )
        for idx, (raw_p, proc_p) in enumerate(sampled_pairs)
    ]

    cols = 2 if len(cards) >= 2 else 1
    rows = math.ceil(len(cards) / cols)

    outer_margin = 28
    grid_gap = 24
    banner_h = 64

    col_widths = [0] * cols
    row_heights = [0] * rows
    for idx, card in enumerate(cards):
        r, c = divmod(idx, cols)
        col_widths[c] = max(col_widths[c], card.width)
        row_heights[r] = max(row_heights[r], card.height)

    canvas_w = outer_margin * 2 + sum(col_widths) + grid_gap * (cols - 1)
    canvas_h = outer_margin * 2 + banner_h + sum(row_heights) + grid_gap * (rows - 1)

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(241, 245, 249))
    draw = ImageDraw.Draw(canvas)
    banner_font = _get_font(24, bold=True)
    sub_font = _get_font(15, bold=False)

    draw.text(
        (outer_margin, outer_margin),
        "Vietnamese Receipt Preprocessing — Visual Inspection (Before vs. After)",
        fill=(15, 23, 42),
        font=banner_font,
    )
    draw.text(
        (outer_margin, outer_margin + 32),
        f"Sampled {len(cards)} of {len(pairs)} matched receipt(s)  |  "
        f"Raw: {raw_root.name}/  ->  Processed: {proc_root.name}/",
        fill=(71, 85, 105),
        font=sub_font,
    )

    y_cursor = outer_margin + banner_h
    for r in range(rows):
        x_cursor = outer_margin
        for c in range(cols):
            idx = r * cols + c
            if idx < len(cards):
                card = cards[idx]
                x_offset = x_cursor + (col_widths[c] - card.width) // 2
                canvas.paste(card, (x_offset, y_cursor))
            x_cursor += col_widths[c] + grid_gap
        y_cursor += row_heights[r] + grid_gap

    out_file.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_file, format="PNG", optimize=True)
    return out_file


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a Before-After visual comparison PNG from raw & processed receipts."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Path to raw receipt images (default: data/raw).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Path to processed receipt images (default: data/processed).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "notebooks" / "preprocessing_sample.png",
        help="Output comparison PNG path (default: notebooks/preprocessing_sample.png).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=4,
        help="Maximum number of random receipt pairs to visualize (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--auto-process",
        action="store_true",
        help="Automatically run ReceiptPreprocessor if processed pairs do not exist yet.",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    try:
        saved_path = create_comparison_grid(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            output_path=args.output,
            max_samples=args.max_samples,
            seed=args.seed,
            auto_process_missing=args.auto_process,
        )
        print(f"[Done] Comparison image saved to: {saved_path.resolve()}")
    except FileNotFoundError as err:
        print(f"[Notice] {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
