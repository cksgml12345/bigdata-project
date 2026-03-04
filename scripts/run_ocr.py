#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from paddleocr import PaddleOCR

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OCR on image folder and save plain text output")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with images")
    parser.add_argument("--output-file", type=Path, required=True, help="Output txt file")
    parser.add_argument("--lang", type=str, default="korean", help="PaddleOCR language code")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    ocr = PaddleOCR(use_angle_cls=True, lang=args.lang)

    images = sorted(
        p for p in args.input_dir.glob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS
    )

    with args.output_file.open("w", encoding="utf-8") as f:
        for img in images:
            result = ocr.ocr(str(img), cls=True)
            lines: list[str] = []
            if result and result[0]:
                for row in result[0]:
                    lines.append(row[1][0])
            f.write(f"[{img.stem}]\n")
            f.write("\n".join(lines) + "\n\n")

    print(f"Saved OCR output: {args.output_file}")
    print(f"Processed images: {len(images)}")


if __name__ == "__main__":
    main()
