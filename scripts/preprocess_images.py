#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple OpenCV preprocessing for document OCR")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with raw images")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for processed images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in args.input_dir.glob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS
    )

    count = 0
    for img_path in images:
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        denoise = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        blur = cv2.GaussianBlur(denoise, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
        )

        out_path = args.output_dir / f"{img_path.stem}.png"
        cv2.imwrite(str(out_path), binary)
        count += 1

    print(f"Processed images: {count}")
    print(f"Saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
