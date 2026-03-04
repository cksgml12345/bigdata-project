#!/usr/bin/env bash
set -euo pipefail

python scripts/run_ocr.py \
  --input-dir data/raw \
  --output-file reports/baseline_ocr.txt

python scripts/preprocess_images.py \
  --input-dir data/raw \
  --output-dir data/processed

python scripts/run_ocr.py \
  --input-dir data/processed \
  --output-file reports/enhanced_ocr.txt

python scripts/evaluate_ocr.py \
  --gt-dir data/gt_text \
  --baseline-file reports/baseline_ocr.txt \
  --enhanced-file reports/enhanced_ocr.txt
