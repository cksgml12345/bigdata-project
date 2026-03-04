#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from jiwer import cer, wer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare baseline/enhanced OCR with GT text")
    parser.add_argument("--gt-dir", type=Path, required=True, help="Directory with ground-truth .txt files")
    parser.add_argument("--baseline-file", type=Path, required=True, help="Baseline OCR txt output")
    parser.add_argument("--enhanced-file", type=Path, required=True, help="Enhanced OCR txt output")
    parser.add_argument("--metrics-csv", type=Path, default=Path("reports/metrics_summary.csv"))
    parser.add_argument("--metrics-md", type=Path, default=Path("reports/metrics_summary.md"))
    return parser.parse_args()


def parse_ocr_output(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return {}

    blocks = re.split(r"\n(?=\[.+?\]\n)", text)
    out: dict[str, str] = {}
    for block in blocks:
        lines = block.splitlines()
        if not lines:
            continue
        key = lines[0].strip()[1:-1]
        out[key] = "\n".join(lines[1:]).strip()
    return out


def main() -> None:
    args = parse_args()

    base_map = parse_ocr_output(args.baseline_file)
    enh_map = parse_ocr_output(args.enhanced_file)

    refs: list[str] = []
    hyps_base: list[str] = []
    hyps_enh: list[str] = []

    for gt in sorted(args.gt_dir.glob("*.txt")):
        key = gt.stem
        refs.append(gt.read_text(encoding="utf-8").strip())
        hyps_base.append(base_map.get(key, ""))
        hyps_enh.append(enh_map.get(key, ""))

    ref_all = "\n".join(refs)
    base_all = "\n".join(hyps_base)
    enh_all = "\n".join(hyps_enh)

    baseline_wer = wer(ref_all, base_all)
    baseline_cer = cer(ref_all, base_all)
    enhanced_wer = wer(ref_all, enh_all)
    enhanced_cer = cer(ref_all, enh_all)

    print(f"Samples: {len(refs)}")
    print(f"Baseline WER: {baseline_wer:.6f}")
    print(f"Baseline CER: {baseline_cer:.6f}")
    print(f"Enhanced WER: {enhanced_wer:.6f}")
    print(f"Enhanced CER: {enhanced_cer:.6f}")

    args.metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "wer", "cer"])
        writer.writerow(["baseline", f"{baseline_wer:.6f}", f"{baseline_cer:.6f}"])
        writer.writerow(["enhanced", f"{enhanced_wer:.6f}", f"{enhanced_cer:.6f}"])

    improvement_wer = baseline_wer - enhanced_wer
    improvement_cer = baseline_cer - enhanced_cer

    md = [
        "# OCR Metrics Summary",
        "",
        f"- Samples: {len(refs)}",
        "",
        "| Model | WER | CER |",
        "|---|---:|---:|",
        f"| Baseline | {baseline_wer:.6f} | {baseline_cer:.6f} |",
        f"| Enhanced | {enhanced_wer:.6f} | {enhanced_cer:.6f} |",
        f"| Improvement (Baseline-Enhanced) | {improvement_wer:.6f} | {improvement_cer:.6f} |",
    ]
    args.metrics_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"Saved: {args.metrics_csv}")
    print(f"Saved: {args.metrics_md}")


if __name__ == "__main__":
    main()
