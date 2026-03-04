# bigData-project

대학교 딥러닝 실무 텀프로젝트:
문서 이미지 전처리를 통해 OCR 인식 성능(CER/WER) 개선.

## 무료 구성 (권장)
- Google Colab Free
- PaddleOCR (무료/오픈소스)
- OpenCV (무료/오픈소스)
- PyTorch (무료/오픈소스)
- jiwer, python-Levenshtein (무료/오픈소스)

## 폴더 구조
- `data/raw`: 원본 문서 이미지
- `data/gt_text`: 정답 텍스트 (`파일명.txt`)
- `data/processed`: OpenCV 전처리 이미지
- `data/processed_unet`: U-Net 추론 이미지(선택)
- `reports`: OCR/평가 결과
- `scripts`: 실행 스크립트

## 빠른 실행 (OpenCV 기본 파이프라인)
```bash
pip install -r requirements.txt
bash scripts/run_pipeline.sh
```

생성 결과:
- `reports/baseline_ocr.txt`
- `reports/enhanced_ocr.txt`
- `reports/metrics_summary.csv`
- `reports/metrics_summary.md`

## 수동 실행
```bash
python scripts/run_ocr.py --input-dir data/raw --output-file reports/baseline_ocr.txt
python scripts/preprocess_images.py --input-dir data/raw --output-dir data/processed
python scripts/run_ocr.py --input-dir data/processed --output-file reports/enhanced_ocr.txt
python scripts/evaluate_ocr.py --gt-dir data/gt_text --baseline-file reports/baseline_ocr.txt --enhanced-file reports/enhanced_ocr.txt
```

## U-Net 선택 실험 (추가 개선용)
학습 데이터는 파일명(stem)이 1:1로 맞는 짝이 필요합니다.
- 예: `data/raw/doc001.png` <-> `data/processed/doc001.png`

```bash
python scripts/unet_experiment.py train \
  --input-dir data/raw \
  --target-dir data/processed \
  --epochs 5 \
  --weights models/unet_small.pt

python scripts/unet_experiment.py infer \
  --input-dir data/raw \
  --weights models/unet_small.pt \
  --output-dir data/processed_unet

python scripts/run_ocr.py --input-dir data/processed_unet --output-file reports/unet_ocr.txt
```

## 참고
Colab 셀 중심 가이드는 `COLAB_RUNBOOK.md` 참고.

## Colab 단일 노트북
- `notebooks/colab_pipeline.ipynb`를 Colab에서 열고 셀을 위에서부터 순서대로 실행하면 됩니다.
