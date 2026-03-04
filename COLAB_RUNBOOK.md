# Colab 무료 환경 실행 가이드

이 문서는 "문서 이미지 전처리 + OCR 성능 개선" 프로젝트를 **Google Colab 무료 플랜** 기준으로 실행하기 위한 최소 절차입니다.

## 1) Colab 런타임 설정
1. Colab 새 노트북 생성
2. `런타임 > 런타임 유형 변경 > 하드웨어 가속기: GPU` 선택
3. 아래 셀부터 순서대로 실행

## 2) 프로젝트 코드 받기
```bash
!git clone <YOUR_REPO_URL>
%cd bigData-project
```

리포지토리가 아직 원격에 없으면, Colab 왼쪽 파일 탭에서 프로젝트 폴더를 업로드해도 됩니다.

## 3) 의존성 설치 (전부 무료 오픈소스)
```bash
!pip install -q -r requirements.txt
```

설치 확인:
```bash
import torch, cv2
print("torch:", torch.__version__)
print("cv2:", cv2.__version__)
print("cuda available:", torch.cuda.is_available())
```

## 4) 데이터 폴더 구조 만들기
```bash
!mkdir -p data/raw data/gt_text data/processed reports/sample_results
```

권장 구조:
- `data/raw`: 원본 문서 이미지(`.png/.jpg`)
- `data/gt_text`: 정답 텍스트(`파일명.txt`)
- `data/processed`: 전처리/복원 이미지 저장

예시:
- `data/raw/doc001.png`
- `data/gt_text/doc001.txt`

## 5) Baseline OCR 실행 (개선 전)
아래는 Colab 셀에서 바로 동작하는 최소 예시입니다.

```python
from pathlib import Path
from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True, lang='korean')
raw_dir = Path("data/raw")
out_path = Path("reports/baseline_ocr.txt")

with out_path.open("w", encoding="utf-8") as f:
    for img in sorted(raw_dir.glob("*")):
        if img.suffix.lower() not in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            continue
        result = ocr.ocr(str(img), cls=True)
        lines = []
        if result and result[0]:
            for r in result[0]:
                lines.append(r[1][0])
        f.write(f"[{img.stem}]\n")
        f.write("\n".join(lines) + "\n\n")

print("saved:", out_path)
```

## 6) OpenCV 전처리 (무료, 빠름)
```python
import cv2
from pathlib import Path

raw_dir = Path("data/raw")
proc_dir = Path("data/processed")
proc_dir.mkdir(parents=True, exist_ok=True)

for img_path in sorted(raw_dir.glob("*")):
    if img_path.suffix.lower() not in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        continue
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    denoise = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)
    blur = cv2.GaussianBlur(denoise, (3, 3), 0)
    th = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    cv2.imwrite(str(proc_dir / f"{img_path.stem}.png"), th)

print("processed images saved to data/processed")
```

## 7) Enhanced OCR 실행 (개선 후)
```python
from pathlib import Path
from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True, lang='korean')
proc_dir = Path("data/processed")
out_path = Path("reports/enhanced_ocr.txt")

with out_path.open("w", encoding="utf-8") as f:
    for img in sorted(proc_dir.glob("*.png")):
        result = ocr.ocr(str(img), cls=True)
        lines = []
        if result and result[0]:
            for r in result[0]:
                lines.append(r[1][0])
        f.write(f"[{img.stem}]\n")
        f.write("\n".join(lines) + "\n\n")

print("saved:", out_path)
```

## 8) CER/WER 평가 (개선 전 vs 개선 후)
```python
from pathlib import Path
from jiwer import wer, cer
import re

gt_dir = Path("data/gt_text")
baseline_file = Path("reports/baseline_ocr.txt")
enhanced_file = Path("reports/enhanced_ocr.txt")

def parse_ocr_output(path: Path):
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"\n(?=\[.+?\]\n)", text.strip())
    out = {}
    for b in blocks:
        lines = b.splitlines()
        if not lines:
            continue
        key = lines[0].strip()[1:-1]
        out[key] = "\n".join(lines[1:]).strip()
    return out

base_map = parse_ocr_output(baseline_file)
enh_map = parse_ocr_output(enhanced_file)

refs, hyps_base, hyps_enh = [], [], []
for gt in sorted(gt_dir.glob("*.txt")):
    key = gt.stem
    refs.append(gt.read_text(encoding="utf-8").strip())
    hyps_base.append(base_map.get(key, ""))
    hyps_enh.append(enh_map.get(key, ""))

ref_all = "\n".join(refs)
base_all = "\n".join(hyps_base)
enh_all = "\n".join(hyps_enh)

print("Baseline WER:", wer(ref_all, base_all))
print("Baseline CER:", cer(ref_all, base_all))
print("Enhanced WER:", wer(ref_all, enh_all))
print("Enhanced CER:", cer(ref_all, enh_all))
```

## 9) U-Net 실험(선택, 딥러닝 핵심)
- 시간 부족하면 OpenCV 개선까지 먼저 제출
- 여유가 있으면 U-Net을 추가해 성능 2차 개선
- 발표 시 "OpenCV 개선 + 딥러닝 추가개선" 2단계 비교를 제시하면 좋음

## 10) 제출 체크리스트
- `requirements.txt`
- 샘플 데이터(익명화된 문서 10~30장)
- 개선 전/후 CER, WER 표
- 대표 결과 이미지 3~5장
- 실행 방법(이 문서)
