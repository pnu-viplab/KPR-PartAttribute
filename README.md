# KPR-PartAttribute

Keypoint-based Person Re-Identification baseline (KPR)에 part-level semantic attribute embedding을 추가한 확장 모델 코드.  
각 이미지에서 CLIP을 사용하여 신체 부위 단위의 appearance attribute를 추출하고, 이를 KPR feature pipeline에 결합하여 Re-ID 성능을 향상.

---

## Overview

- Baseline: KPR (Keypoint Promptable Re-ID)
- Contribution: 이미지에서 추출한 part-level semantic attribute vector를 feature stage에 주입
- Attribute Extraction: CLIP text/image encoder 기반
- Goal: viewpoint 변화 및 occlusion 상황에서도 identity-consistent part 특징 강화

---

## Key Components

| File | Description |
|------|-------------|
| `clip_feature.py` | 이미지별 part-level attribute를 CLIP으로 추출하고, vector embedding 형태로 저장 |
| `torchreid/models/kpr.py` | KPR baseline model |
| `torchreid/models/promptable_*.py` | Prompt-aware / part-aware transformer backbone variants |
| `torchreid/losses/GiLt_loss.py` | Part feature alignment & consistency loss |
| `torchreid/data/*` | Dataset / dataloader 관련 코드 |

---

## Pipeline Summary

1. 각 keypoint 주변 region → CLIP image encoder
2. 신체 부위 속성 attribute → CLIP text encoder
3. Image-Text alignment → attribute embedding 생성
4. 생성된 attribute embedding을 KPR feature representation에 주입


---

## Environment

- Python 3.10
- PyTorch 1.13.0 + CUDA 11.7
- torchvision 0.14.0
- timm 1.0.15
- torchreid 1.2.3
- CLIP (OpenAI)