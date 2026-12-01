# CCTV-Wavelet-YOLO

**고정 시점 도로 CCTV에서 원거리 소형 객체를 잡기 위한 영역 제한 웨이블릿 YOLO**

고정 CCTV 화면에서는 멀리 있는(=작은) 차량과 보행자가 화면 위쪽에 몰려 있습니다. 이 저장소는 이 위치 사전정보를 이용하는 경량 검출기를 다룹니다. YOLOv8n 계열 네트워크에 P2 검출 헤드를 추가하고, P2·P3 특징맵의 **상단 영역에만** Haar DWT 고주파(에지) 특징을 주입합니다.

> 2026 봄학기 개별연구 "CSC: YOLO보다 빠르고 정확한 객체 인식 방법 설계"의 실험 코드를 정리한 저장소입니다. 논문화를 위한 후속 실험이 진행 중이며, 아래 [한계와 알려진 문제](#한계와-알려진-문제)를 꼭 함께 읽어 주세요.

---

## 방법

<p align="center"><img src="docs/architecture.svg" width="760" alt="architecture"></p>

1. **P2 헤드 추가 (4-scale detection).** P2/4(160×160)부터 P5/32까지 4개 스케일에서 검출합니다.
2. **WTCBlock (영역 제한 웨이블릿 브랜치).** P2·P3 단계에서 동작합니다.
   - 특징맵의 상단 `split_ratio` 비율(기본 0.4)만 잘라 1-level Haar DWT를 적용합니다.
   - 고주파 서브밴드(LH, HL, HH)를 3×3 Conv로 `C` 채널로 압축하고, 2× 업샘플합니다.
   - 위→아래로 1→0이 되는 선형 램프 마스크를 곱합니다. split 아래 영역은 0으로 채웁니다.
3. **Fusion.** 원래 C2f 특징과 웨이블릿 특징을 concat한 뒤 1×1 Conv로 압축합니다.
4. **Scene-adaptive split ratio (선택).** 카메라마다 학습 라벨에서 소형 객체(긴 변 ≤ 40px) 하단 y좌표의 95 퍼센타일을 구해 split ratio로 씁니다. 개별연구 값은 `configs/scene_priors_course.json`(67개 카메라, 0.063–0.715, 중앙값 0.201)에 있습니다. 이 값은 잘못 변환된 720p 라벨에서 계산됐으므로(알려진 문제 8번), 논문 실험은 서버에서 다시 계산한 `configs/scene_priors.json`을 씁니다.

핵심 코드는 [`wavelet_yolo/modules.py`](wavelet_yolo/modules.py)이고, 네트워크 정의는 [`configs/yolov8n-p2-wavelet.yaml`](configs/yolov8n-p2-wavelet.yaml)입니다.

---

## 결과 (개별연구 시점)

**데이터:** AI Hub「교통문제 해결을 위한 CCTV 교통 영상(시내도로)」. 학습 145,410장, 검증 18,155장(225,334 객체), 8 클래스.
**환경:** RTX 3090, PyTorch 2.2.2 + CUDA 12.1, Ultralytics 8.4.70, imgsz 640, 50 epoch.

> ⚠️ 아래 수치는 모두 잘못 변환된 데이터로 학습·평가한 결과입니다. 이미지 약 24%가 다른 카메라 프레임과 짝지어졌고, 720p 이미지 약 10%의 박스가 어긋나 있었습니다(알려진 문제 8번). 기록으로만 남겨 두며 논문 비교에는 쓰지 않습니다.

| 모델 | Params | GFLOPs | P | R | mAP50 | mAP50-95 | GPU FPS | E2E FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 3.01M | 8.1 | 0.665 | 0.529 | 0.563 | 0.385 | **92.5** | **67.7** |
| YOLO11n | 2.58M | 6.3 | 0.682 | 0.528 | 0.568 | 0.391 | 67.0 | 53.0 |
| YOLO-TLP | 1.91M | 9.2 | 0.663 | 0.497 | 0.552 | 0.383 | 61.4 | 49.4 |
| **Proposed** (ratio 0.4) | 2.97M | 12.2 | 0.680 | **0.546** | **0.595** | **0.416** | 64.1 | 51.4 |
| Proposed, "scene-adaptive" run ※ | 2.97M | 12.2 | **0.692** | 0.534 | 0.590 | 0.412 | 65.0 | 52.0 |

FPS는 FP16, batch 1, 검증 이미지 1,000장 기준입니다. GPU FPS는 forward만, E2E는 전처리·forward·NMS를 포함합니다. 원본 로그는 [`results/eval_log_2026-07.txt`](results/eval_log_2026-07.txt), epoch별 학습 곡선은 [`results/runs/`](results/runs)에 있습니다.

※ 이 실행은 실제로는 scene-adaptive가 적용되지 않았습니다(아래 [알려진 문제](#한계와-알려진-문제) 2번).

**클래스별 mAP50-95**

| 모델 | car | small_bus | large_bus | truck | trailer | moto/bike | pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 0.545 | 0.374 | 0.566 | 0.457 | 0.233 | 0.303 | 0.216 |
| YOLO11n | 0.547 | 0.374 | 0.573 | 0.461 | 0.258 | 0.303 | 0.224 |
| YOLO-TLP | 0.575 | 0.289 | 0.578 | 0.469 | 0.194 | 0.316 | 0.256 |
| Proposed | **0.591** | 0.341 | **0.603** | **0.505** | 0.236 | **0.344** | **0.290** |

**객체 크기별 recall** (긴 변 기준 px, IoU ≥ 0.5, class-agnostic, conf 0.25). [`results/pixel_accuracy_data.csv`](results/pixel_accuracy_data.csv)

| 크기(px) | 0–10 | 10–20 | 20–30 | 30–40 | 40–50 | 50–60 | 100+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 0.0 | 21.0 | 48.0 | 60.8 | 68.8 | 71.4 | **82.2** |
| YOLO-TLP | 0.1 | 20.8 | 48.6 | 62.1 | 69.2 | 70.7 | 80.6 |
| Proposed | **1.0** | **27.9** | **54.8** | **66.8** | **73.0** | **73.6** | 81.0 |

<p align="center"><img src="results/figures/pixel_accuracy_plot.png" width="560" alt="recall by size"></p>

요약하면 다음과 같습니다.
- 소형 객체(10–50px)와 보행자에서 개선 폭이 큽니다.
- 대신 FLOPs가 YOLOv8n의 1.5배이고 GPU FPS는 약 31% 낮습니다. "YOLOv8n보다 빠르다"는 주장은 성립하지 않고, 속도 우위는 YOLO-TLP 대비로만 있습니다.

---

## 한계와 알려진 문제

논문으로 발전시키기 전에 아래 문제를 해결하거나 명시해야 합니다.

1. **평가 코드와 학습 코드의 채널 순서가 다릅니다.**
   - 학습 스크립트는 DWT 서브밴드 `(B, C, 3, H, W)`를 그대로 `view(B, 3C, H, W)`했습니다.
   - mAP·FPS 평가 스크립트(`inference.py`)는 먼저 `permute(0, 2, 1, 3, 4)`를 했습니다.
   - 체크포인트가 `__main__.WTCBlock`으로 pickle돼 있어서, 위 표의 Proposed mAP는 학습과 **다른** 채널 순서로 측정됐을 가능성이 큽니다.
   - 그런데도 학습 중 마지막 검증값(mAP50-95 0.4145)과 거의 같습니다. 웨이블릿 브랜치의 기여가 작다는 신호일 수 있습니다.
   - 이 저장소는 학습 순서를 기본으로 씁니다. `scripts/evaluate.py --legacy-channel-order`로 원래 평가 방식도 재현할 수 있습니다.
2. **"scene-adaptive" 학습은 실제로 동작하지 않았습니다.** 원래 코드(Ultralytics 8.4.70)에는 두 가지 문제가 있었습니다.
   - `on_train_batch_start` 콜백에서 `trainer.batch`를 읽었는데, 이 속성은 존재하지 않습니다. 그래서 예외가 났고 ratio가 항상 0.4로 남았습니다.
   - 덮어쓴 `build_dataloader` 메서드는 trainer가 호출하지 않습니다(실제로는 `get_dataloader`를 씁니다). 그래서 카메라별 배치도 만들어지지 않았습니다.
   - 결과적으로 표의 scene-adaptive 실행은 "COCO 가중치 일부 전이 + ratio 0.4 고정"입니다. 이 저장소의 [`wavelet_yolo/scene.py`](wavelet_yolo/scene.py)는 `get_dataloader`/`preprocess_batch`/validator를 후킹하도록 고쳤습니다. CPU에서 합성 데이터로 1 epoch 학습해, 배치마다 해당 카메라의 ratio가 적용되는 것을 확인했습니다. **GPU 전체 재학습은 아직입니다.**
3. **P2 헤드와 웨이블릿의 효과가 분리되지 않았습니다.** Proposed는 P2 헤드와 웨이블릿 브랜치를 함께 추가했습니다. 백본의 C2f 반복 수도 YOLOv8n(1-2-2-1)과 달리 모두 1입니다. 웨이블릿만 뺀 [`configs/yolov8n-p2.yaml`](configs/yolov8n-p2.yaml) ablation이 필요합니다.
4. **학습 조건이 모델마다 다릅니다.**
   - YOLOv8n·YOLO11n은 COCO 사전학습에서 시작했고, Proposed(ratio 0.4)는 scratch 학습입니다.
   - batch는 64와 32가 섞여 있습니다.
   - YOLOv8n은 `epochs=100`으로 시작해 약 50 epoch에서 멈췄습니다. 그래서 LR이 충분히 감쇠되지 않았습니다(마지막 lr 0.0154, 다른 모델은 0.0009). baseline이 불리했을 수 있습니다.
   - 모든 실험이 seed 하나로만 돌았습니다.
5. **Mosaic 증강이 위치 사전정보와 충돌합니다.** mosaic 이미지의 상단 40%는 원본 장면의 원경이 아닙니다. 그래서 위치 prior는 mosaic이 꺼지는 마지막 10 epoch에만 의미가 있습니다. 반대로 mosaic을 아예 끄면(`proposed_scene_adaptive_no_mosaic.csv`, 40 epoch에 중단) mAP50-95가 0.298로 크게 떨어졌습니다.
6. **같은 카메라가 학습과 검증에 모두 들어 있습니다.** AI Hub 기본 Training/Validation 분할은 카메라를 공유합니다. 처음 보는 카메라에 대한 일반화는 아직 검증하지 않았습니다.
7. **연산량 절감이 크지 않습니다.** split 아래쪽은 0으로 채울 뿐입니다. 뒤따르는 concat과 1×1 Conv는 전체 해상도에서 수행되므로 실제 연산 절감은 크지 않습니다.
8. **데이터 변환에 버그가 두 개 있었습니다.** 원래 변환 코드(`dataSetConvertToYolo.py`)에서 발견했습니다. 원본 zip과 라벨 JSON을 전수 조사한 결과는 다음과 같습니다.
   - **이미지를 파일명만으로 찾았습니다.** 라벨의 `file_name`은 `<카메라>/<시각>_S_<프레임>.jpg` 형식입니다. 그런데 시각·프레임이 같은 파일명이 여러 카메라에 겹칩니다(전체 163,905장 중 고유 파일명 124,845개). 파일명만으로 찾으면 마지막에 색인된 카메라의 이미지가 이기므로, **약 39,000장(학습 약 35,400장, 검증 약 3,600장)의 라벨이 다른 카메라 프레임과 짝지어졌습니다.** Training과 Validation 사이에 겹치는 파일명도 4,648개라서, 검증 라벨이 학습 이미지를 가리킨 경우도 있습니다.
   - **모든 이미지를 1920×1080으로 가정했습니다.** JSON에는 이미지 크기가 없습니다. 실제로는 16,050장(학습 15,286, 검증 764)이 1280×720입니다. 같은 카메라 안에서도 해상도가 섞이고, `meta.resolution` 값도 실제와 다른 경우가 있습니다. 이 이미지의 박스는 720p 픽셀 좌표인데 1920×1080으로 정규화해서, 박스가 원래 크기의 2/3로 줄고 왼쪽 위로 밀렸습니다.
   - [`scripts/prepare_dataset.py`](scripts/prepare_dataset.py)는 (split, 카메라, 파일명)으로 이미지를 찾고, JPEG 헤더에서 읽은 실제 크기로 정규화합니다. COCO 평가([`coco_eval.py`](wavelet_yolo/coco_eval.py))와 크기별 recall은 모든 이미지를 1920×1080 기준으로 환산해 크기 구간을 같게 맞춥니다.
   - 그러므로 위 개별연구 결과는 비교 기준으로 쓸 수 없습니다. 논문 실험은 데이터를 다시 변환한 뒤 모두 새로 학습합니다.

---

## 저장소 구조

```
CCTV-Wavelet-YOLO/
├── wavelet_yolo/            # 패키지: import 시 Ultralytics에 커스텀 레이어 등록
│   ├── modules.py           #   WTCBlock, WaveletFusionBlock, split ratio / channel order / ramp 설정
│   ├── scene.py             #   카메라별 배치 샘플러, scene-adaptive trainer / validator
│   ├── dataset_index.py     #   파일명(카메라·날짜·프레임)과 라벨 통계
│   ├── region_mask.py       #   카메라별 2D 영역 마스크를 4번째 채널로 실어 증강과 함께 이동 (Phase 4)
│   └── coco_eval.py         #   COCO 방식 AP_small/medium/large 평가
├── configs/
│   ├── data.yaml            # 클래스 정의 템플릿 (실제 경로는 서버에서 data/data.yaml로 생성)
│   ├── yolov8n-p2-wavelet.yaml  # 제안 모델
│   ├── yolov8n-p2.yaml      # ablation: 웨이블릿 제거
│   ├── scene_priors.json    # 카메라별 split ratio (서버에서 생성 후 커밋)
│   ├── scene_priors_course.json  # 개별연구 값 (잘못된 720p 라벨 기준, 재현용)
│   ├── recipe.yaml          # 모든 모델이 공유하는 학습 레시피 (Phase 0.5에서 확정)
│   ├── sweeps/              # 단계별 학습 설정 (H1~H4, A_ablation, B_region)
│   ├── queues/              # 서버 자동 대기열 (overnight_1~4)
│   └── splits/              # 카메라 hold-out 분할 정의 (서버에서 생성 후 커밋)
├── scripts/
│   ├── setup_server.sh      # GPU 서버 초기 설정 (패키지, 데이터 변환, data.yaml, 분할)
│   ├── run_phase0.sh        # Phase 0 실험 일괄 실행
│   ├── extract_aihub.py     # AI Hub zip 압축 해제 (한글 파일명 처리, 해제 후 삭제)
│   ├── pack_shards.py, push_shards.sh  # 변환된 데이터를 shard로 묶어 이어올리기
│   ├── status_page.py       # 서버 상태 페이지 (휴대폰용)
│   ├── autostop.py          # 유휴 시 인스턴스 자동 정지
│   ├── prepare_dataset.py   # AI Hub JSON → YOLO 라벨 (zip 직접 읽기, 640px 축소 지원)
│   ├── compute_scene_priors.py
│   ├── make_splits.py       # screening subset, 카메라 hold-out, 튜닝용(S-tune) 분할
│   ├── sweep.py             # 학습 설정 격자 탐색 + S-tune 평가 (Phase 0.5)
│   ├── scene_heatmaps.py    # 카메라별 2D 소형 객체 히트맵, 가로 split과 비교
│   ├── pseudo_prior.py      # YOLO 관찰로 만든 카메라별 후보 영역 점검 (E0-7, Phase 2 C1)
│   ├── size_threshold.py    # 크기별 recall로 소형 객체 기준(px) 계산 (E0-8)
│   ├── freeze_recipe.py     # H1·H4 결과로 공통 레시피 자동 확정 (게이트 G0.5)
│   ├── phase1_summary.py    # Phase 1 seed 평균·표준편차 + 게이트 G1
│   ├── region_detect.py     # 후보 영역만 탐지, 속도-정확도 측정 + 게이트 G3 (Phase 3)
│   ├── build_region_masks.py  # YOLO 관찰로 카메라별 소형 객체 영역 마스크 생성 (Phase 4)
│   ├── phase4_summary.py    # Phase 4 요약 + 게이트 G4
│   ├── check_views.py       # 카메라별 날짜 간 화각 변화(PTZ) 점검
│   ├── phase0_probe.py      # 학습된 모델의 웨이블릿 의존도 점검 (재학습 없음)
│   ├── train.py             # baseline / proposed / ablation 학습
│   ├── evaluate.py          # mAP 평가
│   ├── benchmark_fps.py     # FPS 측정
│   ├── size_recall.py       # 크기별 recall
│   └── infer_video.py       # 영상 추론 + FPS 오버레이
├── results/                 # 결과 (개별연구 시점 결과, phase0/ ...)
├── docs/
└── legacy/v1_mask_fusion/   # 초기 버전(카메라별 마스크 텐서 융합), 참고용
```

---

## GPU 서버 설정 (vast.ai 등)

> **브랜치 운영:** `main`은 개별연구 공개본(`v0.1.0-course`)으로 고정합니다. 논문 작업은 `paper` 브랜치에 쌓고, 실험별 `exp/*` 브랜치는 `paper`에서 갈라져 나와 다시 `paper`로 merge합니다. 논문 버전이 완성되면 `paper`를 `main`에 merge하고 `v1.0.0` 태그를 붙입니다.

1. **데이터를 로컬에서 640px로 변환합니다 (권장).** 원본 zip 약 95GB를 그대로 올리는 대신, AI Hub zip에서 바로 읽어 긴 변 640px JPEG(q95)와 YOLO 라벨을 만듭니다. 약 15GB가 되고 16코어 PC에서 20~30분 걸립니다. imgsz 640 학습은 원본을 쓸 때와 같은 픽셀을 봅니다. 서버 CPU의 JPEG 디코딩 부담도 크게 줄어듭니다.
   ```bash
   python scripts/extract_aihub.py "<라벨 zip들>" --dest data/aihub_raw      # 라벨 JSON만 풉니다 (CP949 파일명 처리)
   python scripts/prepare_dataset.py --images "<이미지 zip 폴더>" --labels data/aihub_raw/labels        --out data/yolo640 --max-side 640 --workers 13
   python scripts/pack_shards.py data/yolo640 --out data/shards --shard-mb 500
   ```
   - [AI Hub](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=165)의 "교통문제 해결을 위한 CCTV 교통 영상(시내도로)"에서 `교통안전(Bbox)`의 원천 데이터(이미지 zip 67개, 약 95GB)와 라벨링 데이터(JSON zip 2개)를 Training·Validation 모두 받습니다.
   - 원본 해상도가 필요한 실험(imgsz > 640, 원본 프레임 FPS 측정)은 필요한 부분만 따로 올립니다.
   - AI Hub 이용약관에 따라 데이터는 이 저장소에 포함하지 않습니다.
2. 인스턴스를 만듭니다.
   - **PyTorch (Vast) 템플릿**, RTX 3090, **On-demand** 과금, 디스크 80GB 이상 (원본 zip을 서버에서 풀 경우 170GB 이상)
   - vast.ai는 나중에 디스크를 늘릴 수 없습니다.
   - 카드에 표시된 네트워크 속도와 실제 속도가 크게 다를 수 있습니다. 접속하자마자 업로드 속도부터 확인하고, 너무 느리면 바로 다른 인스턴스로 바꿉니다.
3. 저장소를 받고 데이터를 올린 뒤 설정 스크립트를 실행합니다. `data/data.yaml` 생성(절대경로), scene prior 계산, 분할 생성까지 진행됩니다.
   ```bash
   # 서버
   git clone -b paper https://github.com/leejunseo0202/cctv-wavelet-yolo.git && cd cctv-wavelet-yolo
   # PC: shard를 하나씩 올리고 서버에서 SHA-256 확인 후 풀기 (중단돼도 이어서 진행)
   bash scripts/push_shards.sh data/shards <포트> root@<주소> /workspace/cctv-wavelet-yolo/data
   # 서버
   bash scripts/setup_server.sh
   ```
   - 원본 zip을 서버에서 직접 풀 때는 `python scripts/extract_aihub.py <zips> --dest /workspace/raw --delete` 후 `AIHUB_IMAGES=/workspace/raw/images AIHUB_LABELS=/workspace/raw/labels bash scripts/setup_server.sh`를 실행합니다. 이 경우 `data/images/`는 원본을 가리키는 심볼릭 링크이므로 `/workspace/raw/images`는 지우지 않습니다.
4. 상태 페이지와 자동 정지를 켭니다.
   ```bash
   mkdir -p logs
   nohup python scripts/status_page.py --port 8384 > logs/status_page.log 2>&1 &
   nohup python scripts/autostop.py > logs/autostop.log 2>&1 &
   ```
   - `status_page.py`: 업로드 진행률, GPU·디스크, 실행 중인 실험, 학습 epoch·mAP, 결과표, 최근 로그를 30초마다 갱신합니다. 인스턴스 포털(토큰 인증)을 통해 휴대폰으로 봅니다.
   - `autostop.py`: 실험이 없고 GPU가 30분 이상 놀고 있으며 19~23시(KST) 밖이면 인스턴스를 **정지**합니다(삭제하지 않음). `logs/autostop.off` 파일을 만들면 잠시 끕니다.
5. 이후 다음 규칙을 지킵니다.
   - 학습은 항상 `tmux` 안에서 실행합니다.
   - GPU 하나당 프로세스 하나로 돌립니다(`--device 0`, `--device 1` ...). 멀티 GPU DDP는 새 프로세스를 띄우는데, 이 프로세스가 커스텀 레이어 등록과 웨이블릿 설정을 물려받지 못해서 지원하지 않습니다.

> Ultralytics는 data.yaml의 상대경로를 yaml 파일 위치가 아니라 실행 위치 기준으로 해석합니다. 그래서 `setup_server.sh`가 절대경로로 된 `data/data.yaml`을 생성합니다.

## Phase 0: 사전 점검

재학습 없이 기존 결과의 신뢰성과 2D prior의 잠재력을 확인합니다(약 1시간).

1. 개별연구 체크포인트를 서버의 `weights/`에 올립니다.

   | 파일 | 원본 |
   |---|---|
   | `weights/proposed_ratio0.4.pt` | `checkpoints/wavelet_v3_P5/weights/best.pt` |
   | `weights/proposed_scene_run.pt` | `results/wavelet_v4_scene_based/weights/best.pt` |

2. 실행합니다.
   ```bash
   bash scripts/run_phase0.sh           # E0-1~E0-4, E0-6
   bash scripts/run_phase0.sh --train   # + E0-5 (subset vs 전체 데이터, 1~2일)
   ```

| ID | 스크립트 | 확인하는 것 | 결과 |
|---|---|---|---|
| E0-1, E0-2 | `phase0_probe.py` | 다음 설정으로 바꿨을 때 mAP 변화: 웨이블릿 끄기, legacy 채널 순서, ratio 변경, 전체 영역, scene ratio | `results/phase0/probe.md` |
| E0-3 | `scene_heatmaps.py` | 같은 면적에서 소형 객체를 얼마나 포함하는지: 2D 히트맵 vs 가로 split | `results/phase0/heatmaps/coverage_curve.png` |
| E0-4 | `check_views.py` | 날짜별 화각 변화 (PTZ) | `results/phase0/views.csv` |
| E0-5 | `train.py` | 1/5 subset이 전체 데이터 결과를 대표하는지 | `results/phase0/E0-5_*.csv` |
| E0-6 | `make_splits.py` | 카메라 hold-out 분할과 통계 | `results/phase0/splits.md`, `configs/splits/holdout_cameras.json` |
| E0-7 | `pseudo_prior.py` | hold-out 카메라의 첫 N장을 YOLO로 관찰해 만든 후보 영역이 이후 프레임의 객체를 몇 % 면적으로 담는지 (라벨 없는 prior) | `results/phase0/pseudo_prior/summary.md` |
| E0-8 | `size_threshold.py` | 크기별 recall(4px 구간, 1:1 매칭, 카메라 부트스트랩)로 소형 객체 기준을 계산: YOLOv8n 곡선의 꺾임점 39.4px(35.1–43.3) → 40px 유지 (`configs/small_object.yaml`) | `results/phase0/size_threshold/summary.md` |

`outputs/`(히트맵 오버레이, 화각 비교 시트)에는 데이터셋 이미지가 들어가므로 커밋하지 않습니다.

## Phase 0.5: 공통 학습 레시피 튜닝

모든 모델(baseline, ablation, 제안 모델)이 함께 쓸 학습 설정 하나를 정하는 단계입니다. 결과는 `configs/recipe.yaml`에 고정합니다.

- **튜닝 모델:** YOLOv8n-P2를 기준으로 튜닝합니다. 제안 모델과 구조가 비슷하면서 웨이블릿이 없어서 중립적입니다.
- **선택 기준:** 튜닝 전용 분할 **S-tune**(`data/splits/data_tune.yaml`)의 mAP50-95와 AP_small입니다.
  - S-tune의 검증 세트는 학습 데이터 안에서 카메라별 일부 날짜를 떼어 만듭니다.
  - 공식 Validation과 hold-out test는 최종 보고에만 씁니다.

```bash
python scripts/sweep.py configs/sweeps/H1_epochs.yaml --device 0   # 학습 길이 (80 epoch 곡선)
python scripts/sweep.py configs/sweeps/H2_optim.yaml  --device 0   # 옵티마이저·학습률·batch
python scripts/sweep.py configs/sweeps/H3_aug.yaml    --device 0   # 증강 (mosaic 등)
python scripts/sweep.py configs/sweeps/H4_confirm.yaml --device 0  # H2·H3 결과로 상위 2개 레시피를 자동 선택해 확인
```

이후 단계는 서버 대기열(`configs/queues/overnight_3.txt`, `overnight_4.txt`)로 자동으로 이어집니다.

```bash
python scripts/freeze_recipe.py                                   # 게이트 G0.5 → configs/recipe_final.yaml
python scripts/sweep.py configs/sweeps/A_ablation.yaml --device 0  # Phase 1 ablation (+ phase1_summary.py → G1)
python scripts/pseudo_prior.py --weights runs/sweeps/A_ablation/A1_s0/weights/best.pt --out results/phase2  # Phase 2 C1
python scripts/region_detect.py --v8n runs/sweeps/A_ablation/A0_s0/weights/best.pt     --p2 runs/sweeps/A_ablation/A1_s0/weights/best.pt              # Phase 3 → G3
python scripts/build_region_masks.py --weights runs/sweeps/A_ablation/A1_s0/weights/best.pt
python scripts/sweep.py configs/sweeps/B_region.yaml --device 0    # Phase 4 (+ phase4_summary.py → G4)
```

- 단계마다 결과표가 `results/sweeps/<단계>.md`에 생깁니다. 최적값을 `configs/recipe.yaml`에 옮긴 뒤 다음 단계로 넘어갑니다.
- 끝나면 `v0.2.0` 태그를 붙이고, 이후에는 레시피를 바꾸지 않습니다.
- **중단돼도 괜찮습니다.** 같은 명령을 다시 실행하면 끝난 실행은 건너뛰고, 중단된 실행은 `last.pt`에서 이어서 학습합니다.
- **GPU가 여러 장이면** `--only <run 이름>`으로 실행을 나눠 각 GPU에서 따로 돌립니다.
- `scripts/train.py`는 `--recipe`와 `--set key=value`를 받습니다. 우선순위는 기본값 < 레시피 < 명시한 인자 < `--set`입니다.
- AP_small/medium/large는 [`wavelet_yolo/coco_eval.py`](wavelet_yolo/coco_eval.py)가 pycocotools로 계산합니다. 크기 구간은 원본 1920×1080 픽셀 기준입니다.

## 사용법

모든 명령은 저장소 루트에서 실행합니다. `--data` 기본값은 `data/data.yaml`입니다.

```bash
# Baseline
python scripts/train.py --model yolov8n.pt --name yolov8n --batch 64
python scripts/train.py --model yolo11n.pt --name yolo11n --batch 64

# 제안 모델 (ratio 0.4 고정, 표의 Proposed와 같은 설정)
python scripts/train.py --model configs/yolov8n-p2-wavelet.yaml --name proposed

# Ablation: 웨이블릿 제거 / 웨이블릿 전체 영역(split·램프 없음)
python scripts/train.py --model configs/yolov8n-p2.yaml --name p2_only
python scripts/train.py --model configs/yolov8n-p2-wavelet.yaml --name wtc_full --split-ratio 1.0 --no-ramp

# 카메라별 2D 영역 마스크 (Phase 4, 마스크는 build_region_masks.py로 생성)
python scripts/train.py --model configs/yolov8n-p2-wavelet.yaml --name region_hard     --region-masks results/phase4/masks_hard.npz

# Scene-adaptive
python scripts/train.py --model configs/yolov8n-p2-wavelet.yaml --name proposed_scene \
    --scene-priors configs/scene_priors.json --no-mosaic

# 평가
python scripts/evaluate.py --weights runs/proposed/weights/best.pt runs/yolov8n/weights/best.pt
python scripts/evaluate.py --weights runs/proposed/weights/best.pt --legacy-channel-order   # 원래 평가 방식
python scripts/evaluate.py --weights runs/proposed/weights/best.pt --disable-wavelet        # 웨이블릿 끄고 평가
python scripts/benchmark_fps.py --weights runs/proposed/weights/best.pt --source data/images/val
python scripts/size_recall.py --weights yolov8n=runs/yolov8n/weights/best.pt proposed=runs/proposed/weights/best.pt
```

개별연구 때 학습한 체크포인트(`__main__.WTCBlock`으로 저장됨)도 `import wavelet_yolo`만 하면 그대로 불러올 수 있습니다.

비교 모델 YOLO-TLP는 공개 구현을 그대로 사용했으며, 이 저장소에는 포함하지 않았습니다.

---

## 논문화 로드맵

- [ ] 원래 체크포인트를 채널 순서 두 가지(train / legacy)로 재평가해 웨이블릿 브랜치의 기여도 확인
- [ ] Ablation: YOLOv8n → +P2 → +웨이블릿(전체 영역) → +상단 제한·램프 → +scene-adaptive
- [ ] 동일 조건(사전학습 여부, batch, epoch, LR 스케줄)으로 baseline 재학습, seed 3개 이상의 평균±표준편차
- [ ] 카메라 단위 hold-out 분할로 미지 카메라 일반화 평가, 외부 데이터셋(예: UA-DETRAC) 추가
- [ ] Mosaic과 위치 prior의 충돌 해결 (scene-aware mosaic 등)
- [ ] 실제로 연산을 줄이는 구조(하단 영역 skip)로 속도 개선
- [ ] COCO 기준 AP_small / AP_medium 보고

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- [pytorch_wavelets](https://github.com/fbcotter/pytorch_wavelets)
- AI Hub「교통문제 해결을 위한 CCTV 교통 영상(시내도로)」 데이터셋

## License

Ultralytics(AGPL-3.0)에 의존하므로, 공개 시 AGPL-3.0 라이선스를 권장합니다. (라이선스 파일 미정)
