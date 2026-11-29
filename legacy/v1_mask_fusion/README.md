# v1: camera-mask fusion (legacy)

초기 버전 코드이며, 참고용으로만 보관합니다. 현재 코드에서 import하지 않습니다.

- `generate_mask.py`: 사전학습 YOLO로 카메라별 샘플 100장을 추론합니다. 소형 객체의 y좌표 분포로 카메라별 공간 마스크(`<camera>_auto_y_mask.pt`)를 만듭니다.
- `train_wavelet_v1.py`: `preprocess_batch`에서 이미지마다 카메라 마스크를 읽어 전역 변수로 넘깁니다.
- `yolo_wavelet_v1.py`: `WaveletFusionBlock`이 그 마스크로 YOLO 특징과 웨이블릿 특징의 비율(0.3–1.0)을 조절합니다. 웨이블릿은 전체 영역에 적용합니다.

학습 로그 기준 v1은 40 epoch에 mAP50-95 0.407을 기록했습니다(12.8 GFLOPs). 이후 상단 영역 제한 + 램프 마스크 방식(v2, 현재 코드)으로 바꿨습니다.

주의: 이 버전의 `train_wavelet_v1.py`는 카메라 ID를 이미지의 상위 폴더 이름에서 찾습니다. 그런데 `prepare_dataset.py`는 이미지를 하나의 폴더에 모으므로, 대부분의 이미지가 기본 마스크(0.5)로 학습됐을 가능성이 있습니다. 또 `yolo_wavelet_v1.py`의 `WaveletYOLOBackbone` 등은 `Conv`/`C2f`를 import하지 않아 단독으로는 실행되지 않습니다.
