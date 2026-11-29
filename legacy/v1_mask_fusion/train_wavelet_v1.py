import sys
import os
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

# 1. 경로 강제 지정
sys.path.append(os.getcwd())

# 2. 커스텀 블록 및 전역 마스크 변수 임포트
from src.models import yolo_wavelet
from src.models.yolo_wavelet import WTCBlock, WaveletFusionBlock

# 🌟 3. 핵심: Ultralytics 내부 파서에 우리 블록을 강제로 인식시킵니다.
import ultralytics.nn.tasks as tasks
tasks.WTCBlock = WTCBlock
tasks.WaveletFusionBlock = WaveletFusionBlock

# 4. 마개조 트레이너
class WaveletTrainer(DetectionTrainer):
    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        masks = []
        for img_path in batch['im_file']:
            camera_id = os.path.basename(os.path.dirname(img_path))
            mask_path = f"/workspace/wavelet/src/masks/{camera_id}_auto_y_mask.pt"
            
            if os.path.exists(mask_path):
                # 안전한 로드를 위해 weights_only=False 적용
                mask = torch.load(mask_path, map_location=self.device, weights_only=False)
            else:
                mask = torch.full((640, 640), 0.5, dtype=torch.float32, device=self.device)
                
            masks.append(mask)
        
        mask_tensor = torch.stack(masks).unsqueeze(1)
        batch['wavelet_mask'] = mask_tensor
        
        # 🌟 글로벌 변수에 마스크 텐서를 주사! (FusionBlock에서 꺼내 씁니다)
        yolo_wavelet.GLOBAL_WAVELET_MASK = mask_tensor
        return batch

def train_wavelet_model():
    yaml_path = "/workspace/wavelet/src/models/yolo_wavelet.yaml"
    best_weight_path = "/workspace/wavelet/checkpoints/baseline_yolov8n-3/weights/best.pt"
    data_yaml = "/workspace/wavelet/data/data.yaml"

    print("🚀 [Wavelet] 커스텀 웨이블릿 아키텍처 파인튜닝을 시작합니다.")

    # 1. YAML 파일로 모델 구조 생성 (에러 없이 WTCBlock이 조립됩니다!)
    model = YOLO(yaml_path)

    # 2. 기존 베이스라인 모델 가중치 이식 (이름이 일치하는 레이어만 자동 복사됨)
    model.load(best_weight_path)

    # 3. 마스크 딜리버리 트레이너 부착
    model.trainer = WaveletTrainer

    # 4. 훈련 시작
    model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=32,
        workers=8,
        project="/workspace/wavelet/checkpoints",
        name="wavelet_finetune",
        device=0,
        verbose=True
    )

if __name__ == '__main__':
    train_wavelet_model()