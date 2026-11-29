import os
import glob
import cv2
import numpy as np
import torch
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO

def generate_mask_for_single_camera(camera_id, img_paths, model, size_thresh_px=40, conf_thresh=0.25, imgsz=640, save_dir="masks"):
    sizes = []
    y_coords = []
    
    if len(img_paths) > 100:
        sample_paths = random.sample(img_paths, 100)
    else:
        sample_paths = img_paths
        
    for img_path in sample_paths:
        img = cv2.imread(img_path)
        if img is None: continue
            
        h_orig, w_orig = img.shape[:2]
        results = model(img, imgsz=imgsz, conf=conf_thresh, verbose=False)
        
        for box in results[0].boxes:
            cx, cy, w, h = box.xywh[0].cpu().numpy()
            
            w_norm = (w / w_orig) * imgsz
            h_norm = (h / h_orig) * imgsz
            cy_norm = (cy / h_orig) * imgsz
            
            area_px = w_norm * h_norm
            pixel_length = np.sqrt(area_px)
            
            sizes.append(pixel_length)
            y_coords.append(cy_norm)

    sizes = np.array(sizes)
    y_coords = np.array(y_coords)
    
    if len(sizes) < 10:
        y_thresh = imgsz / 2
    else:
        target_mask = (sizes >= size_thresh_px - 8) & (sizes <= size_thresh_px + 8)
        if np.any(target_mask):
            y_thresh = np.mean(y_coords[target_mask])
        else:
            y_thresh = imgsz / 2 

    y_indices = np.arange(imgsz).reshape(imgsz, 1)
    gradient = (y_thresh - y_indices) / y_thresh
    gradient_clipped = np.clip(gradient, 0.0, 1.0).astype(np.float32)
    final_mask_2d = np.tile(gradient_clipped, (1, imgsz))

    os.makedirs(save_dir, exist_ok=True)
    pt_save_path = os.path.join(save_dir, f"{camera_id}_auto_y_mask.pt")
    torch.save(torch.from_numpy(final_mask_2d), pt_save_path)
    
    # 시각화: 스포트라이트 명암 오버레이 적용
    bg_img = cv2.imread(sample_paths[0])
    bg_img_rgb = cv2.cvtColor(bg_img, cv2.COLOR_BGR2RGB)
    bg_img_resized = cv2.resize(bg_img_rgb, (imgsz, imgsz))

    plt.figure(figsize=(18, 6))
    
    # [패널 1] 원본 이미지
    plt.subplot(1, 3, 1)
    plt.imshow(bg_img_resized)
    plt.title(f"Original CCTV View ({camera_id})", fontsize=14)
    plt.axis('off')
    
    # [패널 2] 순수 생성 마스크 (흑백 그라디언트)
    plt.subplot(1, 3, 2)
    plt.imshow(final_mask_2d, cmap='gray', vmin=0, vmax=1)
    plt.axhline(y=y_thresh, color='red', linestyle='--', linewidth=2, label=f'Threshold Y={y_thresh:.0f}')
    plt.title(f"Wavelet Weight Mask (< {size_thresh_px}px)", fontsize=14)
    plt.legend(loc='lower left')
    plt.axis('off')
    
    # [패널 3] 명암 포커스 뷰
    mask_3d = np.expand_dims(final_mask_2d, axis=-1)
    focused_img = (bg_img_resized * mask_3d).astype(np.uint8)

    plt.subplot(1, 3, 3)
    plt.imshow(focused_img)
    plt.axhline(y=y_thresh, color='red', linestyle='--', linewidth=1.5, alpha=0.8)
    plt.title("Focused Attention View", fontsize=14)
    plt.axis('off')
    
    plt.tight_layout()
    vis_save_path = os.path.join(save_dir, f"{camera_id}_mask_overlay.png")
    plt.savefig(vis_save_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    return True

def process_all_cameras(dataset_root, model_path, size_thresh_px=40, save_dir="masks"):
    print(f"▶️ 시점별 마스크 생성 파이프라인 시작 (타겟: {size_thresh_px}px 이하)")
    model = YOLO(model_path)
    camera_folders = glob.glob(os.path.join(dataset_root, "*", "*"))
    
    success_count = 0
    for folder in camera_folders:
        if not os.path.isdir(folder): continue
        camera_id = os.path.basename(folder)
        img_paths = glob.glob(os.path.join(folder, "*.jpg"))
        
        if not img_paths: continue
        print(f"🔄 처리 중: [{camera_id}] ...")
        
        generate_mask_for_single_camera(
            camera_id=camera_id,
            img_paths=img_paths,
            model=model,
            size_thresh_px=size_thresh_px,
            save_dir=save_dir
        )
        success_count += 1
        
    print(f"\n 총 {success_count}개 카메라 마스크 및 명암 오버레이 이미지가 생성되었습니다!")

if __name__ == "__main__":
    DATASET_ROOTS = [
        "/workspace/wavelet/data/교통문제 해결을 위한 CCTV 교통 영상(시내도로)/Training/교통안전(Bbox)",
        "/workspace/wavelet/data/교통문제 해결을 위한 CCTV 교통 영상(시내도로)/Validation/교통안전(Bbox)" 
    ]
    
    BEST_MODEL = "/workspace/wavelet/checkpoints/baseline_yolov8n-3/weights/best.pt"
    SAVE_DIRECTORY = "/workspace/wavelet/src/masks"
    TARGET_SIZE_THRESHOLD = 40
    
    # 두 폴더를 연속으로 돌면서 마스크를 생성 (이미 생성된 카메라 마스크는 덮어쓰기 됨)
    for root_dir in DATASET_ROOTS:
        if os.path.exists(root_dir):
            print(f"\n📁 폴더 스캔 시작: {root_dir}")
            process_all_cameras(
                dataset_root=root_dir,
                model_path=BEST_MODEL,
                size_thresh_px=TARGET_SIZE_THRESHOLD,
                save_dir=SAVE_DIRECTORY
            )
        else:
            print(f"❌ 폴더를 찾을 수 없습니다: {root_dir}")