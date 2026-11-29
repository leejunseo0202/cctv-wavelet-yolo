# results

개별연구 당시(2026-06~07) 서버에서 나온 결과를 그대로 옮겼습니다.

| 파일 | 원래 실행 이름 | 비고 |
|---|---|---|
| `runs/yolov8n.csv` | `checkpoints/baseline_yolov8n-3` | COCO 사전학습, batch 64, `epochs=100` 설정 중 50 epoch까지 기록 |
| `runs/yolo11n.csv` | `checkpoints/yolo11n` | COCO 사전학습, batch 64 |
| `runs/yolo_tlp.csv` | `checkpoints/yolo_tlp_sota6` | YOLO-TLP 공개 구현, batch 32 |
| `runs/proposed_fixed_ratio.csv` | `checkpoints/wavelet_v3_P5` | **Proposed**, scratch, batch 32, ratio 0.4 |
| `runs/proposed_scene_adaptive.csv` | `results/wavelet_v4_scene_based` | yolov8n.pt 일부 전이, batch 32. scene-adaptive는 실제로 적용되지 않음(README 참고) |
| `runs/proposed_scene_adaptive_no_mosaic.csv` | `results/wavelet_v4_scene_based_safe_aug` | mosaic/scale/translate 끔, 40 epoch에서 중단 |
| `eval_log_2026-07.txt` | — | FPS 측정 + `model.val()` 출력 (README 표의 출처) |
| `pixel_accuracy_data.csv`, `figures/pixel_accuracy_plot.png` | — | `scripts/size_recall.py`와 같은 방식의 크기별 recall |

CSV의 컬럼은 Ultralytics `results.csv` 형식입니다(epoch별 loss, P, R, mAP50, mAP50-95, lr).
