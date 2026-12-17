# Sentinel | CCTV detection evaluation

Two independent YOLO11s models were fine-tuned on the RTX 4060 Laptop GPU using PyTorch 2.11.0 + CUDA 12.8. Each started from [COCO weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt). Both runs updated the backbone and head with 9,428,163 trainable parameters. Only the fixed DFL projection stayed frozen. Training used 640 px, batch 4, AdamW, initial LR 0.001, mixed precision, seed 417, up to 12 epochs and early stopping patience 5. The validation set selected best.pt for each test.

## Held-out results

All metrics are percentages. Precision, recall and F1 use the indicated confidence and IoU 0.50. AP integrates across confidence scores. A dash means there were no predictions. The same single-class evaluator in full_metrics.py compares the previous FP32 ONNX detectors, the pretrained YOLO11s proxy and each fine-tuned checkpoint. COCO covers cars, motorcycles, buses and trucks. Its weapon proxy covers only knives, so use the previous detector for a meaningful weapons comparison.

| Task | Model | Cutoff | TP | FP | FN | Precision | Recall | F1 | AP50 | AP50–95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vehicle | coco_proxy | 25% | 3245 | 3107 | 2323 | 51.086 | 58.279 | 54.446 | 53.841 | 36.867 |
| vehicle | coco_proxy | 70% | 2210 | 318 | 3358 | 87.421 | 39.691 | 54.595 | 53.841 | 36.867 |
| vehicle | previous | 25% | 2086 | 588 | 3482 | 78.010 | 37.464 | 50.619 | 45.461 | 19.601 |
| vehicle | previous | 70% | 269 | 0 | 5299 | 100.000 | 4.831 | 9.217 | 45.461 | 19.601 |
| vehicle | trained | 25% | 3517 | 1666 | 2051 | 67.856 | 63.165 | 65.426 | 65.236 | 43.756 |
| vehicle | trained | 70% | 2170 | 55 | 3398 | 97.528 | 38.973 | 55.691 | 65.236 | 43.756 |
| weapon | coco_proxy | 35% | 0 | 0 | 1686 | — | 0.000 | 0.000 | 0.026 | 0.005 |
| weapon | coco_proxy | 85% | 0 | 0 | 1686 | — | 0.000 | 0.000 | 0.026 | 0.005 |
| weapon | previous | 35% | 5 | 126 | 1681 | 3.817 | 0.297 | 0.550 | 0.514 | 0.252 |
| weapon | previous | 85% | 2 | 4 | 1684 | 33.333 | 0.119 | 0.236 | 0.514 | 0.252 |
| weapon | trained | 35% | 23 | 38 | 1663 | 37.705 | 1.364 | 2.633 | 2.583 | 0.925 |
| weapon | trained | 85% | 0 | 0 | 1686 | — | 0.000 | 0.000 | 2.583 | 0.925 |

## Camera and clip splits

- [UA-DETRAC](https://huggingface.co/datasets/abhineet123/ua_detrac) sample of 64 frames per clip from 60 clips. The 44/8/8 clip split gave 2,816 training, 512 validation and 512 test images. Test annotations cover 5,568 vehicle instances.
- [US real-time gun detection in CCTV](https://huggingface.co/datasets/jsalazar/US-Real-time-gun-detection-in-CCTV-An-open-problem-dataset) at 2 fps. Handguns, short rifles and knives share one label. Cam7 supplied 3,511 training frames plus 335 supplementary Roboflow images and 171 [CCTV-Gun](https://github.com/srikarym/CCTV-Gun) training frames for 4,017 total. Cam1 supplied 607 validation frames. Cam5 supplied 1,031 test frames with 1,686 instances.

## Deployment limits

These are per-image detections before tracking. Consecutive video frames may show the same object. The results cannot establish an alert rate per hour or guarantee accuracy on other cameras. The live application retains its original DirectML models and requires five consecutive hits at 90% for military uniforms, 85% for weapons and 70% for vehicles.

On the separate uniform audit, increasing confidence from 25% to 90% cut false detections from 42 to 5 and reduced recall from 89.05% to 62.82%. The webcam check produced no confirmed detections in 604 frames. That short negative test cannot measure recall. No uniform fine-tuning was performed.
