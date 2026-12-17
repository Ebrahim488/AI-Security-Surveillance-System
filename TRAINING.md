# YOLO11s training notes

The live app uses DirectML. Only training and YOLO11s evaluation need PyTorch with CUDA. Run commands from the project root. Make a separate working copy before retraining. The trainer writes to the same output paths and the evaluation script replaces full_metrics.csv.

## Training environment

Use Python 3.14 x64 with a compatible NVIDIA driver and enough disk space for datasets, CUDA packages and checkpoints. Install the training libraries in a new environment, separate from the app.

```powershell
python -m venv .train
.\.train\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.train\Scripts\python.exe -m pip install ultralytics==8.4.245
.\.train\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Place the [original pretrained YOLO11s weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) at `.cache/full/yolo11s.pt` if missing. Load only trusted checkpoints.

## Data preparation

The [report](full_training_report.md) links the dataset sources and describes the exact evaluation split. Check their terms before using them. The scripts request ranges of the original archives and expect their original sizes and layout. They require an internet connection. Rerun a download if interrupted.

```powershell
python vehicles_data.py
python gun_data.py
python prepare_full.py vehicle weapon
```

The main sets contain 3,840 vehicle images from 60 clips and 5,149 weapon images from three cameras. Preparation writes YOLO labels, images and a data.yaml with a local path under each task in `.cache/full`. Regenerate the YAML after moving data. The historical weapon run also used 506 training examples from a private supplementary cache. The optional `augment_training.py` expects that cache including the training clips, annotations, frame map and test hashes used by `features.py`. Those inputs are excluded from the ZIP and GitHub. Training on only the main sets will produce different results.

## Train and evaluate

```powershell
.\.train\Scripts\python.exe train_full.py vehicle 12 4
.\.train\Scripts\python.exe train_full.py weapon 12 4
```

The arguments are category, maximum epochs and batch size. The trainer checks CUDA execution and backbone updates, selects the best validation weights and runs the held-out split. Checkpoints are in `.cache/full/runs/<category>/weights/best.pt`. See [vehicle history](results/vehicle.csv) and [weapon history](results/weapon.csv).

The comparable confidence sweeps require prepared test data and the original FP32 ONNX files. Run setup.cmd for the DirectML environment first.

```powershell
foreach ($task in 'vehicle','weapon') {
    .\.gpu\Scripts\python.exe full_metrics.py $task previous
    .\.train\Scripts\python.exe full_metrics.py $task coco_proxy
    .\.train\Scripts\python.exe full_metrics.py $task trained
}
```

See the evaluation report for the limitations of the COCO proxy. These commands do not deploy the checkpoints.
