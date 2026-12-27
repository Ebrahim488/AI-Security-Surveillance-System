# Sentinel | AI Security Surveillance System

Sentinel is a local Windows webcam application. It shows bounding boxes, track IDs and confidence scores for three categories. The English interface includes a winged shield and a live readout of video and inference frame rates.

| Display label | Minimum confidence | Consecutive AI samples |
| --- | ---: | ---: |
| Military uniform | 90% | 5 |
| Weapon | 85% | 5 |
| Vehicle | 70% | 5 |

**Review detections manually.** A uniform label describes a visual pattern and cannot establish a person's role. High cutoffs can miss objects. On the held-out CCTV set the separate experimental weapon checkpoint missed every labeled instance at 85%. Neither fine-tuned checkpoint is active in the webcam application. See the [evaluation report](full_training_report.md), [raw metrics](full_metrics.csv) and [confidence sweep](threshold_audit.csv).

## Run on Windows

Use 64-bit Python 3.14 with the Python launcher available as `python`, an NVIDIA GPU with DirectML support and a webcam. The tested machine used Python 3.14.10 and an RTX 4060 Laptop GPU. The web server listens on the loopback interface. Camera frames stay on the machine and the app does not record them.

### Private offline ZIP

1. Extract the entire ZIP to a writable folder. Keep the hidden `.cache` and `.vscode` folders and the `wheels` directory.
2. Double-click **start.cmd**. On first launch it creates the local environment from the bundled Windows wheels. The private ZIP already contains the model files. No download or API key is required.
3. Open [the dashboard](http://127.0.0.1:8765/) and select **Start camera**. Select **Stop camera** when done. Press Ctrl+C in the server terminal to shut down.

Keep the private ZIP off public repositories. The weights and dependencies are for your local setup. The archive excludes camera footage, datasets, credentials and Python virtual environments.

### GitHub source or VS Code

Open the project root containing `app.py` in VS Code. Install the recommended Python and Python Debugger extensions. In the PowerShell terminal run

```powershell
.\setup.cmd
```

For a fresh GitHub clone, copy the private `.cache` model files from your local archive or use the command below with an authorized Roboflow account. It prompts for a key without echoing it, or reads the process environment variable `ROBOFLOW_API_KEY`. Avoid storing keys in source files. Access to these model versions depends on your account.

```powershell
.\.gpu\Scripts\python.exe download.py
```

Press **F5** for the **Sentinel** configuration or run `.\start.cmd`. Only one server can use port 8765 at a time. If the original app is already running, stop that instance before debugging a separate copy. Open [the dashboard](http://127.0.0.1:8765/). The default OpenCV option uses camera 0. Uncheck it before starting to use the browser camera instead.

## Verify the installation

```powershell
.\.gpu\Scripts\python.exe test_streak.py
.\.gpu\Scripts\python.exe smoke_test.py
```

The first test checks that a missed frame resets the confirmation streak. The second runs synthetic frames through the detectors on DirectML without accessing the webcam. Neither measures accuracy. With the server running, [status](http://127.0.0.1:8765/status) reports GPU events, confidence cutoffs and inference counters.

## Live camera performance

The preview runs independently of inference. At 30 video FPS, each detector normally processes 6 samples per second (frames 1, 6, 11 and so on). If inference is still busy, the local stream skips the next sample to avoid a backlog. Five positive samples span about 0.67 seconds at this rate. Brief events may be missed.

With Local camera running, use `python check_camera.py` in the project environment to compare video FPS and per-model GPU inference rates.

## Project map

- `app.py` serves the page, loads ONNX graphs and filters detections. `tracking.py` maintains track IDs. `adapter.py` selects the NVIDIA adapter through DXGI.
- `index.html` contains the responsive interface, inline SVG insignia and camera controls.
- The base weights are `.cache/Uniform.onnx`, `.cache/Weapon.onnx` and `.cache/Vehicle.onnx`. A private optimized installation also provides the half-precision vehicle and weapon models, `hadi17.onnx` and `combined.onnx`. A legacy auxiliary output in that graph is ignored. Only the three categories above reach the display. A fresh download uses individual graphs and may run at a different speed.
- [Training and evaluation](TRAINING.md) use a separate CUDA environment. The private ZIP includes the original YOLO11s weights and both experimental best checkpoints. It excludes the training environment and training images.
