# Drone vs Bird Detector (C + ONNX Runtime)

A small C service that classifies close-up images as **drone** or **bird** with a trained deep-learning model, and raises an **alarm (LED/button + log)** when a drone is detected.

- **Model:** EfficientNetV2-S (transfer learning, PyTorch), exported to ONNX.
- **Runtime:** plain C (`drone_monitor.c`) + ONNX Runtime C API. No Python needed to run it.
- **Two pthreads:**
  - **Thread 1 – inference:** watches a folder for new images, runs the model, decides drone / bird / uncertain.
  - **Thread 2 – supervisor:** always running; drives the alarm LED, writes a heartbeat, and watches thread 1 (watchdog).
- **Logging:** `syslog` on Linux, log file (`drone_monitor.log`) + console on Windows.

## How it works

```
incoming/  ──►  thread 1: load image → resize 320×320 → normalize → ONNX model (+ flip TTA) → bird / drone / uncertain
                    │
                    ├─ drone (confidence ≥ threshold) ─► shared alarm timer
                    └─ image moved to incoming/processed/  (or incoming/failed/)

thread 2: alarm active → LED blinks (2 Hz) and "ALARM ON" is logged; after N seconds without a drone → "ALARM OFF"
          every 10 s → heartbeat log; thread 1 silent > 30 s → watchdog error
```

An image is classified as drone/bird only if the model confidence is at least `--conf` (default 80%). Otherwise it is logged as `uncertain`.

## Model

| | |
|---|---|
| Classes | `bird` (0), `drone` (1) |
| Architecture | EfficientNetV2-S, input 320×320 |
| Dataset | Kaggle `muhammadsaoodsarwar/drone-vs-bird` |
| Test accuracy | 99.85 % on 668 held-out images from the same dataset |

> The test set comes from the same dataset (near-duplicate frames are possible), so accuracy on your own images may be lower. The model only knows **drone** and **bird**: anything else (aircraft, kites, helicopters…) will be forced into one of them or reported as `uncertain`. Test with your own images before relying on it.

Training is done in [`drone_classifier.ipynb`](drone_classifier.ipynb) (Kaggle / Colab, GPU).

## Repository layout

| Path | Purpose |
|---|---|
| `drone_monitor.c` | The program |
| `build.bat` | Windows build script |
| `drone_classifier.onnx` | Model used by the C program |
| `drone_classifier.pt` | PyTorch checkpoint (training output) |
| `drone_classifier.ipynb` | Training notebook |
| `third_party/` | Headers: ONNX Runtime C API (v1.32.0), `stb_image`, `stb_image_resize` |
| `requirements.txt` | Python packages (training / export only) |
| `bin/` | Build output + `onnxruntime.dll` (created by `build.bat`) |
| `incoming/` | Drop images here |

## Requirements

**To run / build the C program (no Python):**
- 64-bit C compiler with pthreads (MinGW-w64 / TDM-GCC on Windows, gcc on Linux)
- ONNX Runtime **1.32.0** shared library (`onnxruntime.dll` / `libonnxruntime.so`), 64-bit, matching the header in `third_party/`
- `drone_classifier.onnx`

**Only for training / re-exporting the model:** `pip install -r requirements.txt`

## Build

### Windows
`build.bat` uses two hard-coded paths. Edit them for your machine:

```bat
set GCC=D:\Program Files (x86)\Dev-Cpp\MinGW64\bin\gcc.exe   :: must be a 64-bit gcc
set ORT_DIR=...\site-packages\onnxruntime\capi                :: folder containing onnxruntime.dll
```

(The DLL can come from `pip install onnxruntime==1.32.0` or from the official ONNX Runtime release.) Then:

```powershell
.\build.bat
```

### Linux / Raspberry Pi
```bash
gcc -O2 -std=gnu99 drone_monitor.c -o drone_monitor -lpthread -ldl -lm
```
Put `libonnxruntime.so` where the loader finds it, or pass `--ort-lib /path/to/libonnxruntime.so`.

## Run

Run from the project folder (the model path is relative to the current directory):

```powershell
.\bin\drone_monitor.exe --watch incoming
```

Copy `.jpg`, `.jpeg`, `.png` or `.bmp` images into `incoming/`. Stop with `Ctrl+C`.

Example output:

```
[INFO ] image=photo.jpg bird=3.1% drone=96.9% -> DRONE (190 ms)
[WARN ] DRONE DETECTED image=photo.jpg confidence=96.9%
[WARN ] ALARM ON  - drone detected, LED blinking
[INFO ] ALARM OFF - no drone for 10 s
[INFO ] heartbeat: alive | processed=1 drone=1 bird=0 uncertain=0 failed=0 | alarm=off
```

### Options

| Option | Default | Description |
|---|---|---|
| `--model FILE` | `drone_classifier.onnx` | ONNX model |
| `--ort-lib FILE` | next to the exe / system | ONNX Runtime library |
| `--watch DIR` | `incoming` | Folder to watch |
| `--conf X` | `0.80` | Minimum confidence (0–1) |
| `--confirm N` | `1` | Consecutive drone images needed to raise the alarm |
| `--hold S` | `10` | Seconds the alarm stays on after the last drone |
| `--led-file FILE` | none | File that receives `1`/`0` for the alarm LED |
| `--led-invert` | off | LED is active-low |
| `--log-file FILE` | `drone_monitor.log` (Windows) | Extra log file |
| `--max-seconds N` | 0 (forever) | Exit after N seconds (testing) |

## Alarm LED / button

The alarm output is a file that receives `1` or `0`. On Linux boards (e.g. Raspberry Pi) point it at a GPIO or LED sysfs file:

```bash
./drone_monitor --watch incoming --led-file /sys/class/gpio/gpio17/value
```

Without `--led-file` the alarm only appears in the log.

## Logs

- **Linux:** `journalctl -t drone_monitor` or `/var/log/syslog` (facility `daemon`).
- **Windows:** `drone_monitor.log` plus console output.

## Limitations

- Image source is a **folder**; there is no live camera capture yet.
- Only drone vs bird. No "other object" class.
- JPEG EXIF orientation is **not** applied (the Python training pipeline did apply it), so rotated phone photos may be classified slightly worse.
- Very small images (e.g. 16×16) are upscaled slightly differently from the Python pipeline and can give different probabilities.
- Tested on Windows 11 with TDM-GCC 64-bit. The Linux / syslog / GPIO code paths are written but **not tested**.

## Third-party components

- [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT)
- [stb](https://github.com/nothings/stb) `stb_image.h`, `stb_image_resize.h` (public domain / MIT)
- [PyTorch / torchvision](https://pytorch.org/) for training
- Dataset: Kaggle `muhammadsaoodsarwar/drone-vs-bird` (check its license before redistributing)

## Notes for GitHub

- `drone_classifier.pt` (~82 MB) and `drone_classifier.onnx` (~81 MB) are close to GitHub's 100 MB per-file limit. Consider [Git LFS](https://git-lfs.com/) or attaching them to a Release.
- `bin/` (contains a 22 MB DLL) and `incoming/` are better left out of the repository (add them to `.gitignore`).
