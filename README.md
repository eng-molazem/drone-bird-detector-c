# Drone vs Bird Detector (C + ONNX Runtime)

A small C program that watches a **live camera** (or a folder of images), classifies what it sees as **drone** or **bird** with a trained deep-learning model, and when a drone is confirmed it **fires an alarm (siren + LED/button + log + snapshot) and closes**.

- **Model:** EfficientNetV2-S (transfer learning, PyTorch), exported to ONNX.
- **Runtime:** plain C (`drone_monitor.c`) + ONNX Runtime C API. No Python needed to run it.
- **Two pthreads:**
  - **Thread 1 – inference:** grabs camera frames (or new images in a folder), runs the model, decides drone / bird / uncertain.
  - **Thread 2 – supervisor:** always running; drives the siren and LED, writes a heartbeat, and watches thread 1 (watchdog).
- **Logging:** `syslog` on Linux, log file (`drone_monitor.log`) + console on Windows.

## How it works

```
camera (default)  ──►  thread 1: frame → resize 320×320 → normalize → ONNX model (+ flip TTA) → bird / drone / uncertain
  or incoming/ folder        │
                             └─ drone in N consecutive frames (--confirm, default 3) ─► ALARM

thread 2 on ALARM: siren (alternating beeps) + LED on for --alarm-seconds (default 5)
                   → program closes with exit code 10 (the LED stays on)
                   a snapshot of the frame is saved to alarms/
thread 2 always:   heartbeat log every 10 s; no frames for 30 s → watchdog error
```

A frame is classified as drone/bird only if the model confidence is at least `--conf` (default 80%). Otherwise it is logged as `uncertain`.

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
| `third_party/` | Headers: ONNX Runtime C API (v1.32.0), `stb_image`, `stb_image_resize`, `stb_image_write` |
| `requirements.txt` | Python packages (training / export only) |
| `bin/` | Build output + `onnxruntime.dll` (created by `build.bat`) |
| `incoming/` | Folder mode: drop images here |
| `alarms/` | Snapshots saved when a drone alarm fires |

## Requirements

**To run / build the C program (no Python):**
- 64-bit C compiler with pthreads (MinGW-w64 / TDM-GCC on Windows, gcc on Linux)
- Windows camera mode uses Media Foundation (built into Windows, no extra install)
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

Run from the project folder (the model path is relative to the current directory).

### Camera mode (default, Windows)

```powershell
.\bin\drone_monitor.exe --list-cameras     # show camera numbers
.\bin\drone_monitor.exe                    # monitor camera 0
.\bin\drone_monitor.exe --camera 1 --confirm 3 --alarm-seconds 10
```

Check what the camera sees before relying on it (saves `alarms/camera_test.jpg`):

```powershell
.\bin\drone_monitor.exe --save-frame
```

When a drone is confirmed the program saves a snapshot, sounds the siren, lights the LED, then **exits with code 10**. Stop manually with `Ctrl+C`.

Example output:

```
[INFO ] camera bird=3.1% drone=96.9% -> DRONE (190 ms)
[WARN ] DRONE DETECTED camera confidence=96.9% (3/3)
[ERROR] *** ALARM *** DRONE DETECTED - siren for 5 s, then the program closes
[WARN ] snapshot saved: alarms/drone_20261215_165805_96.jpg
[ERROR] alarm finished - closing the program (exit code 10)
```

### Folder mode

```powershell
.\bin\drone_monitor.exe --watch incoming
```

Copy `.jpg`, `.jpeg`, `.png` or `.bmp` images into `incoming/`. In folder mode the LED just blinks for `--hold` seconds and the program keeps running (add `--stop-on-drone` to close like camera mode).

### Options

| Option | Default | Description |
|---|---|---|
| `--camera N` | `0` | Camera number (see `--list-cameras`) |
| `--list-cameras` | | List cameras and exit |
| `--watch DIR` | none | Folder mode instead of the camera |
| `--confirm N` | `3` camera / `1` folder | Consecutive drone frames needed for the alarm |
| `--alarm-seconds S` | `5` | Siren duration before the program closes |
| `--keep-running` | off | Do not close after a drone (LED blinks for `--hold` s) |
| `--stop-on-drone` | off in folder mode | Close after a drone in folder mode too |
| `--interval MS` | `200` | Pause between camera frames |
| `--conf X` | `0.80` | Minimum confidence (0–1) |
| `--no-tta` | off | Skip the mirrored-image average (about 2× faster, slightly less accurate) |
| `--hold S` | `10` | LED blink time in keep-running / folder mode |
| `--snap-dir DIR` | `alarms` | Snapshot folder |
| `--save-frame` | | Save one camera frame and exit |
| `--model FILE` | `drone_classifier.onnx` | ONNX model |
| `--ort-lib FILE` | next to the exe / system | ONNX Runtime library |
| `--led-file FILE` | none | File that receives `1`/`0` for the alarm LED |
| `--led-invert` | off | LED is active-low |
| `--log-file FILE` | `drone_monitor.log` (Windows) | Extra log file |
| `--max-seconds N` | 0 (forever) | Exit after N seconds (testing) |

Exit codes: `0` normal, `10` drone alarm, `1` startup failed, `3` camera cannot start, `4` camera lost.

## Alarm LED / button

The alarm output is a file that receives `1` or `0`. On Linux boards (e.g. Raspberry Pi) point it at a GPIO or LED sysfs file:

```bash
./drone_monitor --watch incoming --led-file /sys/class/gpio/gpio17/value
```

Without `--led-file` there is no LED; the alarm is still the siren (Windows beeps / terminal bell on Linux) and the log. After a drone alarm the LED is left **on**.

## Logs

- **Linux:** `journalctl -t drone_monitor` or `/var/log/syslog` (facility `daemon`).
- **Windows:** `drone_monitor.log` plus console output.

## Limitations

- **Camera capture is implemented for Windows only** (Media Foundation). On Linux / Raspberry Pi use folder mode for now (a V4L2 camera backend is not written yet).
- Camera mode was tested with a virtual webcam showing a placeholder image; the alarm path was tested with a forced-drone test build. It has **not** been tested on a real drone in front of a camera.
- A frame takes roughly 0.2–0.7 s on a laptop CPU (about 1–5 frames/s), so fast-moving small drones may be missed. `--no-tta` roughly halves that.
- The model only knows drone and bird, so it reports one of them for almost anything (a black placeholder frame came out as "bird" with 95 %). `--confirm 3` and `--conf` reduce false alarms but do not remove them.
- Only drone vs bird. No "other object" class.
- JPEG EXIF orientation is **not** applied (the Python training pipeline did apply it), so rotated phone photos may be classified slightly worse.
- Very small images (e.g. 16×16) are upscaled slightly differently from the Python pipeline and can give different probabilities.
- Tested on Windows 11 with TDM-GCC 64-bit. The Linux / syslog / GPIO code paths are written but **not tested**.

## Third-party components

- [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT)
- [stb](https://github.com/nothings/stb) `stb_image.h`, `stb_image_resize.h`, `stb_image_write.h` (public domain / MIT)
- [PyTorch / torchvision](https://pytorch.org/) for training
- Dataset: Kaggle `muhammadsaoodsarwar/drone-vs-bird` (check its license before redistributing)

## Note

The two model files are stored with [Git LFS](https://git-lfs.com/); install it (`git lfs install`) before cloning.

## License

MIT, see [LICENSE](LICENSE). Check the Kaggle dataset license before redistributing the trained model.
