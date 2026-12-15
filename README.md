# Drone vs Bird Detector (C + ONNX Runtime)

A small C program that watches a **live camera** (or a folder of images), classifies what it sees as **drone** or **bird** with a trained deep-learning model, and when a drone is confirmed it **fires an alarm (siren + LED/button + log + snapshot) and closes**.

- **Model (default):** a ready-made, free **YOLOv5s drone detector** ([engdarwish/drone-detection-yolov5](https://huggingface.co/engdarwish/drone-detection-yolov5), MIT license), trained on about 40,000 images including background negatives, 416x416 input, about 30 ms per frame on a laptop CPU. My own EfficientNetV2-S drone/bird classifier is still supported with `--model drone_classifier.onnx`.
- **Runtime:** plain C (`drone_monitor.c`) + ONNX Runtime C API. No Python needed to run it.
- **Threads:**
  - **Thread 1 – inference:** takes the newest camera frame (or new images in a folder), runs the model, decides drone / bird / other / uncertain.
  - **Thread 2 – supervisor:** always running; drives the siren and LED, writes a heartbeat, and watches thread 1 (watchdog).
  - A **capture thread** reads the camera continuously (smooth live preview) and the **main thread** shows the preview window.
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

A frame counts as *drone* only if the best detection score is at least `--conf` (default **0.50** for the YOLO detector, **0.80** for the classifiers). The program recognises the model type from the ONNX output shape, so `--model` can point to either kind.

## Model

**Default: `drone_yolov5s.onnx`** - YOLOv5s single-class drone detector, downloaded from Hugging Face ([engdarwish/drone-detection-yolov5](https://huggingface.co/engdarwish/drone-detection-yolov5), MIT). The program uses the best box score as P(drone). Checked on real images: a drone photo scores 0.92, two bird photos 0.25-0.28, and a webcam frame of a person in a dark room 0.001. On the live webcam it raised no false alarm in 92 consecutive frames. This is a small check, not a benchmark: test it with your own camera and a real drone before relying on it.

**Optional: `drone_classifier.onnx`** - my own EfficientNetV2-S classifier (bird / drone / optional other), trained in [`drone_classifier.ipynb`](drone_classifier.ipynb) on Kaggle `muhammadsaoodsarwar/drone-vs-bird` (99.85 % on 668 images of that dataset). It only knows drone and bird, so it can call a person in a room "drone". Use it only after training the 3-class version with your own camera frames (next section).
## Optional: train your own 3-class classifier with your own camera

1. **Record frames** with the same camera and in the same place where you will use it (a few minutes each, move around, change lights, other people walking by):

   ```powershell
   .\bin\drone_monitor.exe --record data\other     # empty room, people, lights on/off, night, window...
   .\bin\drone_monitor.exe --record data\drone     # a drone (toy / photo / video on a phone or screen) in front of the camera
   ```
   One frame per second is saved (`--record-interval MS` to change). Stop with `Esc`. Aim for **at least 500 frames in `other` and 200 in `drone`**, recorded in several different sessions.
2. **Zip** the `data` folder and upload it to Kaggle as a new dataset whose name contains the word **`webcam`** (e.g. `drone-webcam-frames`).
3. In Kaggle: open the notebook, enable the **GPU**, **Add Input** → the public dataset `drone-vs-bird`, your webcam dataset (and optionally `intel-image-classification`), then **Run All**. At the end download `drone_classifier.onnx` from the Output tab.
4. Replace `drone_classifier.onnx` in the project folder. The notebook prints a threshold table (false alarms vs. drones detected); pick `--conf` from it.
5. Test it: look at the camera with nothing in front of it, with people, in the dark, then show the drone. There must be no alarm until the drone appears. If you still get a false alarm, record some frames of that situation into `data\other` and retrain.

## Repository layout

| Path | Purpose |
|---|---|
| `drone_monitor.c` | The program |
| `build.bat` | Windows build script |
| `drone_yolov5s.onnx` | Default model (YOLOv5s drone detector, MIT) |
| `drone_classifier.onnx` | My own EfficientNetV2-S classifier (optional) |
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

A **live preview window** opens (green bar = normal, orange = drone suspected, red = alarm). `Esc` or closing the window quits; `--no-preview` disables it.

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
| `--no-preview` | off | Do not show the live window |
| `--record DIR` | none | Save camera frames to DIR (no detection) to collect training images |
| `--record-interval MS` | `1000` | Time between recorded frames |
| `--watch DIR` | none | Folder mode instead of the camera |
| `--confirm N` | `3` camera / `1` folder | Consecutive drone frames needed for the alarm |
| `--alarm-seconds S` | `5` | Siren duration before the program closes |
| `--keep-running` | off | Do not close after a drone (LED blinks for `--hold` s) |
| `--stop-on-drone` | off in folder mode | Close after a drone in folder mode too |
| `--interval MS` | `200` | Pause between camera frames |
| `--conf X` | `0.50` YOLO / `0.80` classifier | Minimum confidence (0–1) |
| `--no-tta` | off | Skip the mirrored-image average (about 2× faster, slightly less accurate) |
| `--hold S` | `10` | LED blink time in keep-running / folder mode |
| `--snap-dir DIR` | `alarms` | Snapshot folder |
| `--save-frame` | | Save one camera frame and exit |
| `--model FILE` | `drone_yolov5s.onnx` | ONNX model (YOLO detector or classifier) |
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
- The default YOLO model detects drones only (no bird class): a bird is simply "no drone". Small or far drones may score low; if a real drone is missed, lower --conf (try 0.35) and keep --confirm 3. The detector is a third-party model whose accuracy on your camera I could only spot-check.
- The optional own classifier only knows drone and bird (or 3 classes if retrained), so it can call anything else a drone; see the training section.
- JPEG EXIF orientation is **not** applied (the Python training pipeline did apply it), so rotated phone photos may be classified slightly worse.
- Very small images (e.g. 16×16) are upscaled slightly differently from the Python pipeline and can give different probabilities.
- Tested on Windows 11 with TDM-GCC 64-bit. The Linux / syslog / GPIO code paths are written but **not tested**.

## Third-party components

- [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT)
- [stb](https://github.com/nothings/stb) `stb_image.h`, `stb_image_resize.h`, `stb_image_write.h` (public domain / MIT)
- [engdarwish/drone-detection-yolov5](https://huggingface.co/engdarwish/drone-detection-yolov5): the default drone detector model (MIT)
- [PyTorch / torchvision](https://pytorch.org/) for training
- Dataset: Kaggle `muhammadsaoodsarwar/drone-vs-bird` (check its license before redistributing)

## Note

The two model files are stored with [Git LFS](https://git-lfs.com/); install it (`git lfs install`) before cloning.

## License

MIT, see [LICENSE](LICENSE). Check the Kaggle dataset license before redistributing the trained model.
