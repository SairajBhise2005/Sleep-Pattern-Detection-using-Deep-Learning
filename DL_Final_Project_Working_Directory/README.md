# Non-Invasive Elderly Health Risk Prediction via Sleep Behaviour Analysis

A deep-learning based, edge-deployable system that continuously monitors elderly individuals during sleep and flags health risks **without hospitalisation, body-worn cuffs, or invasive contact**. Two complementary models cooperate to capture both the **visual** and **physiological** signature of unhealthy sleep.

---

## 1. Introduction

Sleep patterns in elderly individuals are strongly correlated with underlying physical and mental health conditions. Irregularities such as frequent awakenings, reduced deep sleep, excessive drowsiness, and inconsistent sleep duration often serve as early indicators of serious health risks. This project presents a non-invasive, deep-learning-based system for continuous health risk prediction in elderly individuals through sleep behaviour analysis.

The system integrates two complementary models:

1. **Vision Module — MobileNetV2 EAR (Eye Aspect Ratio) classifier**
   Trained on the **MRL Eye Dataset** for real-time drowsiness detection via eye-state classification (open vs. closed). Best validation accuracy **98.13 %** and test accuracy **98.38 %** with precision and recall of **0.98** across both classes.

2. **Sensory Module — LSTM anomaly detector**
   Trained on physiological sensor streams (IR, Red, Heart-Rate, SpO2 from a MAX30105 pulse-oximetry sensor) to detect abnormal biosignal patterns during sleep. Achieves a consistent accuracy of **97.87 %** across all hyper-parameter configurations.

Both models are exported to **ONNX** for efficient deployment on edge devices, enabling continuous and **privacy-preserving monitoring** without raw video or biosignals leaving the device. Together, they form an integrated pipeline for non-invasive elderly health-risk assessment.

---

## 2. Folder Structure

```
DL_Final_Project_Working_Directory/
│
├── README.md                                ← this file
├── requirements.txt                         ← Python dependencies (runtime + training)
├── Test.py                                  ← Vision Module live inference (webcam)
│
├── Vision Module/
│   ├── drowsiness_detection_local (2).ipynb ← MobileNetV2 training notebook (MRL Eye Dataset)
│   ├── Evaluation_Metrix/
│   │   ├── confusion_matrix_Base.png
│   │   ├── confusion_matrix_adaptive_fine_tune.png
│   │   ├── training_curves_Base.png
│   │   └── Loss_Curves_all_models.png
│   └── Models/
│       ├── drowsiness_mobilenetv2.onnx                              (+ .onnx.data)
│       └── drowsiness_mobilenetv2_adaptive_fine_tune_reexported.onnx (+ .onnx.data)
│
└── Sensory_Module/
    ├── Sensory_Model (2).ipynb              ← LSTM training notebook (MAX30105 data)
    ├── inference.py                         ← Sensory Module inference (serial / CSV replay)
    ├── Data/
    │   ├── Khushi1.csv                      ← raw MAX30105 recording (training / replay)
    │   └── Mehak.csv                        ← raw MAX30105 recording (training / replay)
    └── Model/
        ├── lstm_model (1).h5                ← Keras-trained LSTM weights
        └── lstm_model (1).onnx              ← exported ONNX graph used by inference.py
```

---

## 3. What Each Folder Contains

### `Test.py` (root)
Live, end-to-end **Vision Module** demo. Opens the default webcam, runs MediaPipe FaceMesh to locate the eyes, computes a smoothed Eye Aspect Ratio (EAR), runs the MobileNetV2 ONNX model on the cropped eye, and renders a real-time **HUD + dashboard** with:

- EAR value & open/partial/closed state
- Blink count and blinks-per-minute rate
- Head-pose yaw / pitch (from `cv2.solvePnP`)
- Microsleep & active-penalty flags (no-blink, head-tilt, ML-high)
- A composite **Attention Score (0–100)** and an `AWAKE / DROWSY` status badge

> `Test.py` resolves the ONNX model path **relative to its own location** (`Vision Module/Models/drowsiness_mobilenetv2_adaptive_fine_tune_reexported.onnx`), so it works out of the box from any clone of the repo — no path editing required.

---

### `Vision Module/`
Everything related to the **eye-state classifier**.

| File / Folder | Purpose |
|---|---|
| `drowsiness_detection_local (2).ipynb` | End-to-end training notebook: loads & augments the MRL Eye Dataset, trains MobileNetV2 (base + adaptive fine-tune), evaluates, and exports to ONNX. |
| `Evaluation_Metrix/confusion_matrix_Base.png` | Confusion matrix for the base MobileNetV2 model. |
| `Evaluation_Metrix/confusion_matrix_adaptive_fine_tune.png` | Confusion matrix after adaptive fine-tuning. |
| `Evaluation_Metrix/training_curves_Base.png` | Train / validation accuracy & loss curves for the base run. |
| `Evaluation_Metrix/Loss_Curves_all_models.png` | Loss curves overlaid for all training variants (for comparison). |
| `Models/drowsiness_mobilenetv2.onnx` (`+ .data`) | Base MobileNetV2 exported to ONNX. The `.onnx.data` file holds the external tensor weights and **must live next to the `.onnx` file**. |
| `Models/drowsiness_mobilenetv2_adaptive_fine_tune_reexported.onnx` (`+ .data`) | Adaptive-fine-tuned variant — this is the model used by `Test.py`. |

---

### `Sensory_Module/`
Everything related to the **physiological-anomaly detector**.

| File / Folder | Purpose |
|---|---|
| `Sensory_Model (2).ipynb` | LSTM training notebook: loads the MAX30105 CSVs, fits a `MinMaxScaler`, builds 10-step sliding windows over the 7 features, trains the LSTM, evaluates, and exports to both `.h5` and `.onnx`. |
| `inference.py` | Production-style streaming inference (see §4 for full command reference). Supports live serial input from a microcontroller-connected MAX30105 **and** offline CSV replay, with temporal-pattern guards, optional Gaussian-noise robustness probes, a per-cycle latency budget, and a built-in synthetic-anomaly injector for live demos. |
| `Data/Khushi1.csv`, `Data/Mehak.csv` | Raw MAX30105 recordings (`timestamp, ir, red, heart_rate, spo2, valid_hr, valid_spo2`). Used to **(a)** train the LSTM in the notebook and **(b)** **refit the `MinMaxScaler` at inference time** so live samples land in `[0, 1]`. |
| `Model/lstm_model (1).h5` | Native Keras checkpoint (for re-training / further fine-tuning). |
| `Model/lstm_model (1).onnx` | Exported ONNX graph consumed by `inference.py` (CPU `onnxruntime` session, single-threaded for deterministic per-call latency). |

---

## 4. Running the Inference Files

### 4.1 Prerequisites

```bash
# Python 3.10+ recommended
pip install -r requirements.txt
```

This installs **all** project dependencies — both the lightweight runtime stack used by `Test.py` and `Sensory_Module/inference.py` (NumPy, Pandas, scikit-learn, ONNX Runtime, OpenCV, MediaPipe, pyserial) and the heavier training stack used by the notebooks (TensorFlow + tf2onnx for the LSTM, PyTorch + torchvision + Albumentations for MobileNetV2, plus Matplotlib / Seaborn for plots).

> **Inference-only install** — if you only want to run `Test.py` and `inference.py` (no re-training), you can skip the training entries and install just:
>
> ```bash
> pip install numpy pandas scikit-learn onnxruntime opencv-python mediapipe pyserial
> ```
>
> `pyserial` itself is only needed if you stream live readings from a microcontroller; CSV-replay mode does not require it.

---

### 4.2 Vision Module — `Test.py`

`Test.py` lives at the project root and runs the **live webcam drowsiness demo**. It loads the ONNX model from `Vision Module/Models/drowsiness_mobilenetv2_adaptive_fine_tune_reexported.onnx` relative to its own location, so no configuration is needed.

Just run:

```bash
python Test.py
```

Controls:

| Key | Action |
|---|---|
| `q` | Quit the live window |

Two windows are combined into a single view: the camera feed with an on-frame HUD, and a separate **LIVE METRICS DASHBOARD** panel (EAR, blinks, head pose, model output, attention score, active penalties, FPS).

---

### 4.3 Sensory Module — `Sensory_Module/inference.py`

`inference.py` is a configurable command-line tool. It maintains a 10-step sliding window over the 7 sensor features, scales it with the **same `MinMaxScaler` fit used at training time** (refit on the CSVs in `Data/` at startup), and runs the ONNX LSTM. Each prediction is annotated with **temporal-pattern guards**, optional **additive Gaussian noise**, and a **per-cycle latency budget**.

Show all options:

```bash
cd Sensory_Module
python inference.py --help
```

#### Common commands

**1. Replay a CSV at 10× speed (default, easiest sanity check)**

```bash
python inference.py
```

Picks the first CSV in `Data/`, replays it at 10× wall-clock speed, prints a coloured table to stdout.

**2. Replay a specific CSV at real time**

```bash
python inference.py --csv Data/Mehak.csv --speed 1.0
```

**3. Replay as fast as possible, machine-readable CSV output**

```bash
python inference.py --csv Data/Khushi1.csv --speed 1e9 --format csv > run.log
```

**4. Live demo: inject synthetic anomalies and watch the LSTM react**

```bash
python inference.py --demo-anomaly --demo-period 15 --demo-run 3
```

Cycles through five canonical fault modes (`hr_spike`, `spo2_drop`, `ir_red_spike`, `stuck`, `invalid_flags`) every 15 samples for 3 samples each, and reports a final “LSTM raised label on N/M injected anomalies” summary on exit.

**5. Robustness probe — add Gaussian noise to the scaled window**

```bash
python inference.py --noise 0.005
```

`0.005` matches the training-time augmentation level.

**6. Stream live from a MAX30105 microcontroller**

```bash
# Linux / macOS
python inference.py --source serial --port /dev/ttyUSB0 --baud 115200

# Windows
python inference.py --source serial --port COM3 --baud 115200
```

Add `--debug-raw` if you’re seeing no output — it echoes raw incoming serial lines (and any drop reasons) to `stderr`.

**7. Tighten the anomaly threshold and lower the latency budget**

```bash
python inference.py --threshold 0.7 --deadline-ms 30
```

Cycles that exceed the deadline are flagged as `latency_over(...)` in the per-row `flags` column, and a final summary line reports the percentage of over-budget cycles.

#### Full flag reference

| Flag | Default | Description |
|---|---|---|
| `--source {csv,serial}` | `csv` | Where to read samples from. |
| `--port` | `COM3` | Serial port (only used with `--source serial`). |
| `--baud` | `115200` | Serial baud rate. |
| `--csv PATH` | first CSV in `--data-dir` | CSV file to replay. |
| `--speed FLOAT` | `10.0` | CSV replay speed multiplier (`1.0` = real time). |
| `--data-dir PATH` | `Sensory_Module/Data` | Directory of training CSVs (used to refit the `MinMaxScaler`). |
| `--model PATH` | `Sensory_Module/Model/lstm_model (1).onnx` | Path to the ONNX model. |
| `--threshold FLOAT` | `0.5` | Probability threshold for raising the anomaly label. |
| `--noise FLOAT` | `0.0` | Std-dev of Gaussian noise added to the scaled window. |
| `--expected-period FLOAT` | `6.0` | Expected seconds between samples (used by the temporal guard). |
| `--deadline-ms FLOAT` | `50.0` | Per-cycle latency budget. Cycles over budget are flagged. |
| `--demo-anomaly` | off | Periodically inject synthetic anomalies to demonstrate model response. |
| `--demo-period INT` | `15` | Inject an anomaly event every N samples. |
| `--demo-run INT` | `3` | Number of consecutive samples each anomaly event lasts. |
| `--format {table,csv}` | `table` | `table` is human-readable with ANSI colour; `csv` is machine-parseable. |
| `--no-color` | off | Disable ANSI colour in table output. |
| `--debug-raw` | off | Echo raw incoming serial lines to `stderr`. |
| `--seed INT` | `0` | RNG seed for the noise injector. |

#### What the table columns mean

```
idx   time      IR     Red     HR    SpO2  V    prob   pred     inject         flags                            latency
----  --------  -----  ------  ----  ----  ---  -----  -------  -------------- -------------------------------- --------
   0  21:14:02   8124    7311  72.0  97.0  1/1  warm1/10 ...                                                     -
  ...
  10  21:14:08   8201    7402  73.5  97.5  1/1   0.034  ok      -              -                                 12.4ms
  25  21:14:23   8198    7395 220.0  97.5  1/1   0.812  ANOMALY hr_spike       -                                 11.9ms
```

- **prob / pred** — raw LSTM probability and the binary label after thresholding.
- **inject** — which synthetic fault was applied this row (when `--demo-anomaly` is on).
- **flags** — temporal-guard annotations: `sample_rate_drift(...)`, `stuck_signal`, `low_quality(n/N)`, `spike(z_ir=..., z_red=...)`, `latency_over(...)`.
- **latency** — total wall-clock time for the read + scale + infer cycle. Highlighted red if it exceeds `--deadline-ms`.

---

## 5. Re-training (optional)

To re-train either model from scratch, open the corresponding notebook and run all cells:

- **Vision** — `Vision Module/drowsiness_detection_local (2).ipynb` (requires the MRL Eye Dataset).
- **Sensory** — `Sensory_Module/Sensory_Model (2).ipynb` (uses the CSVs already in `Sensory_Module/Data/`).

Both notebooks export an ONNX file that drops directly into the corresponding inference script.

---

## 6. Results Summary

| Module | Model | Dataset | Test Accuracy | Notes |
|---|---|---|---|---|
| Vision | MobileNetV2 EAR | MRL Eye Dataset | **98.38 %** | Precision / Recall = 0.98 on both classes; best val acc 98.13 %. |
| Sensory | LSTM (10-step window, 7 features) | MAX30105 recordings (`Khushi1.csv`, `Mehak.csv`) | **97.87 %** | Stable across all hyper-parameter configurations. |

Together these models deliver a **non-invasive, edge-deployable, privacy-preserving** continuous health-risk monitor for elderly individuals during sleep.
