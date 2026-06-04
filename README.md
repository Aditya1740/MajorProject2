# AI-Based Real-Time Vision Monitoring System
### Dynamic Model Selection Using the RACES Algorithm

> **Final Year Major Project (EC481P) — Department of ECE, RV College of Engineering, Bengaluru (2025-26)**
> Published at IEEE NMITCON 2026 · Paper ID: 3495

---

## Overview

This system performs real-time person detection from a webcam feed and automatically selects the most appropriate deep-learning detector based on current scene complexity and hardware load. Three detectors of varying weight are managed by the pipeline:

| Model | Speed | Best For |
|---|---|---|
| SSDLite320-MobileNetV3 | ~15–20 FPS (CPU) | Sparse scenes (0–3 persons) |
| YOLOv5s | ~5–10 FPS (CPU) | Moderate crowds (4–8 persons) |
| YOLOv8s | ~3–6 FPS (CPU) | Dense crowds (9+ persons) |

The switching decision is made by **RACES** (Resource-Aware Contextual Ensemble Scoring), a novel three-component algorithm that frames model selection as a reinforcement learning task.

---

## The RACES Algorithm

RACES replaces static classifiers (like XGBoost) with an online-learning, multi-objective neural selector. It has three cooperating components:

### 1 · Neural Scoring Network
A compact feed-forward network (787 parameters) that takes a 6-dimensional system snapshot and outputs a probability for each detector.

```
Input (6 features)          Hidden layers        Output
──────────────────          ─────────────        ──────────────────
person_count   ──┐
avg_confidence ──┤          32 (ReLU)           P(MobileNet-SSD)
frame_complexity ┤  ──────► 16 (ReLU) ────────► P(YOLOv5s)
current_fps    ──┤          Softmax             P(YOLOv8s)
cpu_usage      ──┤
inference_time ──┘
```

Xavier uniform initialisation · 787 total parameters

### 2 · Multi-Objective Reward Function

```
R(t) = λ₁·Q(t) − λ₂·C(t) − λ₃·P(t)

  Q(t) = avg_confidence / max_confidence          (detection quality)
  C(t) = 0.6·(latency/max_lat) + 0.4·(cpu/100)  (computational cost)
  P(t) = 1 if model switched, else 0              (switching penalty)
```

### 3 · Adaptive Weight Controller (AWC)

EMA-based meta-controller that shifts λ₁, λ₂, λ₃ in real time:

| Trigger | What Changes | Threshold |
|---|---|---|
| CPU > 80 % | λ₂ (cost) rises | 80 % |
| Confidence < 0.5 | λ₁ (quality) rises | 0.5 |
| Switch rate > 30 % | λ₃ (stability) rises | 30 % |

### Training

Hybrid REINFORCE + cross-entropy objective (60/40 split), 200 episodes, Adam lr = 0.005, gradient clipping at 1.0, trained on 5 000 synthetic samples.

```
L = 0.6 · (−Σ log π_θ(aᵢ|fᵢ) · R̂ᵢ)   ← REINFORCE
  + 0.4 · CE(π_θ(fᵢ), yᵢ)               ← Supervised
```

---

## Results

| Method | Accuracy | Adaptive? | Multi-objective? |
|---|---|---|---|
| Rule-Based | 98.6 % | No | No |
| Gradient Boosting (XGBoost baseline) | 97.3 % | No | No |
| **RACES (proposed)** | **97.9 %** | **Yes** | **Yes** |

RACES is the only method that provides online weight adaptation, multi-goal optimisation, and interpretable softmax probability scores — without any retraining after deployment.

---

## Project Structure

```
vision-monitoring-system/
│
├── app.py                      # Flask + SocketIO main application
├── config.py                   # All constants and paths
├── requirements.txt
│
├── models/
│   ├── base_detector.py        # Abstract interface: detect(frame) → list[dict]
│   ├── mobilenet_ssd.py        # SSDLite320-MobileNetV3 (torchvision)
│   ├── yolov5_detector.py      # YOLOv5s (torch.hub)
│   ├── yolov8_detector.py      # YOLOv8s (ultralytics)
│   └── model_manager.py        # Loads all 3, exposes detect() and set_model()
│
├── switching/
│   ├── races_switcher.py       # RACES: PolicyNetwork + Reward + AWC
│   ├── train_races.py          # Train RACES (hybrid REINFORCE + CE, 200 episodes)
│   ├── xgboost_switcher.py     # Gradient Boosting baseline wrapper
│   ├── train_switcher.py       # Train GBM baseline (sklearn GradientBoosting)
│   ├── rule_based_switcher.py  # Threshold fallback
│   ├── feature_extractor.py    # 6-feature extraction (Canny + psutil)
│   └── run_comparison.py       # 3-way accuracy comparison
│
├── video/
│   └── camera.py               # OpenCV webcam abstraction
│
├── templates/
│   └── index.html              # Dashboard (two tabs: Live Monitor + Analytics)
│
├── static/
│   ├── css/style.css           # Dark theme with glassmorphism
│   └── js/dashboard.js         # Chart.js, Socket.IO client
│
└── saved_models/               # Trained model checkpoints (auto-created)
    ├── xgboost_switcher.pkl    # GBM baseline
    ├── ml_eval_results.json    # GBM evaluation metrics
    ├── races_policy.pt         # RACES neural policy
    └── races_eval_results.json # RACES evaluation metrics
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- A webcam
- macOS / Linux / Windows

### Install dependencies

```bash
pip install flask flask-socketio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics
pip install opencv-python
pip install scikit-learn numpy psutil
```

> **macOS note:** XGBoost and LightGBM require `libomp` (`brew install libomp`).
> This project uses `sklearn.GradientBoostingClassifier` as a drop-in replacement
> that works on all platforms without native dependencies.

### Train the models

```bash
# Train Gradient Boosting baseline (~5 s)
python -m switching.train_switcher

# Train RACES neural policy (~30 s)
python -m switching.train_races
```

### Run

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## Dashboard

### Live Monitor Tab
- Real-time annotated video at ~20 FPS via WebSocket
- **Heatmap overlay** — Gaussian crowd density map (blue → red) with exponential decay (γ = 0.95)
- Model selector (manual or auto) with switcher algorithm choice (RACES / GBM / Rule)
- Live metrics: FPS, latency, confidence, CPU %
- Switch log with timestamps and probability vectors

### Analytics Tab
- **Benchmark charts** — latency and confidence bar charts for all three models
- **Confusion matrix** — color-coded per-cell classification accuracy
- **Precision / Recall / F1** — grouped bar chart per detector class
- **Feature importance / sensitivity** — side-by-side comparison of GBM vs RACES

---

## How the Heatmap Works

For each detected person a 2D Gaussian blob (σ proportional to bounding-box size) is stamped onto an accumulator grid. The grid decays by γ = 0.95 per frame so recent activity glows while older detections fade. The result is coloured with the JET map and alpha-blended at 45 % opacity onto the live frame.

---

## Switching Logic

```
Every 15 frames (30-frame cooldown after each switch):
  1. Extract 6-feature vector from current detections + system state
  2. Pass through active switcher (RACES / GBM / Rule)
  3. If selected model ≠ current model → switch and log

Fallback chain:  RACES  →  GBM  →  Rule-Based
```

The 30-frame cooldown prevents ping-ponging at decision boundaries — each switch incurs a ~50 ms model-context reload on CPU.

---

## Key Parameters (`config.py`)

| Parameter | Value | Effect |
|---|---|---|
| `SWITCH_EVAL_INTERVAL` | 15 frames | How often RACES re-evaluates |
| `SWITCH_COOLDOWN` | 30 frames | Minimum frames between switches |
| `HEATMAP_DECAY` | 0.95 | How fast old detections fade |
| `HEATMAP_ALPHA` | 0.45 | Heatmap overlay opacity |
| `LOW_CROWD_MAX` | 3 | MobileNet → YOLOv5 threshold |
| `MEDIUM_CROWD_MAX` | 8 | YOLOv5 → YOLOv8 threshold |
| `SOCKETIO_EMIT_INTERVAL` | 0.05 s | Dashboard refresh rate (~20 FPS) |

---

## Paper

**RACES: A Resource-Aware Contextual Ensemble Scoring Algorithm for Dynamic Model Selection in Real-Time Crowd Monitoring**

Mohammed Taha, Prattay Sen Roy, Raghavendra, Rohini S. Hallikar, Sindhu Rajendran

*4th International Conference on Networks, Multimedia and Information Technology (NMITCON-2026)*

---

## Authors

| Name | USN |
|---|---|
| Mohammed Taha | 1RV22EC094 |
| Prattay Sen Roy | 1RV22EC116 |
| Raghavendra | 1RV22EC120 |

**Guide:** Dr. Rohini S. Hallikar, Assistant Professor, Dept. of ECE, RVCE
