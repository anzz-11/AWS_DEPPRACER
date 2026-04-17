# 🏎️ AWS DeepRacer — Autonomous Obstacle Avoiding Car

> **Camera-Based Steering System with AI Decision Making**  
> Inspired by the AWS DeepRacer architecture — a 1/18th scale autonomous vehicle powered by a custom CNN trained on visual data.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Hardware](#hardware)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Workflow](#workflow)
- [Configuration](#configuration)
- [Scripts Reference](#scripts-reference)
- [Model Details](#model-details)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Overview

This project implements a fully autonomous obstacle-avoiding car using:

- **Vision**: USB Webcam or DeepRacer built-in camera (640×480)
- **AI Brain**: Custom lightweight CNN (4-class classifier) trained with TensorFlow/Keras
- **Control**: PCA9685 I²C PWM controller → Servo (steering) + ESC/L298N (drive motor)
- **Platform**: AWS DeepRacer (Intel Atom x86_64, Ubuntu 20.04) or Raspberry Pi 4

The car captures frames in real time, runs inference at ~20 FPS, and autonomously steers **Forward / Left / Right / Stop** based on visual scene understanding.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    POWER LAYER                              │
│  LiPo/Li-ion 7.4–11.1V  ──►  Buck Converter (5V/3A)        │
│                          ──►  L298N / ESC (Motor Power)     │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                  COMPUTE LAYER (DeepRacer / RPi 4)          │
│                                                             │
│   USB Webcam ──► OpenCV Frame Capture                       │
│                        │                                    │
│                  Preprocess (224×224, normalize)            │
│                        │                                    │
│              CNN Inference (TensorFlow/Keras)               │
│                        │                                    │
│           Decision: Forward / Left / Right / Stop           │
│                        │                                    │
│            PCA9685 (I²C PWM @ 0x40)                        │
│           ┌────────────┴─────────────┐                      │
│     Ch 0: Servo (Steering)   Ch 1: ESC/Motor (Drive)       │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                       I/O LAYER                             │
│   Servo Motor (±45° steering)   DC Motor / ESC (drive)     │
└─────────────────────────────────────────────────────────────┘
```

**Data Flow:**
```
Camera Frame → Resize (224×224) → Normalize → CNN → Argmax → Action → Motors
```

---

## Hardware

### Primary Components

| # | Component | Specification | Role |
|---|-----------|---------------|------|
| 1 | AWS DeepRacer / Raspberry Pi 4 | Intel Atom x86_64 / 4GB ARM | Compute + inference |
| 2 | USB Webcam | 640×480 @ 30fps | Visual input |
| 3 | PCA9685 | 16-ch I²C PWM, 0x40 | Servo & motor PWM control |
| 4 | L298N / ESC | Dual H-Bridge / brushed ESC | DC motor driver |
| 5 | DC Motor (×2) | 6V–12V TT/BO or brushed | Rear-wheel drive |
| 6 | Servo Motor | SG90 / MG90S, 180° | Front-wheel steering |
| 7 | LiPo Battery | 7.4V (2S) / 2200mAh+ | Primary power |

### Additional Required Components

| Component | Spec | Priority |
|-----------|------|----------|
| Buck Converter | 5V / 3A output (XL4016 / LM2596) | **CRITICAL** |
| Car Chassis + Wheels | 4WD or 2WD RC chassis kit | **CRITICAL** |
| MicroSD / SSD | 32GB+ Class 10 / A1 | **CRITICAL** |
| Jumper Wires | M-M, M-F (40pcs) | HIGH |
| Power Switch (SPST) | 10A 250V rated | HIGH |
| 100µF Capacitors | 16V+ (×2) | Optional (noise filter) |

### PCA9685 I²C Wiring (DeepRacer Mode)

| PCA9685 Pin | Connect To | Notes |
|-------------|-----------|-------|
| VCC | 3.3V or 5V | Logic power |
| GND | Common GND | Ground reference |
| SDA | SDA (I²C data) | GPIO 2 on RPi |
| SCL | SCL (I²C clock) | GPIO 3 on RPi |
| V+ | Battery / Buck 5V | Servo power rail |
| Channel 0 | Servo signal wire | Steering (50 Hz) |
| Channel 1 | ESC / L298N ENA | Drive motor (100 Hz) |

> ⚠️ **Warning:** Never connect motor battery voltage directly to the compute board GPIO pins. This will permanently damage the board.

---

## Project Structure

```
aws-deepracer-obstacle-avoidance/
│
├── src/
│   ├── main.py               # Autonomous driving loop (inference + control)
│   ├── collect_dataset.py    # Manual dataset collection via keyboard
│   └── train_model.py        # CNN model training script
│
├── tests/
│   ├── test_camera.py        # Validate webcam feed
│   ├── test_motor.py         # Validate drive motor via PCA9685
│   └── test_servo.py         # Validate steering servo via PCA9685
│
├── dataset/                  # Auto-created during collection
│   ├── forward/
│   ├── left/
│   ├── right/
│   └── stop/
│
├── models/                   # Saved trained models
│   └── car_model.h5          # Best checkpoint (created after training)
│
├── docs/
│   └── Autonomous_Car_Project_Document.docx
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/aws-deepracer-obstacle-avoidance.git
cd aws-deepracer-obstacle-avoidance
```

### 2. Create a Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> 💡 On **Raspberry Pi**, TensorFlow installation may take 15–30 minutes. Use `pip install tensorflow` (TF 2.x ARM wheels are available via `piwheels`).

### 4. Enable I²C (if using Raspberry Pi)

```bash
sudo raspi-config
# Interface Options → I2C → Enable
sudo reboot
# Verify PCA9685 is detected:
sudo i2cdetect -y 1   # Should show device at 0x40
```

---

## Workflow

Follow this exact sequence for a complete project run:

```
Step 1 ──► Test hardware         python tests/test_camera.py
                                 python tests/test_motor.py
                                 python tests/test_servo.py

Step 2 ──► Collect dataset       python src/collect_dataset.py
           (min 200 images/class)

Step 3 ──► Train the CNN model   python src/train_model.py

Step 4 ──► Run autonomously      python src/main.py
```

---

## Configuration

All tunable parameters are defined at the top of each script. Key settings in `src/main.py`:

```python
# ── PCA9685 I²C Settings ──────────────────────────────────────
PCA9685_ADDRESS = 0x40      # Default I²C address

# ── Servo Channel & Duty Cycles (50 Hz) ──────────────────────
SERVO_CHANNEL   = 0
SERVO_CENTER    = 7.5       # Straight (duty %)
SERVO_LEFT      = 5.5       # Full left
SERVO_RIGHT     = 9.5       # Full right

# ── Motor Channel & Speed Settings ──────────────────────────
MOTOR_CHANNEL   = 1
SPEED_CRUISE    = 60        # Normal forward (0–100)
SPEED_TURN      = 45        # Reduced speed in turns

# ── AI Inference ─────────────────────────────────────────────
CONF_THRESHOLD  = 0.72      # Minimum confidence to act (72%)
MODEL_PATH      = "models/car_model.h5"

# ── Camera ───────────────────────────────────────────────────
CAMERA_ID       = 0         # 0 = first USB camera
IMG_SIZE        = (224, 224)
```

---

## Scripts Reference

### `src/collect_dataset.py`
Keyboard-controlled dataset collection tool. Opens a live webcam window and saves labeled frames automatically.

| Key | Action |
|-----|--------|
| `F` | Record FORWARD frames |
| `L` | Record LEFT frames |
| `R` | Record RIGHT frames |
| `S` | Record STOP frames |
| `X` | Pause collection |
| `Q` | Quit |

**Target:** ≥ 200 images per class (800+ total) for reliable training.

---

### `src/train_model.py`
Trains a 4-block CNN on the collected dataset. Features:
- Data augmentation (flip, brightness, contrast)
- Batch normalization + Dropout regularization
- `ModelCheckpoint` — saves best validation accuracy
- `EarlyStopping` — prevents overfitting
- `ReduceLROnPlateau` — adaptive learning rate
- Outputs `models/car_model.h5` and `training_history.png`

---

### `src/main.py`
Main autonomous control loop. Runs continuously until `Q` is pressed or `Ctrl+C`.

- Loads `models/car_model.h5`
- Captures frames and runs CNN inference
- Executes motor/servo commands if confidence ≥ threshold
- Displays live HUD with prediction, confidence, and FPS

---

### `tests/test_camera.py`
Validates webcam connection, resolution, and frame capture. Press `C` to save a snapshot.

### `tests/test_motor.py`
Runs a forward → slow forward → backward → stop sequence via PCA9685.

### `tests/test_servo.py`
Sweeps servo: center → left → center → right → full range sweep.

---

## Model Details

### CNN Architecture

```
Input (224 × 224 × 3)
  │
  ├─ Augmentation (RandomFlip, RandomBrightness, RandomContrast)
  │
  ├─ Conv2D(32) → BN → MaxPool → Dropout(0.2)
  ├─ Conv2D(64) → BN → MaxPool → Dropout(0.2)
  ├─ Conv2D(128) → BN → MaxPool → Dropout(0.3)
  ├─ Conv2D(256) → BN → GlobalAvgPool → Dropout(0.4)
  │
  ├─ Dense(128, ReLU) → Dropout(0.5)
  └─ Dense(4, Softmax)   ← forward / left / right / stop
```

### Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr = 1e-3) |
| Loss | Categorical Cross-Entropy |
| Batch Size | 32 |
| Max Epochs | 30 |
| Early Stopping | Patience 8 (val_accuracy) |
| LR Reduction | Factor 0.5, Patience 4 |
| Train/Val Split | 80% / 20% |

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| `ERROR: Cannot open webcam` | Wrong camera index | Try `CAMERA_ID = 1` or `ls /dev/video*` |
| PCA9685 not detected | I²C not enabled / wrong wiring | Run `i2cdetect -y 1`; check SDA/SCL |
| Servo jitters | Noise on power rail | Add 100µF cap across Servo VCC/GND |
| Low confidence stops | Model underfit | Collect more data; retrain |
| RPi resets on motor start | Insufficient current | Use external 5V buck converter |
| `car_model.h5` not found | Training not run | Execute `python src/train_model.py` first |
| Training accuracy stuck < 60% | Too few images | Need ≥ 200 per class |

---

## License

This project is released under the [MIT License](LICENSE).

---

> Built as a hands-on implementation of visual-input AI driving, inspired by the AWS DeepRacer platform and reinforcement learning principles.
