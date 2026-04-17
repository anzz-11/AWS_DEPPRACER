#!/usr/bin/env python3
"""
Autonomous Obstacle Avoiding Car — Main Control Script
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Platform  : AWS DeepRacer (Intel Atom x86_64) / Raspberry Pi 4
Camera    : USB Webcam (640×480)
Motor Ctrl: PCA9685 I²C PWM Controller (0x40)
            - Channel 0 → Servo (front steering, 50 Hz)
            - Channel 1 → ESC / L298N ENA (drive motor, 100 Hz)
Framework : TensorFlow / Keras + OpenCV
"""

import sys
import time

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

# ── PCA9685 / Adafruit Hardware Imports ──────────────────────────
try:
    import board
    import busio
    from adafruit_pca9685 import PCA9685
    from adafruit_motor import servo as adafruit_servo
    _HW_AVAILABLE = True
except ImportError:
    _HW_AVAILABLE = False
    print("[WARN] Adafruit hardware libraries not found.")
    print("       Running in SIMULATION mode — no physical motor output.")
    print("       Install: pip install adafruit-blinka adafruit-circuitpython-pca9685 adafruit-circuitpython-motor")

# ════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════

# ── PCA9685 I²C ──────────────────────────────────────────────────
PCA9685_ADDRESS  = 0x40       # Default I²C address (check with i2cdetect -y 1)

# ── PCA9685 Channels ─────────────────────────────────────────────
SERVO_CHANNEL    = 0          # Channel 0 → Steering servo
MOTOR_CHANNEL    = 1          # Channel 1 → Drive motor ESC / L298N ENA

# ── Servo Angles (degrees, 180° servo) ───────────────────────────
SERVO_CENTER_DEG = 90         # Straight ahead (0° offset)
SERVO_LEFT_DEG   = 60         # Turn left  (-30° from center)
SERVO_RIGHT_DEG  = 120        # Turn right (+30° from center)
SERVO_MIN_PULSE  = 500        # Servo min pulse width (µs)
SERVO_MAX_PULSE  = 2500       # Servo max pulse width (µs)

# ── Motor Throttle (0.0 – 1.0 fraction of full duty) ─────────────
SPEED_CRUISE     = 0.60       # Normal forward speed   (60%)
SPEED_TURN       = 0.45       # Reduced speed in turns (45%)
SPEED_STOP       = 0.0        # Motor off

# ── AI Model ─────────────────────────────────────────────────────
CLASSES          = ["forward", "left", "right", "stop"]
IMG_SIZE         = (224, 224)
CONF_THRESHOLD   = 0.72       # Minimum confidence to act (72%)
MODEL_PATH       = "models/car_model.h5"

# ── Camera ───────────────────────────────────────────────────────
CAMERA_ID        = 0          # 0 = first USB camera
DISPLAY_W        = 640
DISPLAY_H        = 480

# ════════════════════════════════════════════════════════════════════
# HARDWARE INITIALIZATION
# ════════════════════════════════════════════════════════════════════

pca    = None
servo  = None

def init_hardware():
    """Initialize PCA9685 over I²C and configure servo + motor channels."""
    global pca, servo

    if not _HW_AVAILABLE:
        print("[SIM] Hardware init skipped (simulation mode).")
        return

    try:
        i2c = busio.I2C(board.SCL, board.SDA)
        pca  = PCA9685(i2c, address=PCA9685_ADDRESS)
        pca.frequency = 50    # 50 Hz for servo; motor channel handled separately

        # Configure servo on channel 0
        servo = adafruit_servo.Servo(
            pca.channels[SERVO_CHANNEL],
            min_pulse=SERVO_MIN_PULSE,
            max_pulse=SERVO_MAX_PULSE,
        )
        servo.angle = SERVO_CENTER_DEG
        print(f"[HW] PCA9685 initialized at I²C address 0x{PCA9685_ADDRESS:02X}")
        print(f"[HW] Servo on channel {SERVO_CHANNEL} | Motor on channel {MOTOR_CHANNEL}")

    except Exception as e:
        print(f"[ERROR] Hardware init failed: {e}")
        print("        Check I²C wiring and that PCA9685 is detected (i2cdetect -y 1).")
        sys.exit(1)


def shutdown_hardware():
    """Safely stop all actuators and release the PCA9685."""
    if pca is None:
        return
    try:
        _set_motor(SPEED_STOP)
        servo.angle = SERVO_CENTER_DEG
        time.sleep(0.3)
        pca.deinit()
        print("[HW] PCA9685 deinitialized.")
    except Exception as e:
        print(f"[WARN] Hardware shutdown error: {e}")

# ════════════════════════════════════════════════════════════════════
# MOTOR CONTROL
# ════════════════════════════════════════════════════════════════════

def _set_motor(throttle: float):
    """
    Set drive motor throttle via PCA9685 channel 1.

    Args:
        throttle: 0.0 (stop) to 1.0 (full speed forward).
                  Negative values for reverse if ESC supports it.
    """
    if pca is None:
        return
    duty_cycle = int(max(0.0, min(1.0, throttle)) * 0xFFFF)
    pca.channels[MOTOR_CHANNEL].duty_cycle = duty_cycle


def motor_forward(speed: float = SPEED_CRUISE):
    _set_motor(speed)


def motor_stop():
    _set_motor(SPEED_STOP)

# ════════════════════════════════════════════════════════════════════
# STEERING CONTROL
# ════════════════════════════════════════════════════════════════════

def steer_center():
    if servo:
        servo.angle = SERVO_CENTER_DEG


def steer_left():
    if servo:
        servo.angle = SERVO_LEFT_DEG


def steer_right():
    if servo:
        servo.angle = SERVO_RIGHT_DEG


def steer_angle(offset_deg: float):
    """
    Steer relative to center.

    Args:
        offset_deg: Negative = left, positive = right. Range: -30 to +30.
    """
    if servo:
        angle = float(np.clip(SERVO_CENTER_DEG + offset_deg, SERVO_LEFT_DEG, SERVO_RIGHT_DEG))
        servo.angle = angle

# ════════════════════════════════════════════════════════════════════
# PREPROCESSING
# ════════════════════════════════════════════════════════════════════

def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Prepare a BGR camera frame for CNN inference.

    Pipeline: Resize → BGR→RGB → Normalize [0,1] → Add batch dim
    Returns:  np.ndarray of shape (1, 224, 224, 3), dtype float32
    """
    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

# ════════════════════════════════════════════════════════════════════
# DECISION EXECUTION
# ════════════════════════════════════════════════════════════════════

def execute_action(label: str, confidence: float):
    """
    Map CNN prediction label to motor + servo commands.

    Args:
        label:      One of 'forward', 'left', 'right', 'stop'
        confidence: Model confidence (0.0 – 1.0)
    """
    if label == "forward":
        steer_center()
        motor_forward(SPEED_CRUISE)

    elif label == "left":
        steer_left()
        motor_forward(SPEED_TURN)

    elif label == "right":
        steer_right()
        motor_forward(SPEED_TURN)

    elif label == "stop":
        motor_stop()
        steer_center()

# ════════════════════════════════════════════════════════════════════
# HUD OVERLAY
# ════════════════════════════════════════════════════════════════════

_LABEL_COLORS = {
    "forward": (0,   255,   0),
    "left":    (255, 165,   0),
    "right":   (0,   165, 255),
    "stop":    (0,     0, 255),
}

def build_hud(frame: np.ndarray, label: str, confidence: float, fps: float) -> np.ndarray:
    """Render AI prediction overlay onto the camera frame."""
    color = _LABEL_COLORS.get(label, (255, 255, 255))

    # Background bar
    cv2.rectangle(frame, (0, 0), (DISPLAY_W, 105), (0, 0, 0), -1)

    # Prediction text
    cv2.putText(
        frame, f"AI:  {label.upper()}  {confidence:.1%}",
        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2,
    )
    cv2.putText(
        frame, f"FPS: {fps:.1f}   THRESHOLD: {CONF_THRESHOLD:.0%}",
        (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
    )

    # Confidence progress bar
    bar_w = int(confidence * (DISPLAY_W - 20))
    cv2.rectangle(frame, (10, 90), (10 + bar_w, 100), color, -1)

    return frame

# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    # ── Hardware Setup ────────────────────────────────────────────
    init_hardware()

    # ── Load AI Model ─────────────────────────────────────────────
    print(f"[AI] Loading model from '{MODEL_PATH}' ...")
    try:
        model = keras.models.load_model(MODEL_PATH)
        print("[AI] Model loaded successfully.")
        model.summary(print_fn=lambda x: None)   # Suppress verbose summary
    except Exception as e:
        print(f"[ERROR] Could not load model: {e}")
        print("        Run 'python src/train_model.py' first to create the model.")
        shutdown_hardware()
        sys.exit(1)

    # ── Camera Init ───────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DISPLAY_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera (ID={CAMERA_ID}).")
        print("        Check: ls /dev/video*")
        shutdown_hardware()
        sys.exit(1)

    print("[CAM] Camera ready.")
    print("[SYS] Autonomous mode starting in 3 seconds — press Ctrl+C to abort.")
    time.sleep(3)
    steer_center()

    # ── Inference Loop ────────────────────────────────────────────
    t_prev = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame read failed — retrying...")
                continue

            # Run CNN inference
            tensor      = preprocess_frame(frame)
            predictions = model.predict(tensor, verbose=0)[0]
            label_idx   = int(np.argmax(predictions))
            confidence  = float(predictions[label_idx])
            label       = CLASSES[label_idx]

            # Act on prediction
            if confidence >= CONF_THRESHOLD:
                execute_action(label, confidence)
            else:
                motor_stop()
                print(f"[AI]  Low confidence ({confidence:.1%}) for '{label}' — holding stop.")

            # FPS calculation
            t_now  = time.time()
            fps    = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev = t_now

            print(f"  ▶  {label:10s}  {confidence:.1%}  |  FPS: {fps:.1f}")

            # Display HUD
            frame = build_hud(frame, label, confidence, fps)
            cv2.imshow("AWS DeepRacer — Autonomous Mode", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[SYS] Manual quit via 'q'.")
                break

    except KeyboardInterrupt:
        print("\n[SYS] Ctrl+C received — shutting down.")

    finally:
        # ── Safe Shutdown ─────────────────────────────────────────
        print("[SYS] Stopping actuators...")
        motor_stop()
        steer_center()
        time.sleep(0.5)
        shutdown_hardware()
        cap.release()
        cv2.destroyAllWindows()
        print("[SYS] Shutdown complete.")


if __name__ == "__main__":
    main()
