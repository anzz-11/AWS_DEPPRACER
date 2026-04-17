#!/usr/bin/env python3
"""
=============================================================
  Autonomous Car Model Tester — PC + USB Webcam (No Car)
  Tests your trained car_model.h5 live using your webcam.
  Shows predictions, confidence bar, and FPS on screen.
=============================================================
  USAGE:
    1. Put this file in the SAME folder as car_model.h5
    2. Run:  python test_model_pc.py
    3. Point your webcam at different scenes
    4. Watch what command the AI would send to the car
    5. Press Q to quit
=============================================================
"""

import cv2
import numpy as np
import time
import os
import sys

# ── Try importing TensorFlow ──────────────────────────────
try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("ERROR: TensorFlow not installed.")
    print("Run:  pip install tensorflow")
    sys.exit(1)

# ══════════════════════════════════════════════════════════
#  CONFIGURATION — edit these if needed
# ══════════════════════════════════════════════════════════
MODEL_PATH       = "car_model.h5"    # Path to your trained model
CAMERA_ID        = 0                  # 0 = first webcam, try 1 if wrong camera opens
CLASSES          = ["forward", "left", "right", "stop"]
IMG_SIZE         = (224, 224)         # Must match what you trained with
CONF_THRESHOLD   = 0.72               # Min confidence to show a decision (0.0 to 1.0)
WINDOW_W         = 800
WINDOW_H         = 520
# ══════════════════════════════════════════════════════════

# ── Visual config ─────────────────────────────────────────
COLORS = {
    "forward" : (50,  205, 50),    # Green
    "left"    : (0,   165, 255),   # Orange
    "right"   : (255, 165, 0),     # Blue
    "stop"    : (0,   0,   220),   # Red
    "unsure"  : (130, 130, 130),   # Gray
}

ARROWS = {
    "forward" : "▲  FORWARD",
    "left"    : "◄  LEFT",
    "right"   : "►  RIGHT",
    "stop"    : "■  STOP",
    "unsure"  : "?  UNSURE",
}

# ── Load model ────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"\nERROR: Model file not found: '{MODEL_PATH}'")
        print("Make sure car_model.h5 is in the same folder as this script.")
        sys.exit(1)
    print(f"Loading model: {MODEL_PATH} ...")
    try:
        model = keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")
        model.summary()
        return model
    except Exception as e:
        print(f"ERROR loading model: {e}")
        sys.exit(1)

# ── Preprocess a frame for the model ─────────────────────
def preprocess(frame):
    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

# ── Draw the full HUD overlay ─────────────────────────────
def draw_hud(frame, label, confidence, all_probs, fps, frame_count):
    h, w = frame.shape[:2]

    # ── Decide color based on confidence ──────────────────
    if confidence < CONF_THRESHOLD:
        display_label = "unsure"
    else:
        display_label = label
    color = COLORS[display_label]

    # ── Top black bar ──────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, 110), (0, 0, 0), -1)

    # ── Main prediction text ───────────────────────────────
    arrow_text = ARROWS[display_label]
    cv2.putText(frame, arrow_text, (20, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3, cv2.LINE_AA)

    # ── Confidence percentage ──────────────────────────────
    conf_text = f"{confidence:.1%} confidence"
    cv2.putText(frame, conf_text, (20, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

    # ── FPS and frame count ────────────────────────────────
    info_text = f"FPS: {fps:.1f}   Frame: {frame_count}   Threshold: {CONF_THRESHOLD:.0%}"
    cv2.putText(frame, info_text, (w - 390, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    # ── Confidence bar (main) ──────────────────────────────
    bar_x, bar_y, bar_h = 20, 100, 8
    bar_max_w = w - 40
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_max_w, bar_y + bar_h),
                  (50, 50, 50), -1)
    fill_w = int(confidence * bar_max_w)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                  color, -1)

    # ── Threshold marker on bar ────────────────────────────
    thresh_x = bar_x + int(CONF_THRESHOLD * bar_max_w)
    cv2.line(frame, (thresh_x, bar_y - 4), (thresh_x, bar_y + bar_h + 4),
             (255, 255, 255), 2)

    # ── Bottom panel: all class probabilities ──────────────
    panel_h = 130
    cv2.rectangle(frame, (0, h - panel_h), (w, h), (15, 15, 15), -1)

    bar_section_w = w // len(CLASSES)
    for i, cls in enumerate(CLASSES):
        prob = float(all_probs[i])
        cls_color = COLORS[cls]
        bx = i * bar_section_w + 15
        bw = bar_section_w - 30
        max_bar_h = 70

        # Background track
        cv2.rectangle(frame,
                      (bx, h - panel_h + 10),
                      (bx + bw, h - panel_h + 10 + max_bar_h),
                      (40, 40, 40), -1)

        # Filled portion
        fill = int(prob * max_bar_h)
        cv2.rectangle(frame,
                      (bx, h - panel_h + 10 + max_bar_h - fill),
                      (bx + bw, h - panel_h + 10 + max_bar_h),
                      cls_color if cls == label else (80, 80, 80), -1)

        # Highlight the winning class
        if cls == label:
            cv2.rectangle(frame,
                          (bx - 2, h - panel_h + 8),
                          (bx + bw + 2, h - panel_h + 12 + max_bar_h),
                          cls_color, 2)

        # Class name
        cv2.putText(frame, cls.upper(), (bx + 4, h - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # Probability number
        cv2.putText(frame, f"{prob:.0%}", (bx + 4, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    cls_color if cls == label else (130, 130, 130), 1, cv2.LINE_AA)

    # ── Warning if below threshold ─────────────────────────
    if confidence < CONF_THRESHOLD:
        cv2.putText(frame, "LOW CONFIDENCE — car would STOP",
                    (20, h - panel_h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 255), 1, cv2.LINE_AA)

    return frame

# ── Main loop ─────────────────────────────────────────────
def main():
    print("\n" + "=" * 55)
    print("  Autonomous Car Model Tester — PC + Webcam")
    print("=" * 55)

    model = load_model()

    # Open webcam
    print(f"\nOpening camera {CAMERA_ID} ...")
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_H)

    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {CAMERA_ID}")
        print("Try changing CAMERA_ID = 1 at the top of this script.")
        sys.exit(1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened: {actual_w}x{actual_h}")
    print("\nControls:")
    print("  Q  — Quit")
    print("  S  — Save current frame + prediction as screenshot")
    print("  +  — Increase confidence threshold")
    print("  -  — Decrease confidence threshold")
    print("\nPoint the camera at different scenes to test predictions.\n")

    t_prev      = time.time()
    frame_count = 0
    save_count  = 0

    # Warm up model with a dummy input (first inference is slow)
    print("Warming up model...")
    dummy = np.zeros((1, *IMG_SIZE, 3), dtype="float32")
    model.predict(dummy, verbose=0)
    print("Ready!\n")

    global CONF_THRESHOLD

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame. Check webcam connection.")
            break

        frame_count += 1

        # ── Run prediction ─────────────────────────────────
        input_tensor = preprocess(frame)
        preds        = model.predict(input_tensor, verbose=0)[0]
        idx          = int(np.argmax(preds))
        confidence   = float(preds[idx])
        label        = CLASSES[idx]

        # ── Compute FPS ────────────────────────────────────
        now    = time.time()
        fps    = 1.0 / max(now - t_prev, 1e-6)
        t_prev = now

        # ── Print to terminal ──────────────────────────────
        bar = "█" * int(confidence * 20) + "░" * (20 - int(confidence * 20))
        status = "✓" if confidence >= CONF_THRESHOLD else "✗ LOW"
        print(f"\r  {label:8s}  [{bar}] {confidence:.1%}  {status}   FPS:{fps:.1f}  ", end="")

        # ── Draw HUD on frame ──────────────────────────────
        display = frame.copy()
        display = draw_hud(display, label, confidence, preds, fps, frame_count)

        cv2.imshow("Autonomous Car — Model Tester (Q to quit)", display)

        # ── Key handling ───────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:   # Q or ESC
            break

        elif key == ord('s'):              # Save screenshot
            fname = f"prediction_{label}_{save_count:03d}.jpg"
            cv2.imwrite(fname, display)
            save_count += 1
            print(f"\n  Saved: {fname}")

        elif key == ord('+') or key == ord('='):
            CONF_THRESHOLD = min(0.99, CONF_THRESHOLD + 0.05)
            print(f"\n  Threshold → {CONF_THRESHOLD:.0%}")

        elif key == ord('-'):
            CONF_THRESHOLD = max(0.10, CONF_THRESHOLD - 0.05)
            print(f"\n  Threshold → {CONF_THRESHOLD:.0%}")

    # ── Cleanup ────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n\nDone!  Tested {frame_count} frames.")
    if save_count > 0:
        print(f"Saved {save_count} screenshots.")

if __name__ == "__main__":
    main()
