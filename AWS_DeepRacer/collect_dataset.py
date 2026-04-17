#!/usr/bin/env python3
"""
Dataset Collection Tool — Autonomous Obstacle Avoiding Car
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Platform : AWS DeepRacer / Raspberry Pi 4
Camera   : USB Webcam (640×480)

Drive the car manually and press keys to label each scene.
The tool auto-captures frames at CAPTURE_FPS per second
as long as a label key is held active.

Controls
────────
  F = FORWARD   L = LEFT   R = RIGHT   S = STOP
  X = Pause     Q = Quit
"""

import os
import time

import cv2

# ════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════

DATASET_DIR = "dataset"
CLASSES     = ["forward", "left", "right", "stop"]
IMG_SIZE    = (224, 224)    # Must match CNN input size in train_model.py
CAPTURE_FPS = 8             # Auto-capture rate per active label (frames/sec)

CAMERA_ID   = 0             # 0 = first USB camera (try 1 if this fails)
FRAME_W     = 640
FRAME_H     = 480

# Minimum recommended images per class for reliable training
MIN_IMAGES_PER_CLASS = 200

# ════════════════════════════════════════════════════════════════════
# DIRECTORY SETUP
# ════════════════════════════════════════════════════════════════════

for cls in CLASSES:
    os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)

# ════════════════════════════════════════════════════════════════════
# CAMERA INITIALIZATION
# ════════════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(CAMERA_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

if not cap.isOpened():
    print(f"[ERROR] Cannot open camera (ID={CAMERA_ID})")
    print("        Check: ls /dev/video*")
    raise SystemExit(1)

# ════════════════════════════════════════════════════════════════════
# COUNT EXISTING IMAGES
# ════════════════════════════════════════════════════════════════════

count: dict[str, int] = {}
for cls in CLASSES:
    existing = [
        f for f in os.listdir(os.path.join(DATASET_DIR, cls))
        if f.endswith(".jpg")
    ]
    count[cls] = len(existing)

# ════════════════════════════════════════════════════════════════════
# CAPTURE LOOP
# ════════════════════════════════════════════════════════════════════

current_label: str | None = None
last_capture  = time.time()
interval      = 1.0 / CAPTURE_FPS

print("=" * 55)
print("  AWS DeepRacer — Dataset Collection Tool")
print("=" * 55)
print("  F = Forward   L = Left   R = Right   S = Stop")
print("  X = Pause     Q = Quit")
print(f"  Output dir   : {DATASET_DIR}/")
print(f"  Capture rate : {CAPTURE_FPS} FPS per label")
print(f"  Image size   : {IMG_SIZE[0]}×{IMG_SIZE[1]} px")
print("-" * 55)
print(f"  Current counts: {count}")
print("=" * 55)

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARN] Frame read failed — retrying...")
        continue

    now = time.time()

    # ── Auto-capture at CAPTURE_FPS rate ──────────────────────────
    if current_label and (now - last_capture) >= interval:
        save_path = os.path.join(
            DATASET_DIR, current_label,
            f"{current_label}_{count[current_label]:05d}.jpg",
        )
        resized = cv2.resize(frame, IMG_SIZE)
        cv2.imwrite(save_path, resized)
        count[current_label] += 1
        last_capture = now

    # ── HUD Overlay ───────────────────────────────────────────────
    display = frame.copy()

    # Status bar background
    cv2.rectangle(display, (0, 0), (FRAME_W, 95), (0, 0, 0), -1)

    # Active label
    label_text = f"LABEL: {current_label.upper() if current_label else 'NONE — press F/L/R/S'}"
    color      = (0, 255, 0) if current_label else (0, 80, 255)
    cv2.putText(display, label_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Per-class counts
    count_text = "  |  ".join([f"{k[0].upper()}: {v}" for k, v in count.items()])
    cv2.putText(display, count_text, (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Key hint
    cv2.putText(display, "F=Fwd  L=Left  R=Right  S=Stop  X=Pause  Q=Quit",
                (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

    cv2.imshow("AWS DeepRacer — Dataset Collection", display)

    # ── Key Handling ──────────────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF

    if key == ord("f"):
        current_label = "forward"
        print(f"  ▶  Recording: FORWARD  (total: {count['forward']})")
    elif key == ord("l"):
        current_label = "left"
        print(f"  ◀  Recording: LEFT     (total: {count['left']})")
    elif key == ord("r"):
        current_label = "right"
        print(f"  ▶  Recording: RIGHT    (total: {count['right']})")
    elif key == ord("s"):
        current_label = "stop"
        print(f"  ■  Recording: STOP     (total: {count['stop']})")
    elif key == ord("x"):
        current_label = None
        print("  ‖  Collection PAUSED")
    elif key == ord("q"):
        break

# ════════════════════════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════════════════════════

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 55)
print("  Collection Complete")
print("=" * 55)
total = sum(count.values())
for cls, n in count.items():
    status = "✓" if n >= MIN_IMAGES_PER_CLASS else "⚠ NEED MORE"
    print(f"  {cls.capitalize():10s}: {n:5d} images  {status}")
print(f"  {'Total':10s}: {total:5d} images")
print(f"\n  Minimum recommended: {MIN_IMAGES_PER_CLASS} images per class")

if min(count.values()) < MIN_IMAGES_PER_CLASS:
    print("\n  [WARN] Some classes have fewer than the recommended minimum.")
    print("         Collect more data for those classes before training.")
else:
    print("\n  [OK] All classes meet the minimum. Ready to train!")
    print("       Run: python src/train_model.py")

print("=" * 55)
