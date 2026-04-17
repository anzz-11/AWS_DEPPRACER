#!/usr/bin/env python3
"""
Camera Test — Autonomous Obstacle Avoiding Car
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Platform : AWS DeepRacer / Raspberry Pi 4
Camera   : USB Webcam

Validates that the webcam opens, streams live frames,
and can save snapshots to disk.

Controls
────────
  C = Capture and save a snapshot
  Q = Quit
"""

import os
import time

import cv2

# ════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════

CAMERA_ID  = 0          # Try 1 if 0 fails: ls /dev/video*
FRAME_W    = 640
FRAME_H    = 480
TARGET_FPS = 30
SAVE_DIR   = "captures"

os.makedirs(SAVE_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════════
# CAMERA INITIALIZATION
# ════════════════════════════════════════════════════════════════════

print("=" * 50)
print("  AWS DeepRacer — Camera Test")
print("=" * 50)

cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    print(f"[ERROR] Could not open camera (ID={CAMERA_ID})")
    print("  • Is the webcam physically connected?")
    print("  • Run: ls /dev/video*  to list available devices")
    print("  • Try changing CAMERA_ID to 1")
    raise SystemExit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)

# Read back actual properties (camera may not honour all requests)
actual_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = cap.get(cv2.CAP_PROP_FPS)

print(f"  Camera opened  : device {CAMERA_ID}")
print(f"  Resolution     : {actual_w} × {actual_h} px")
print(f"  Reported FPS   : {actual_fps:.1f}")
print(f"  Snapshot dir   : {SAVE_DIR}/")
print("-" * 50)
print("  Controls: C = Capture   |   Q = Quit")
print("=" * 50)

# ════════════════════════════════════════════════════════════════════
# CAPTURE LOOP
# ════════════════════════════════════════════════════════════════════

frame_count   = 0
capture_count = 0
fps_display   = 0.0
t_prev        = time.time()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame.")
            break

        frame_count += 1

        # Calculate rolling FPS
        t_now       = time.time()
        fps_display = 1.0 / max(t_now - t_prev, 1e-6)
        t_prev      = t_now

        # ── HUD Overlay ───────────────────────────────────────────
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (FRAME_W, 75), (0, 0, 0), -1)

        cv2.putText(
            overlay,
            f"Frame: {frame_count}   Snapshots: {capture_count}   FPS: {fps_display:.1f}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
        )
        cv2.putText(
            overlay,
            f"Resolution: {actual_w}x{actual_h}   Camera ID: {CAMERA_ID}",
            (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
        )
        cv2.putText(
            overlay, "Press C to capture  |  Q to quit",
            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1,
        )

        cv2.imshow("AWS DeepRacer — Camera Test", overlay)

        # ── Key Handling ──────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("c"):
            timestamp = int(time.time())
            fname     = os.path.join(SAVE_DIR, f"snapshot_{timestamp}.jpg")
            cv2.imwrite(fname, frame)
            capture_count += 1
            print(f"  [CAM] Saved snapshot: {fname}")

        elif key == ord("q"):
            break

except KeyboardInterrupt:
    print("\n[SYS] Interrupted by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()

# ════════════════════════════════════════════════════════════════════
# RESULT
# ════════════════════════════════════════════════════════════════════

print("\n" + "=" * 50)
print(f"  Frames captured : {frame_count}")
print(f"  Snapshots saved : {capture_count}")
if frame_count > 0:
    print("  [PASS] Camera is operational.")
else:
    print("  [FAIL] No frames received — check camera connection.")
print("=" * 50)
