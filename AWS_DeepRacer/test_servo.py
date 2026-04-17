#!/usr/bin/env python3
"""
Steering Servo Test — Autonomous Obstacle Avoiding Car
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Platform    : AWS DeepRacer / Raspberry Pi 4
Controller  : PCA9685 I²C PWM (address 0x40)
Servo Chan  : Channel 0 → Front steering servo (50 Hz)

Sweeps the steering servo through center → left → center →
right → full range to validate physical movement and PWM timing.

Prerequisites
─────────────
    pip install adafruit-blinka adafruit-circuitpython-pca9685 adafruit-circuitpython-motor
    sudo raspi-config → Interface Options → I2C → Enable
    sudo i2cdetect -y 1   # Verify 0x40 is visible
"""

import time

# ── Adafruit Hardware Imports ─────────────────────────────────────
try:
    import board
    import busio
    from adafruit_motor import servo as adafruit_servo
    from adafruit_pca9685 import PCA9685
    _HW_AVAILABLE = True
except ImportError:
    _HW_AVAILABLE = False
    print("[WARN] Adafruit libraries not installed — running in DRY-RUN mode.")
    print("       Install: pip install adafruit-blinka adafruit-circuitpython-pca9685 adafruit-circuitpython-motor")

# ════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════

PCA9685_ADDRESS  = 0x40      # Default I²C address
SERVO_CHANNEL    = 0         # PCA9685 channel connected to servo signal wire
SERVO_MIN_PULSE  = 500       # Pulse width (µs) at 0°
SERVO_MAX_PULSE  = 2500      # Pulse width (µs) at 180°

# Steering angle positions (degrees)
SERVO_CENTER_DEG = 90        # Straight ahead
SERVO_LEFT_DEG   = 60        # 30° left of center
SERVO_RIGHT_DEG  = 120       # 30° right of center
SERVO_FULL_LEFT  = 45        # Maximum left limit
SERVO_FULL_RIGHT = 135       # Maximum right limit

MOVE_DELAY = 0.5             # Seconds to hold each position

# ════════════════════════════════════════════════════════════════════
# HARDWARE INIT
# ════════════════════════════════════════════════════════════════════

pca   = None
servo = None

def init_pca():
    global pca, servo
    if not _HW_AVAILABLE:
        return
    try:
        i2c   = busio.I2C(board.SCL, board.SDA)
        pca   = PCA9685(i2c, address=PCA9685_ADDRESS)
        pca.frequency = 50    # Servo standard: 50 Hz

        servo = adafruit_servo.Servo(
            pca.channels[SERVO_CHANNEL],
            min_pulse=SERVO_MIN_PULSE,
            max_pulse=SERVO_MAX_PULSE,
        )
        print(f"[HW] PCA9685 connected at 0x{PCA9685_ADDRESS:02X}, 50 Hz")
        print(f"[HW] Servo on channel {SERVO_CHANNEL}  "
              f"(pulse {SERVO_MIN_PULSE}–{SERVO_MAX_PULSE} µs)")
    except Exception as e:
        print(f"[ERROR] PCA9685 init failed: {e}")
        print("        Verify I²C is enabled and wiring is correct.")
        raise SystemExit(1)


def set_angle(degrees: float, label: str = ""):
    """
    Move servo to the specified angle in degrees (0°–180°).

    Args:
        degrees : Target angle. 90° = center, <90° = left, >90° = right.
        label   : Optional description printed to console.
    """
    degrees = float(max(SERVO_FULL_LEFT, min(SERVO_FULL_RIGHT, degrees)))
    tag     = f"  ({label})" if label else ""

    if servo:
        servo.angle = degrees
    else:
        offset = degrees - SERVO_CENTER_DEG
        arrow  = "←" if offset < 0 else ("→" if offset > 0 else "↑")
        print(f"  [DRY-RUN] Servo → {degrees:.0f}°  {arrow}{tag}")

    if label:
        print(f"  → {degrees:.0f}°  {label}")
    time.sleep(MOVE_DELAY)

# ════════════════════════════════════════════════════════════════════
# TEST SEQUENCE
# ════════════════════════════════════════════════════════════════════

print("=" * 50)
print("  AWS DeepRacer — Steering Servo Test")
print(f"  PCA9685 addr : 0x{PCA9685_ADDRESS:02X}  |  Channel : {SERVO_CHANNEL}")
print(f"  Servo range  : {SERVO_FULL_LEFT}° – {SERVO_FULL_RIGHT}°  (center = {SERVO_CENTER_DEG}°)")
print("=" * 50)

init_pca()

try:
    print("\n[1/4] Center (straight ahead) ...")
    set_angle(SERVO_CENTER_DEG, "CENTER")
    time.sleep(1)

    print("[2/4] Steer LEFT ...")
    set_angle(SERVO_LEFT_DEG, "LEFT")
    set_angle(SERVO_CENTER_DEG, "CENTER")

    print("[3/4] Steer RIGHT ...")
    set_angle(SERVO_RIGHT_DEG, "RIGHT")
    set_angle(SERVO_CENTER_DEG, "CENTER")

    print("[4/4] Full range sweep ...")
    sweep_steps = [SERVO_FULL_LEFT, 60, 75, SERVO_CENTER_DEG, 105, 120, SERVO_FULL_RIGHT]
    for angle in sweep_steps:
        set_angle(angle)

    print("\n  Sweep back to center ...")
    set_angle(SERVO_CENTER_DEG, "CENTER")

    print("\n  [PASS] Steering servo test complete.")
    print("         Confirm the servo arm moved smoothly through all positions.")

except KeyboardInterrupt:
    print("\n[SYS] Interrupted by user.")

except Exception as e:
    print(f"\n  [FAIL] Test failed: {e}")

finally:
    set_angle(SERVO_CENTER_DEG)    # Always return to safe center position
    if pca:
        pca.deinit()
        print("[HW] PCA9685 released.")

print("=" * 50)
