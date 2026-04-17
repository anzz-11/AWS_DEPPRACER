#!/usr/bin/env python3
"""
Drive Motor Test — Autonomous Obstacle Avoiding Car
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Platform    : AWS DeepRacer / Raspberry Pi 4
Controller  : PCA9685 I²C PWM (address 0x40)
Motor Chan  : Channel 1 → ESC / L298N ENA

Runs a forward → slower → reverse → stop sequence to
validate the drive motor wiring and PCA9685 connection.

Prerequisites
─────────────
    pip install adafruit-blinka adafruit-circuitpython-pca9685
    sudo raspi-config → Interface Options → I2C → Enable
    sudo i2cdetect -y 1   # Verify 0x40 is visible
"""

import time

# ── Adafruit Hardware Imports ─────────────────────────────────────
try:
    import board
    import busio
    from adafruit_pca9685 import PCA9685
    _HW_AVAILABLE = True
except ImportError:
    _HW_AVAILABLE = False
    print("[WARN] Adafruit libraries not installed — running in DRY-RUN mode.")
    print("       Install: pip install adafruit-blinka adafruit-circuitpython-pca9685")

# ════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════

PCA9685_ADDRESS = 0x40    # Default I²C address
MOTOR_CHANNEL   = 1       # PCA9685 output channel connected to ESC / L298N ENA
PWM_FREQUENCY   = 100     # Hz — suitable for L298N ENA; use 50 Hz for some ESCs

# Throttle values (0.0 = off, 1.0 = full)
SPEED_FAST   = 0.75
SPEED_MEDIUM = 0.50
SPEED_STOP   = 0.0

# ════════════════════════════════════════════════════════════════════
# HARDWARE INIT
# ════════════════════════════════════════════════════════════════════

pca = None

def init_pca():
    global pca
    if not _HW_AVAILABLE:
        return
    try:
        i2c = busio.I2C(board.SCL, board.SDA)
        pca = PCA9685(i2c, address=PCA9685_ADDRESS)
        pca.frequency = PWM_FREQUENCY
        print(f"[HW] PCA9685 connected at 0x{PCA9685_ADDRESS:02X}, PWM = {PWM_FREQUENCY} Hz")
    except Exception as e:
        print(f"[ERROR] PCA9685 init failed: {e}")
        print("        Verify I²C is enabled and PCA9685 is wired correctly.")
        raise SystemExit(1)


def set_motor(throttle: float):
    """
    Set motor speed via PCA9685 duty cycle.

    Args:
        throttle: 0.0 (stopped) to 1.0 (full speed forward).
    """
    throttle = max(0.0, min(1.0, throttle))
    duty     = int(throttle * 0xFFFF)

    if pca:
        pca.channels[MOTOR_CHANNEL].duty_cycle = duty
    else:
        bar = "█" * int(throttle * 20)
        print(f"  [DRY-RUN] Motor throttle: {throttle:.0%}  {bar}")


def motor_stop():
    set_motor(SPEED_STOP)

# ════════════════════════════════════════════════════════════════════
# TEST SEQUENCE
# ════════════════════════════════════════════════════════════════════

print("=" * 50)
print("  AWS DeepRacer — Drive Motor Test")
print(f"  PCA9685 addr: 0x{PCA9685_ADDRESS:02X}  |  Channel: {MOTOR_CHANNEL}")
print("=" * 50)

init_pca()

try:
    print(f"\n[1/4] Forward at {SPEED_FAST:.0%} throttle (2 sec) ...")
    set_motor(SPEED_FAST)
    time.sleep(2)

    print(f"[2/4] Slower forward at {SPEED_MEDIUM:.0%} throttle (2 sec) ...")
    set_motor(SPEED_MEDIUM)
    time.sleep(2)

    print("[3/4] Stopping motor (1 sec) ...")
    motor_stop()
    time.sleep(1)

    print("[4/4] Ramp test: 0% → 100% → 0% over 3 sec ...")
    steps = 20
    for i in range(steps + 1):
        set_motor(i / steps)
        time.sleep(3 / (steps * 2))
    for i in range(steps, -1, -1):
        set_motor(i / steps)
        time.sleep(3 / (steps * 2))

    motor_stop()
    print("\n  [PASS] Drive motor test complete.")

except KeyboardInterrupt:
    print("\n[SYS] Interrupted by user.")

except Exception as e:
    print(f"\n  [FAIL] Test failed: {e}")

finally:
    motor_stop()
    if pca:
        pca.deinit()
        print("[HW] PCA9685 released.")

print("=" * 50)
