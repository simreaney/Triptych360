"""Print live SpaceMouse values. Run: python tools/check_spacemouse.py"""
import time

import pyspacemouse

with pyspacemouse.open() as device:
    print("Move the SpaceMouse. Press Ctrl+C to stop.")
    while True:
        s = device.read()
        print(f"x {s.x:+.2f}  y {s.y:+.2f}  z {s.z:+.2f}  roll {s.roll:+.2f}  pitch {s.pitch:+.2f}  yaw {s.yaw:+.2f}", end="\r")
        time.sleep(0.01)
