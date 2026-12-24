"""Shared robot hardware. Loaded once at process start, including GPU workers."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ROBOT = json.loads((ROOT / "config/robot.json").read_text(encoding="utf-8"))
BASE, LEGS, WHEELS, LIMITS = (ROBOT[k] for k in ("base", "legs", "wheels", "limits"))
RADIUS = WHEELS["radius_m"]
HALF_WIDTH = WHEELS["width_m"] / 2
LINK = LEGS["link_m"]
HEIGHT_OFFSET = RADIUS - .05
TORQUE = (LIMITS["hip_nm"], LIMITS["knee_nm"], ROBOT["mit_mode"]["wheel"]["torque_limit_nm"],
          ROBOT["actuator"]["hip_roll_torque_limit_nm"])
SPEED = (LIMITS["leg_rad_s"], LIMITS["leg_rad_s"], LIMITS["wheel_rad_s"], LIMITS["roll_rad_s"])
SPEED = tuple(map(float, SPEED))
TORQUE = tuple(map(float, TORQUE))
POWER = tuple(float(LIMITS["mechanical_power_w"][k]) for k in ("hip", "knee", "wheel", "roll"))
if not 0 < LEGS["knee_pad"]["inset_m"] < LEGS["link_radius_m"]:
    raise ValueError("Invalid knee pad inset")
for value in (*POWER, LEGS["knee_pad"]["friction"], *TORQUE, *SPEED, LINK, RADIUS, HALF_WIDTH, BASE["mass_kg"], *BASE["size_m"],
              WHEELS["mass_kg"], LEGS["upper_mass_kg"], LEGS["lower_mass_kg"], LEGS["link_radius_m"]):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("config/robot.json requires positive finite masses, dimensions and limits")
if len(BASE["size_m"]) != 3 or len(BASE["com_from_hip_midpoint_m"]) != 3 or any(
    abs(v - center) >= size / 2 for v, center, size in zip(BASE["com_from_hip_midpoint_m"], (0, 0, 0), BASE["size_m"])
):
    raise ValueError("Body COM must be inside the chassis")
if LEGS["hip_offset_m"] <= BASE["size_m"][1]/2 + LEGS["link_radius_m"]:
    raise ValueError("Insufficient clearance between hip and chassis")
if not 0 < LEGS["knee_max_deg"] <= 100 or any(
    not 0 < (h - HEIGHT_OFFSET) / (2 * LINK) <= 1 for h in LEGS["heights_m"]
):
    raise ValueError("Unreachable stance or knee limit")
