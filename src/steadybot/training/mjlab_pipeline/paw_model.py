"""Body-IMU-only variants of the planar Universal C asset."""
import json
import math
from pathlib import Path

import mujoco as mj

from .hardware import LEGS, LINK, RADIUS, ROOT, TORQUE
from .jump import centered_spec

TOES = ("front", "inner", "outer")
SIDES = ("left", "right")
PAW_CONFIG = ROOT / "config/paws.json"
SHANK_OFFSET_DEG = 50


def _validate_geometry(base, toe, drop):
    for section in (base, toe):
        for key, value in section.items():
            if key not in ("limits_deg", "azimuth_deg", "pad_size_m") and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{key} must be finite and positive")
    low, high = toe["limits_deg"]
    if low != 0 or not low < toe["rest_deg"] < high < 90:
        raise ValueError("A toe must rest between a horizontal stop and a stop short of 90 degrees")
    front, inner, outer = toe["azimuth_deg"]
    if front != 0 or not 0 < inner < 180 or not -180 < outer < 0:
        raise ValueError("Expected a forward toe and one toe on either side")
    half_hub = base["hub_height_m"] / 2
    height = toe["hinge_height_m"]
    if drop <= half_hub or not max(half_hub, toe["radius_m"]) < height < toe["length_m"]:
        raise ValueError("Pads must support a flat paw without the hub or links striking the floor")
    size = toe["pad_size_m"]
    if len(size) != 3 or any(not math.isfinite(v) or v <= 0 for v in size):
        raise ValueError("pad_size_m requires three positive finite dimensions")
    if not height - toe["radius_m"] < size[2] <= height or size[0] / 2 >= toe["length_m"]:
        raise ValueError("Each flat pad must meet the toe link and clear the hinge")


def _add_paw(shank, side, base, toe, drop):
    # The nominal upper and lower angles are +50 and -100 degrees. The
    # rigid 50-degree mount cancels their sum only at the reference pose.
    # From then on the sole rotates with the lower leg.
    paw = shank.add_body(name=f"{side}_paw", pos=[0, 0, -LINK], euler=[0, SHANK_OFFSET_DEG, 0])
    stem = base["post_radius_m"]
    radius, half_height = base["hub_radius_m"], base["hub_height_m"] / 2
    paw.add_geom(name=f"{side}_paw_post", type=mj.mjtGeom.mjGEOM_CYLINDER,
                 size=[stem, drop / 2, 0], pos=[0, 0, -drop / 2],
                 mass=base["post_mass_kg"], rgba=[.49, .52, .57, 1])
    paw.add_geom(name=f"{side}_paw_hub", type=mj.mjtGeom.mjGEOM_CYLINDER,
                 size=[radius, half_height, 0], pos=[0, 0, -drop],
                 mass=base["hub_mass_kg"], rgba=[.16, .22, .26, 1])
    length = toe["length_m"]
    half_pad = [size / 2 for size in toe["pad_size_m"]]
    pad_z = half_pad[2] - toe["hinge_height_m"]
    for label, angle in zip(TOES, toe["azimuth_deg"], strict=True):
        yaw = angle if side == "right" else -angle
        a = math.radians(yaw)
        name = f"{side}_toe_{label}"
        digit = paw.add_body(name=name, euler=[0, 0, yaw],
                             pos=[radius * math.cos(a), radius * math.sin(a), -drop])
        # Each local X axis points away from the hub. Positive rotation around
        # local Y pitches its pad down, independent of all the other springs.
        digit.add_joint(name=name + "_joint", type=mj.mjtJoint.mjJNT_HINGE,
                        axis=[0, 1, 0], limited=True, range=toe["limits_deg"],
                        springref=toe["rest_deg"], stiffness=toe["stiffness_nm_rad"],
                        damping=toe["damping_nms_rad"], armature=toe["armature_kg_m2"],
                        solref_limit=[.006, 1])
        digit.add_geom(name=name + "_link", type=mj.mjtGeom.mjGEOM_CAPSULE,
                       fromto=[0, 0, 0, length, 0, 0], size=[toe["radius_m"], 0, 0],
                       mass=toe["link_mass_kg"], rgba=[.72, .76, .80, 1])
        # A rigid pad rotates with its toe. At zero pitch its entire bottom
        # face is horizontal and tangent to the floor at the standing pose.
        digit.add_geom(name=name + "_pad", type=mj.mjtGeom.mjGEOM_BOX,
                       pos=[length, 0, pad_z], size=half_pad, mass=toe["pad_mass_kg"],
                       friction=[toe["sliding_friction"], .004, .0001], priority=3,
                       rgba=[.10, .12, .14, 1])


def make_spec(feet=True, floor=True, *, config_path=PAW_CONFIG):
    """Build a fresh training or standalone spec. Motor order follows Universal C."""
    # Initialize MJLab before its asset loader imports our registered tasks.
    import mjlab.tasks  # noqa: F401

    height = LEGS["heights_m"][1]
    spec = centered_spec(LINK, height, dual=True, geometry="planar_v4",
                         knee_max_deg=LEGS["knee_max_deg"], wheel_limit_nm=TORQUE[2])
    spec.modelname = "steadybot_body_imu_" + ("paws" if feet else "wheels")
    for sensor in list(spec.sensors):
        if sensor.name in ("imu_accel", "imu_gyro"):
            continue
        if sensor.type not in (mj.mjtSensor.mjSENS_JOINTPOS, mj.mjtSensor.mjSENS_JOINTVEL) or (
            feet and "_wheel_" in sensor.name
        ):
            spec.delete(sensor)
    for side in SIDES:
        for link in ("upper", "lower"):
            spec.delete(spec.site(f"{side}_{link}_imu"))
    hip_z = spec.body("left_hip_roll_carrier").pos[2]
    root_to_mount = 2 * LINK * math.cos(math.radians(SHANK_OFFSET_DEG)) - hip_z
    if feet:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        base, toe = cfg["base"], cfg["toe"]
        # Match the configured standing height with horizontal toes and all
        # six pads tangent to the floor. No per-frame pose adjustment.
        drop = height - root_to_mount - toe["hinge_height_m"]
        _validate_geometry(base, toe, drop)
        limits = cfg["joint_limits"]
        fold, inward = limits["knee_min_deg"], limits["inward_roll_deg"]
        if not -62 <= fold < 0 or not 0 < inward <= 10:
            raise ValueError("Paw joint limits must stay within the original knee and hip roll travel")
        for pair in list(spec.excludes):
            if pair.bodyname2.endswith("_wheel"):
                spec.delete(pair)
        for side in SIDES:
            spec.delete(spec.actuator(side + "_wheel_motor"))
            spec.delete(spec.body(side + "_wheel"))
            # Keep the inner pads clear of the chassis at deep flexion and
            # clear of the opposite paw when both legs lean inward.
            spec.joint(side + "_knee_joint").range[0] = fold
            roll = spec.joint(side + "_hip_roll_joint")
            if side == "left":
                roll.range[0] = -inward
            else:
                roll.range[1] = inward
            _add_paw(spec.body(side + "_lower_leg"), side, base, toe, drop)
    else:
        # A zero-angle reset lacks the nonzero stance offsets of the wheel task.
        spec.body("base").pos[2] = root_to_mount + RADIUS
    if floor:
        spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE,
                                size=[0, 0, .05], rgba=[.20, .24, .28, 1])
    return spec
