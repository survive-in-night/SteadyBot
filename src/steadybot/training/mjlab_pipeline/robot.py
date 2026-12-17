"""SteadyBot robot asset definition for MJLab.

The runtime MJCF also contains a demonstration ground, blocks and a ramp.  An
MJLab entity must contain only the robot: terrain and task objects belong to the
manager-based scene so that MuJoCo-Warp can replicate their state per world.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg


REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
STEADYBOT_XML = REPOSITORY_ROOT / "models" / "steadybot_two_link_wheel_legs.xml"

OBSERVED_JOINT_NAMES = (
    "left_hip_joint",
    "left_knee_joint",
    "left_wheel_joint",
    "left_hip_roll_joint",
    "right_hip_joint",
    "right_knee_joint",
    "right_wheel_joint",
    "right_hip_roll_joint",
)

# Action slot 3 is the single common hip-roll actuator.  Slot 7 remains
# reserved so the actor/runtime contract stays 8D.
ACTUATED_JOINT_NAMES = (
    "left_hip_joint",
    "left_knee_joint",
    "left_wheel_joint",
    "left_hip_roll_joint",
    "right_hip_joint",
    "right_knee_joint",
    "right_wheel_joint",
)
ACTIVE_ACTION_INDICES = (0, 1, 2, 3, 4, 5, 6)
ACTIVE_JOINT_MASK = (1.0,) * 8
ACTION_MASK = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0)
TORQUE_LIMITS_NM = (4.0, 4.0, 2.2, 1.5, 4.0, 4.0, 2.2, 0.0)


def _robot_only_xml() -> str:
    root = ET.parse(STEADYBOT_XML).getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"MJCF has no worldbody: {STEADYBOT_XML}")
    robot_body = next(
        (child for child in worldbody if child.tag == "body" and child.get("name") == "base"),
        None,
    )
    if robot_body is None:
        raise ValueError(f"MJCF has no base body: {STEADYBOT_XML}")
    for child in tuple(worldbody):
        if child is not robot_body:
            worldbody.remove(child)
    # Physics settings belong to SimulationCfg, not to an entity asset.
    option = root.find("option")
    if option is not None:
        root.remove(option)
    return ET.tostring(root, encoding="unicode")


HIP_OFFSET = .130
KNEE_OFFSET = .040
AXLE_OFFSET = .042
HALF_TRACK = HIP_OFFSET + KNEE_OFFSET + AXLE_OFFSET
PLANAR_HIPS = {"planar_v3": .125, "planar_v4": .124}
HALF_TRACKS = {"legacy": .132, "offset_v2": HALF_TRACK}
HALF_TRACKS.update({version: hip + .038 for version, hip in PLANAR_HIPS.items()})


def _offset_links(root, geometry):
    """Move the entire planar leg together. Retain the wide v2 for replay."""
    hip = PLANAR_HIPS.get(geometry, HIP_OFFSET)
    base = root.find(".//body[@name='base']")
    skin = base.find("geom[@name='base_visual']")
    shell = base.find("geom[@name='base_collision']")
    for key in ("pos", "size"):
        shell.set(key, skin.get(key))
    for side, sign in (("left", 1), ("right", -1)):
        def part(tag, name):
            return base.find(f".//{tag}[@name='{side}_{name}']")

        def lateral(element, distance):
            pos = element.get("pos").split()
            pos[1] = str(sign * distance)
            element.set("pos", " ".join(pos))

        lateral(part("body", "hip_roll_carrier"), hip)
        ET.SubElement(base, "geom", name=f"{side}_hip_shaft",
                      type="cylinder", size=f".012 {(hip-.090)/2}",
                      pos=f"0 {sign*(hip+.090)/2} .05", euler="90 0 0",
                      rgba=".48 .5 .54 1", contype="0", conaffinity="0", group="1")
        if geometry in PLANAR_HIPS:
            continue
        lateral(part("body", "lower_leg"), KNEE_OFFSET)
        lateral(part("body", "wheel").find("inertial"), AXLE_OFFSET)
        for name in ("wheel_geom", "wheel_hub"):
            lateral(part("geom", name), AXLE_OFFSET)
        spacer = part("geom", "wheel_axle_spacer")
        lateral(spacer, AXLE_OFFSET / 2)
        spacer.set("size", f".012 {AXLE_OFFSET / 2}")
        # Bearing shafts connect the offset planes. Mass is included in the
        # existing explicit inertials, as for the original axle spacer.
        ET.SubElement(part("body", "upper_leg"), "geom", name=f"{side}_knee_shaft",
                      type="cylinder", size=f".012 {KNEE_OFFSET/2}",
                      pos=f"0 {sign*KNEE_OFFSET/2} 0", euler="90 0 0",
                      rgba=".48 .5 .54 1", contype="0", conaffinity="0", group="1")


def universal_spec(geometry="legacy"):
    root = ET.fromstring(_robot_only_xml())
    if geometry == "offset_v2" or geometry in PLANAR_HIPS:
        _offset_links(root, geometry)
    elif geometry != "legacy":
        raise ValueError(f"Unknown Universal C geometry: {geometry}")
    root.remove(root.find("equality"))
    motors = root.find("actuator")
    motor = motors.find("motor[@name='hip_roll_common_motor']")
    motor.set("name","left_roll_motor")
    ET.SubElement(motors,"motor",dict(motor.attrib,name="right_roll_motor",joint="right_hip_roll_joint"))
    for link in ("upper","lower"):
        for side in ("left","right"):
            name=f"{side}_{link}"
            body=root.find(f".//body[@name='{name}_leg']")
            ET.SubElement(body,"site",name=name+"_imu",pos="0 0 -0.005",size="0.002")
            for tag in ("accelerometer","gyro"):
                ET.SubElement(root.find("sensor"),tag,name=name+"_"+tag,site=name+"_imu")
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def get_steadybot_spec() -> mujoco.MjSpec:
    """Return a fresh robot-only spec suitable for MJLab namespacing."""
    return mujoco.MjSpec.from_string(_robot_only_xml())


STEADYBOT_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        XmlActuatorCfg(
            target_names_expr=ACTUATED_JOINT_NAMES,
        ),
    ),
    soft_joint_pos_limit_factor=0.95,
)


def get_steadybot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_steadybot_spec,
        articulation=STEADYBOT_ARTICULATION,
        sort_actuators=False,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.20856),
            joint_pos={name: 0.0 for name in OBSERVED_JOINT_NAMES},
            joint_vel={".*": 0.0},
        ),
    )
