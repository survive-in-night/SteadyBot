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


def universal_spec():
    root = ET.fromstring(_robot_only_xml())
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
