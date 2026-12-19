"""SteadyBot robot asset definition for MJLab.

The runtime MJCF also contains a demonstration ground, blocks and a ramp.  An
MJLab entity must contain only the robot: terrain and task objects belong to the
manager-based scene so that MuJoCo-Warp can replicate their state per world.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from .hardware import BASE, LEGS, WHEELS, TORQUE, RADIUS, HALF_WIDTH, LINK, ROBOT
import math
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
TORQUE_LIMITS_NM = TORQUE + TORQUE[:3] + (0.,)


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
    def vector(v):
        return " ".join(map(str, v))

    def mass(body, kg, factors=(1., 1., 1.)):
        inertial = body.find("inertial")
        ratio = kg / float(inertial.get("mass"))
        inertial.set("mass", str(kg))
        inertial.set("diaginertia", vector(float(i)*ratio*f for i, f in
                     zip(inertial.get("diaginertia").split(), factors)))

    dims = BASE["size_m"]
    def moments(d):
        x, y, z = d
        return (y*y+z*z, x*x+z*z, x*x+y*y)
    mass(robot_body, BASE["mass_kg"], [a/b for a,b in zip(moments(dims), moments((.22,.18,.18)))])
    cx, cy, cz = BASE["com_from_hip_midpoint_m"]
    robot_body.find("inertial").set("pos", vector((cx, cy, cz - .005)))
    for name in ("base_visual", "base_collision"):
        geom = robot_body.find(f"geom[@name='{name}']")
        geom.set("size", vector(x/2 for x in dims))
        geom.set("pos", "0 0 .05")
    for side in ("left", "right"):
        for name, dynamics in ROBOT["joint_dynamics"].items():
            joint = root.find(f".//joint[@name='{side}_{name}_joint']")
            for key, value in dynamics.items():
                joint.set(key, str(value))
        roll = root.find(f".//joint[@name='{side}_hip_roll_joint']")
        for key in ("armature", "damping"):
            roll.set(key, str(ROBOT["actuator"]["hip_roll_"+key]))
        for part in ("upper", "lower"):
            body = root.find(f".//body[@name='{side}_{part}_leg']")
            mass(body, LEGS[part+"_mass_kg"])
            body.find(f"geom[@name='{side}_{part}_link_geom']").set("size", str(LEGS["link_radius_m"]))
        wheel = root.find(f".//body[@name='{side}_wheel']")
        transverse = (3*RADIUS**2 + 4*HALF_WIDTH**2)/(3*.075**2 + .036**2)
        mass(wheel, WHEELS["mass_kg"], (transverse, (RADIUS/.075)**2, transverse))
        tread = wheel.find(f"geom[@name='{side}_wheel_geom']")
        tread.set("size", vector((RADIUS, HALF_WIDTH)))
        tread.set("friction", vector(WHEELS["friction"]))
    for motor in root.find("actuator").findall("motor"):
        joint = motor.get("joint")
        limit = TORQUE[3 if "roll" in joint else 2 if "wheel" in joint else 1 if "knee" in joint else 0]
        motor.set("ctrlrange", vector((-limit, limit)))
    return ET.tostring(root, encoding="unicode")


HIP_OFFSET = .130
KNEE_OFFSET = .040
AXLE_OFFSET = .042
HALF_TRACK = HIP_OFFSET + KNEE_OFFSET + AXLE_OFFSET
PLANAR_HIPS = {"planar_v3": .125, "planar_v4": LEGS["hip_offset_m"]}
HALF_TRACKS = {"legacy": .132, "offset_v2": HALF_TRACK}
HALF_TRACKS.update({version: hip + .038 for version, hip in PLANAR_HIPS.items()})


def _offset_links(root, geometry):
    """Move the entire planar leg together. Retain the wide v2 for replay."""
    half = BASE["size_m"][1] / 2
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
                      type="cylinder", size=f".012 {(hip-half)/2}",
                      pos=f"0 {sign*(hip+half)/2} .05", euler="90 0 0",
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
    root = ET.fromstring(_robot_only_xml())
    _offset_links(root, "planar_v4")
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def shared_spec():
    from .jump import centered_spec
    return centered_spec(LINK, LEGS["heights_m"][1], knee_max_deg=LEGS["knee_max_deg"])


STEADYBOT_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        XmlActuatorCfg(
            target_names_expr=ACTUATED_JOINT_NAMES,
        ),
    ),
    soft_joint_pos_limit_factor=0.95,
)


def get_steadybot_cfg() -> EntityCfg:
    height = LEGS["heights_m"][1]
    hip = math.acos((height + .05 - RADIUS) / (2 * LINK)) - math.radians(50)
    return EntityCfg(
        spec_fn=shared_spec,
        articulation=STEADYBOT_ARTICULATION,
        sort_actuators=False,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, height),
            joint_pos={name: hip if "_hip_joint" in name else -2*hip if "_knee_joint" in name else 0.
                       for name in OBSERVED_JOINT_NAMES},
            joint_vel={".*": 0.0},
        ),
    )
