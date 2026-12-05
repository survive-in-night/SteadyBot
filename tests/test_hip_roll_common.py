import math
from pathlib import Path

import mujoco
import numpy as np


MODEL = Path("models/steadybot_two_link_wheel_legs.xml")


def _qadr(model, name):
    return model.jnt_qposadr[model.joint(name).id]


def test_common_hip_roll_has_one_motor_equal_hinges_and_hard_limits():
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    assert model.actuator("hip_roll_common_motor").id >= 0
    assert tuple(round(math.degrees(x)) for x in model.joint("left_hip_roll_joint").range) == (-10, 10)
    assert tuple(round(math.degrees(x)) for x in model.joint("right_hip_roll_joint").range) == (-10, 10)
    assert np.allclose(model.joint("left_hip_roll_joint").axis, [1, 0, 0])
    assert np.allclose(model.joint("right_hip_roll_joint").axis, [1, 0, 0])
    assert model.neq == 1
    assert np.allclose(model.eq_data[0, :2], [0, 1])


def test_both_leg_wheel_branches_lean_in_the_same_global_direction():
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    left_id, right_id = model.body("left_wheel").id, model.body("right_wheel").id
    y0 = np.array([data.xpos[left_id, 1], data.xpos[right_id, 1]])
    angle = math.radians(8)
    data.qpos[_qadr(model, "left_hip_roll_joint")] = angle
    data.qpos[_qadr(model, "right_hip_roll_joint")] = angle
    mujoco.mj_forward(model, data)
    delta = np.array([data.xpos[left_id, 1], data.xpos[right_id, 1]]) - y0
    assert np.all(delta > 0) or np.all(delta < 0)
    assert abs(delta[0] - delta[1]) < 1e-9


def test_common_roll_range_has_no_base_to_lower_leg_penetration():
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    forbidden = {
        model.geom("base_collision").id,
        model.geom("left_lower_link_geom").id,
        model.geom("right_lower_link_geom").id,
    }
    for degrees in (-10, -8, 0, 8, 10):
        data = mujoco.MjData(model)
        angle = math.radians(degrees)
        data.qpos[_qadr(model, "left_hip_roll_joint")] = angle
        data.qpos[_qadr(model, "right_hip_roll_joint")] = angle
        mujoco.mj_forward(model, data)
        for contact in data.contact:
            pair = {contact.geom1, contact.geom2}
            assert pair != {model.geom("base_collision").id, model.geom("left_lower_link_geom").id}
            assert pair != {model.geom("base_collision").id, model.geom("right_lower_link_geom").id}
