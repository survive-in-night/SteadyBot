import itertools
import json

import mujoco as mj
import numpy as np
import pytest

from steadybot.training.mjlab_pipeline.hardware import LEGS, ROBOT
from steadybot.training.mjlab_pipeline.paw_model import PAW_CONFIG, SIDES, TOES, make_spec


@pytest.mark.parametrize("feet, motors", [(True, 6), (False, 8)])
def test_body_imu_and_only_motor_encoders(feet, motors):
    model = make_spec(feet).compile()
    assert model.nu == motors
    assert model.nsensor == motors * 2 + 2
    imu = model.site("imu_site").id
    assert model.site_bodyid[imu] == model.body("base").id
    for kind, name in [(mj.mjtSensor.mjSENS_GYRO, "imu_gyro"), (mj.mjtSensor.mjSENS_ACCELEROMETER, "imu_accel")]:
        idx = model.sensor(name).id
        assert model.sensor_type[idx] == kind
        assert model.sensor_objid[idx] == imu
    for sensor in (mj.mjtSensor.mjSENS_JOINTPOS, mj.mjtSensor.mjSENS_JOINTVEL):
        assert set(model.sensor_objid[model.sensor_type == sensor]) == set(model.actuator_trnid[:, 0])
    assert all("imu" not in model.site(i).name or i == imu for i in range(model.nsite))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert all(c.dist >= -1e-8 for c in data.contact)
    if feet:
        assert all("wheel" not in model.body(i).name for i in range(model.nbody))
    else:
        for side in SIDES:
            wheel = model.geom(f"{side}_wheel_geom").id
            assert abs(data.geom_xpos[wheel, 2] - model.geom_size[wheel, 0]) < 1e-8


def _toes(model):
    return [model.joint(f"{side}_toe_{toe}_joint").id for side in SIDES for toe in TOES]


def test_rigid_mount_and_three_flat_pads():
    toe_cfg = json.loads(PAW_CONFIG.read_text(encoding="utf-8"))["toe"]
    model = make_spec().compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert data.qpos[2] == pytest.approx(LEGS["heights_m"][1])
    for side in SIDES:
        paw = model.body(f"{side}_paw").id
        shank = model.body(f"{side}_lower_leg").id
        assert model.body_parentid[paw] == shank and model.body_jntnum[paw] == 0
        center = data.geom(f"{side}_paw_hub").xpos
        for toe, yaw in zip(TOES, (0, 120, -120), strict=True):
            pad = model.geom(f"{side}_toe_{toe}_pad").id
            x, y, z = data.geom_xpos[pad] - center
            assert np.degrees(np.arctan2(y, x)) == pytest.approx(yaw if side == "right" else -yaw)
            assert model.geom_type[pad] == mj.mjtGeom.mjGEOM_BOX
            np.testing.assert_allclose(2 * model.geom_size[pad], toe_cfg["pad_size_m"])
            assert np.hypot(x, y) == pytest.approx(model.geom(f"{side}_paw_hub").size[0] + toe_cfg["length_m"])
            assert z == pytest.approx(model.geom_size[pad, 2] - toe_cfg["hinge_height_m"])
            corners = np.array([(a, b, -1) for a, b in itertools.product((-1, 1), repeat=2)])
            world = data.geom_xpos[pad] + (corners * model.geom_size[pad]) @ data.geom_xmat[pad].reshape(3, 3).T
            np.testing.assert_allclose(world[:, 2], 0, atol=1e-8)
            assert data.geom(f"{side}_toe_{toe}_link").xpos[2] > toe_cfg["radius_m"]


def test_toes_relax_in_air_and_flatten_independently_on_contact():
    model = make_spec().compile()
    data = mj.MjData(model)
    joints = _toes(model)
    passive = model.jnt_qposadr[joints]
    motors = model.actuator_trnid[:, 0]
    assert not set(joints).intersection(motors)
    np.testing.assert_allclose(np.degrees(model.qpos_spring[passive]), 25)
    np.testing.assert_allclose(np.degrees(model.jnt_range[joints]), [[0, 40]] * 6)
    # Hold the trunk and six actuated joints in a fixture. The toes only feel
    # their own springs, gravity, joint stops and the floor.
    for lift in [np.full(200, .08), np.linspace(.08, 0, 400), np.zeros(200)]:
        for offset in lift:
            data.qpos[:7] = model.qpos0[:7]
            data.qpos[2] += offset
            data.qvel[:6] = 0
            data.qpos[model.jnt_qposadr[motors]] = 0
            data.qvel[model.jnt_dofadr[motors]] = 0
            mj.mj_step(model, data)
        if offset:
            assert data.ncon == 0
            np.testing.assert_allclose(np.degrees(data.qpos[passive]), 25, atol=1)
    pads = {model.geom(f"{s}_toe_{toe}_pad").id for s in SIDES for toe in TOES}
    assert {g for c in data.contact for g in c.geom if g != model.geom("floor").id} == pads
    assert np.abs(np.degrees(data.qpos[passive])).max() < 1
    # Deflect just one toe while clear of the ground.
    data.qpos[2] += .10
    data.qpos[passive] = model.qpos_spring[passive]
    data.qpos[passive[0]] = 0
    data.qvel[:] = 0
    mj.mj_forward(model, data)
    torques = data.qfrc_passive[model.jnt_dofadr[joints]]
    assert torques[0] > 0
    assert np.allclose(torques[1:], 0)


def test_paws_clear_chassis_and_each_other_through_sampled_travel():
    model = make_spec(floor=False).compile()
    assert "floor" not in {model.geom(i).name for i in range(model.ngeom)}
    data = mj.MjData(model)
    joints = model.actuator_trnid[:, 0]
    indices = model.jnt_qposadr[joints]
    toes = model.jnt_qposadr[_toes(model)]
    for hip, knee, roll, toe in itertools.product(
        np.linspace(*model.jnt_range[joints[0]], 6), np.linspace(*model.jnt_range[joints[1]], 16),
        np.linspace(*model.jnt_range[joints[2]], 5), np.radians([0, 25, 40]),
    ):
        data.qpos[indices] = [hip, knee, roll, hip, knee, -roll]
        data.qpos[toes] = toe
        mj.mj_forward(model, data)
        assert data.ncon == 0, np.degrees([hip, knee, roll, toe])
    # Include every combination of individual hard stops, including asymmetric
    # leg and toe configurations, without assuming joint order in the file.
    for stops in np.ndindex(*(2,) * len(data.qpos[7:])):
        data.qpos[7:] = model.jnt_range[np.arange(1, model.njnt), stops]
        mj.mj_forward(model, data)
        assert data.ncon == 0, stops


def test_nominal_motor_preload_supports_free_trunk():
    model = make_spec().compile()
    data = mj.MjData(model)
    joints = model.actuator_trnid[:, 0]
    mit = ROBOT["mit_mode"]
    kp, kd = (np.array([mit[k][key] for k in ("hip", "knee", "roll")] * 2) for key in ("kp", "kd"))
    for _ in range(round(1 / model.opt.timestep)):
        data.ctrl[:] = ([0, 1.1, 0] * 2 - kp * data.qpos[model.jnt_qposadr[joints]]
                        - kd * data.qvel[model.jnt_dofadr[joints]])
        mj.mj_step(model, data)
    assert abs(data.qpos[2] - model.qpos0[2]) < .005
    assert abs(data.qpos[3]) > np.cos(np.radians(2) / 2)
    pads = {model.geom(f"{s}_toe_{toe}_pad").id for s in SIDES for toe in TOES}
    assert {g for c in data.contact for g in c.geom if g in pads} == pads


def test_custom_spring_and_invalid_stops(tmp_path):
    cfg = json.loads(PAW_CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "paws.json"
    cfg["toe"]["rest_deg"] = 18
    path.write_text(json.dumps(cfg), encoding="utf-8")
    model = make_spec(config_path=path).compile()
    np.testing.assert_allclose(np.degrees(model.qpos_spring[model.jnt_qposadr[_toes(model)]]), 18)
    cfg["toe"]["limits_deg"] = [0, 90]
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="90 degrees"):
        make_spec(config_path=path)


def test_custom_pad_dimensions_and_connection(tmp_path):
    cfg = json.loads(PAW_CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "paws.json"
    cfg["toe"]["pad_size_m"] = [.024, .020, .008]
    path.write_text(json.dumps(cfg), encoding="utf-8")
    model = make_spec(config_path=path).compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    pad = model.geom("right_toe_front_pad").id
    np.testing.assert_allclose(model.geom_size[pad], [.012, .010, .004])
    assert data.geom_xpos[pad, 2] == pytest.approx(.004)
    cfg["toe"]["pad_size_m"][2] = .002
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="meet the toe link"):
        make_spec(config_path=path)
