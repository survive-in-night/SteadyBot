"""Clearance checks on the assembled Universal C robot, including visual parts."""

import math
from itertools import product

import mujoco as mj
import numpy as np
import pytest


def check_clearance(model, prefix=""):
    """Conservative separating planes, valid between sampled joint angles too."""
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    def geom(name):
        return model.geom(prefix + name)

    shell = geom("base_collision")
    for field in ("pos", "size"):
        np.testing.assert_allclose(
            getattr(shell, field), getattr(geom("base_visual"), field)
        )
    for side, sign in (("left", 1), ("right", -1)):

        def part(name):
            return geom(side + "_" + name)

        def y(g):
            return sign * data.geom_xpos[g.id, 1]

        def joint(name):
            return model.joint(prefix + side + "_" + name + "_joint")

        roll = max(abs(joint("hip_roll").range))
        assert roll <= math.radians(10.01)
        for name in ("hip", "knee", "wheel"):
            np.testing.assert_allclose(joint(name).axis, [0, 1, 0])
        np.testing.assert_allclose(joint("hip_roll").axis, [1, 0, 0])
        upper, lower = part("upper_link_geom"), part("lower_link_geom")
        hip, knee = part("hip_pivot_visual"), part("knee_pivot_visual")
        tire, hub = part("wheel_geom"), part("wheel_hub")
        assert abs(y(tire) - 0.212) < 1e-8
        # Hip, knee and wheel rotations preserve all lateral intervals in the
        # roll frame. A cylinder's half-length is its lateral extent here.
        for g in (hip, knee, tire, hub, part("wheel_axle_spacer"), part("knee_shaft")):
            assert abs(data.geom_xmat[g.id, 5]) > 0.999999
        for g in (upper, lower):
            assert abs(data.geom_xmat[g.id, 5]) < 1e-8
        outer = max(y(upper) + upper.size[0], y(hip) + hip.size[1])
        inner = min(y(lower) - lower.size[0], y(knee) - knee.size[1])
        assert inner - outer >= 0.005
        rim = min(y(g) - g.size[1] for g in (tire, hub))
        assert rim - max(y(lower) + lower.size[0], y(knee) + knee.size[1]) >= 0.005
        axle = part("wheel_axle_spacer")
        assert y(axle) - axle.size[1] - outer >= 0.005
        # Shafts join their own pivots. Non-mating shafts remain separated
        # along each 140 mm link regardless of folding.
        np.testing.assert_allclose([upper.size[1], lower.size[1]], [0.070, 0.070])
        length = 2 * upper.size[1]
        shaft = part("knee_shaft")
        assert (
            length - shaft.size[0] - max(hip.size[0], tire.size[0], axle.size[0])
            >= 0.005
        )
        assert (
            inner
            - (
                y(part("hip_shaft"))
                + part("hip_shaft").size[1]
                + part("hip_shaft").size[0] * math.sin(roll)
            )
            >= 0.005
        )
        # Shell projection onto the rolled axle axis. The corner sensors
        # and camera lie within its lateral/vertical rectangle.
        np.testing.assert_allclose(
            data.geom_xpos[shell.id, 2], data.xanchor[joint("hip_roll").id, 2]
        )
        for g in (geom("front_camera_visual"), part("lidar_visual")):
            assert abs(y(g)) + g.size[0] <= shell.size[1]
            assert abs(g.pos[2] - shell.pos[2]) + g.size[0] <= shell.size[2]
        # Rotate about the actual hip pivot, offset from the body origin.
        pivot = sign * data.xanchor[joint("hip_roll").id, 1]
        bound = (
            pivot
            + (shell.size[1] - pivot) * math.cos(roll)
            + shell.size[2] * math.sin(roll)
        )
        nearest = min(
            y(upper) - upper.size[0], y(hip) - hip.size[1], y(shaft) - shaft.size[1]
        )
        assert nearest - bound >= 0.005
        data.joint(prefix + side + "_hip_roll_joint").qpos[0] = -sign * roll
        mj.mj_forward(model, data)
        assert mj.mj_geomDistance(model, data, shell.id, upper.id, 0.3, None) >= 0.005
        mj.mj_resetData(model, data)
        mj.mj_forward(model, data)
        # Even independently folded legs stay on opposite sides of the
        # sagittal plane, using the full extended leg plus the tire radius.
        assert nearest - (2 * length + tire.size[0]) * math.sin(roll) >= 0.005


def sweep(model, prefix=""):
    data = mj.MjData(model)
    angles = []
    for name in ("hip_roll", "hip", "knee"):
        limits = np.rad2deg(model.joint(prefix + "left_" + name + "_joint").range)
        angles.append(np.deg2rad(np.linspace(*limits, round(np.ptp(limits)) + 1)))
    # Both sides traverse every one-degree triple. Wheel rotation leaves
    # the cylinders unchanged. check_clearance covers independent sides.
    for roll, hip, knee in product(*angles):
        data.qpos[7:10] = roll, hip, knee
        data.qpos[11:14] = -roll, hip, knee
        mj.mj_forward(model, data)
        assert not data.ncon, (roll, hip, knee, data.contact.geom.copy())
    return math.prod(map(len, angles))


def test_offset_geometry():
    from steadybot.training.mjlab_pipeline.jump import centered_spec

    model = centered_spec(0.14, 0.2, True, "offset_v2").compile()
    check_clearance(model)
    assert sweep(model) == 95319


def test_full_extension():
    from steadybot.training.mjlab_pipeline.jump import centered_spec

    model = centered_spec(0.14, 0.2, True, "planar_v4", knee_max_deg=100).compile()
    data = mj.MjData(model)
    for side in ("left", "right"):
        knee = model.joint(side + "_knee_joint")
        np.testing.assert_allclose(np.rad2deg(knee.range), [-62, 100])
        data.qpos[knee.qposadr[0]] = knee.range[1]
    mj.mj_forward(model, data)
    for side in ("left", "right"):
        hip, knee, wheel = (
            data.xanchor[model.joint(f"{side}_{joint}_joint").id]
            for joint in ("hip", "knee", "wheel")
        )
        np.testing.assert_allclose(knee - hip, wheel - knee, atol=1e-8)
        assert np.linalg.norm(wheel - hip) == pytest.approx(0.28)
    assert sweep(model) == 21 * 51 * 163


@pytest.mark.parametrize(
    "version,offset,min_gap",
    [
        ("planar_v3", 0.125, 0.0018),
        ("planar_v4", 0.124, 0.00085),
    ],
)
def test_planar_legs(version, offset, min_gap):
    from steadybot.training.mjlab_pipeline.jump import centered_spec
    from steadybot.training.mjlab_pipeline.robot import HALF_TRACKS

    model = centered_spec(0.14, 0.2, True, version).compile()
    assert HALF_TRACKS[version] == pytest.approx(offset + 0.038)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    for side, sign in (("left", 1), ("right", -1)):
        for name in ("upper_link_geom", "lower_link_geom", "knee_pivot_visual"):
            assert abs(data.geom(side + "_" + name).xpos[1] - sign * offset) < 1e-8
        assert (
            abs(data.geom(side + "_wheel_geom").xpos[1] - sign * HALF_TRACKS[version])
            < 1e-8
        )
        # Both capsules stay in one plane. Project the box corner onto the
        # rolled lateral axis about the actual pivot for the full ±10° range.
        roll = max(abs(model.joint(side + "_hip_roll_joint").range))
        shell = model.geom("base_collision")
        gap = (offset - shell.size[1]) * math.cos(roll) - shell.size[2] * math.sin(roll)
        assert gap - model.geom(side + "_upper_link_geom").size[0] > min_gap
    assert sweep(model) == 95319
