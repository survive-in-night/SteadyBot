from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import warp as wp
from mjlab.managers.metrics_manager import MetricsManager, MetricsTermCfg

from steadybot.training.mjlab_pipeline.ditch import DECK, Ditch
from steadybot.training.mjlab_pipeline.ditch_takeoff import DitchWheelClearance, takeoff_distance
from steadybot.training.mjlab_pipeline.hardware import RADIUS


def setup_course(n=4):
    wp.init()
    origins = torch.tensor([[2., 0., 1.]]).repeat(n, 1)
    xyz = origins[:, None].repeat(1, 2, 1)
    xyz[:, :, 2] += DECK + RADIUS + .005
    rotations = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]).repeat(n, 2, 1, 1)
    nacon = torch.zeros(1, dtype=torch.int32)
    pairs = torch.tensor([[4, 1], [0, 4], [4, 1]], dtype=torch.int32)
    contact = NS(
        worldid=wp.from_torch(torch.tensor([0, 1, 2], dtype=torch.int32)),
        geom=wp.from_torch(pairs, dtype=wp.vec2i),
        dim=wp.from_torch(torch.tensor([3, 0, 3], dtype=torch.int32)),
    )
    data = NS(geom_xpos=wp.from_torch(xyz, dtype=wp.vec3),
              geom_xmat=wp.from_torch(rotations, dtype=wp.mat33),
              nacon=wp.from_torch(nacon), contact=contact)
    env = NS(scene=NS(env_origins=origins), device="cpu", num_envs=n, step_dt=.02,
             sim=NS(wp_data=data, wp_device="cpu", data=NS(geom_xpos=xyz),
                    mj_model=NS(geom=lambda name: NS(id=4))))
    course = Ditch(env, dict(widths_m=[.05], approach_m=[1.65], cue_m=.35, substep_takeoff=True))
    course.width.fill_(.05)
    zero = torch.zeros(n)
    env.jump = NS(ditch=course, wheels=[0, 1], age=zero, departing=~zero.bool(),
                  touchdown=zero.bool(), left=zero.bool(), right=zero.bool(), success=zero.bool(),
                  terms=dict(travel=zero.clone(), failure=zero.clone()))
    env.metrics_manager = MetricsManager({
        "ditch_wheels_clear": MetricsTermCfg(func=DitchWheelClearance, per_substep=True)
    }, env)
    return env, course, xyz, rotations, nacon


@pytest.mark.parametrize("enabled", [True, False])
def test_first_clear_substep_survives_crossing_and_does_not_override_falls(enabled):
    env, course, xyz, _, _ = setup_course()
    course.cfg["substep_takeoff"] = enabled
    x = env.scene.env_origins[:, 0:1]
    for substep in range(10):
        xyz[:, :, 0] = x + torch.tensor([-.022, -.012]) + .003 * substep
        # A late liftoff must retain its negative margin. Both wheels matter.
        xyz[1, 0, 2] = 1. + DECK + RADIUS + (.001 if substep < 6 else .005)
        env.metrics_manager.compute_substep()
    torch.testing.assert_close(course.takeoff.distance, torch.tensor([.012, -.006, .012, .012]))
    env.jump.departing[3] = False
    fall = torch.tensor([False, False, True, False])
    end = course.step(env.jump, env, fall, torch.full((4, 2), .005), torch.zeros_like(fall))
    assert end.tolist() == [not enabled, True, True, True]
    assert not env.jump.success.any()
    assert course.launch_distance[0].item() == pytest.approx(.012 if enabled else -.015, abs=1e-6)
    assert course.edge_distance[0] == 0.


def test_recontact_renews_position_and_reset_is_local():
    env, course, xyz, _, nacon = setup_course()
    course.gap_count = 3  # The trailing world is reserved for another task.
    xyz[:, :, 0] = 1.98
    env.metrics_manager.compute_substep()
    nacon[0] = 2  # Second contact has dim=0, third is outside the live slots.
    env.metrics_manager.compute_substep()
    assert course.takeoff.clear.tolist() == [0., 1., 1., 0.]
    nacon[0] = 0
    xyz[:, :, 0] = 2.01
    env.metrics_manager.compute_substep()
    env.metrics_manager.compute()
    env.metrics_manager.reset(torch.tensor([1]))
    fallback = torch.full((4,), -.03)
    torch.testing.assert_close(takeoff_distance(course, fallback),
                               torch.tensor([-.01, -.03, .02, -.03]))
    assert takeoff_distance(NS(), fallback) is fallback


def test_wheel_cant_changes_bottom_of_cylinder():
    env, course, xyz, rotations, _ = setup_course()
    xyz[:, :, 2] = 1. + DECK + RADIUS + .0021
    sine = .99 ** .5
    rotations[2, 1, 1:, 1:] = torch.tensor([[-.1, -sine], [sine, -.1]])
    env.metrics_manager.compute_substep()
    assert course.takeoff.clear.tolist() == [1., 1., 0., 1.]


def test_only_gap_scenarios_register_the_substep_metric():
    from steadybot.training.mjlab_pipeline.env_cfg import apply_scenario_program, make_steadybot_env_cfg
    from steadybot.training.mjlab_pipeline.registry import task_definition
    from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program

    cfg = make_steadybot_env_cfg(task_definition("Mjlab-FollowPoint-Flat-SteadyBot"), play=True)
    for name, enabled in (("joint", True), ("joint", False), ("ditch", True),
                          ("stairs", True), ("jump_mix", False)):
        program = load_scenario_program(Path(f"modes/universal_c/{name}.json"))
        if name != "jump_mix":
            program.document["jump"]["universal"]["ditch"]["substep_takeoff"] = enabled
        apply_scenario_program(cfg, program)
        metric = cfg.metrics.get("ditch_wheels_clear")
        if enabled and name != "stairs":
            assert metric.func is DitchWheelClearance and metric.per_substep
        else:
            assert metric is None
