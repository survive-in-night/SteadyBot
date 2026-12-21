"""Regression tests for fixed-LR replay and batched ground samples."""
from types import SimpleNamespace as NS

import pytest
import torch

from steadybot.training.mjlab_pipeline.ppo_returns import SteadyBotPPO


@pytest.mark.parametrize("schedule", ["fixed", "adaptive"])
def test_epoch_metrics_preserve_graph_rows_and_kl_stop(schedule):
    rows = torch.zeros(5)
    rates = []
    group = {"lr": .0001}

    def gradients(batch, *args):
        # A captured graph returns the same buffer for each mini-batch.
        rows[:] = torch.tensor([.06, .25, batch, -batch, 1.])
        return rows

    model = NS(is_recurrent=False)
    st = NS(advantages=torch.ones(3, 1), clear=lambda: None,
            mini_batch_generator=lambda batches, epochs: iter(range(1, batches * epochs + 1)))
    algo = NS(storage=st, actor=model, critic=model, staged_pursuit=True,
              imitation=None, velocity=None, pass_heads=None, desired_kl=.008,
              num_mini_batches=3, num_learning_epochs=4, schedule=schedule,
              optimizer=NS(param_groups=[group], step=lambda: rates.append(group["lr"])),
              learning_rate=group["lr"], _gradients=gradients)
    result = SteadyBotPPO._update_filtered(algo)
    assert result["optimizer_steps"] == 3
    assert result["policy_kl"] == pytest.approx(.06)
    assert result["value"] == 2 and result["surrogate"] == -2
    assert result["policy_clip_fraction"] == .25
    assert rates == pytest.approx([.0001 / (1.5 ** i) for i in
                                   ([1, 2, 3] if schedule == "adaptive" else [0]*3)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA terrain kernel")
def test_cuda_height_queries_match_reference():
    import warp as wp
    from steadybot.training.mjlab_pipeline.universal import ground
    from steadybot.training.mjlab_pipeline.map_spawn import heights, fit_stance
    from steadybot.training.mjlab_pipeline.terrain import N

    wp.init()
    rng = torch.Generator().manual_seed(411)
    grid = torch.rand(N*N, generator=rng)
    origins = torch.randn(513, 3, generator=rng)
    cpu = NS(ground_grid=grid, scene=NS(env_origins=origins))
    gpu = NS(ground_grid=grid.cuda(), scene=NS(env_origins=origins.cuda()))
    for shape in [(), (2,), (8,), (2, 4)]:
        points = torch.rand(513, *shape, 3, generator=rng) * 280 - 140
        points[0] = 128 + origins[0]
        points[1] = -128 + origins[1]
        assert torch.equal(heights(grid, points[..., :2]), heights(gpu.ground_grid, points.cuda()[..., :2]).cpu())
        assert torch.equal(ground(cpu, points[..., :2]), ground(gpu, points.cuda()[..., :2]).cpu())

    xy, yaw = origins.cuda().split((2, 1), dim=-1)
    gpu.ground_grid.zero_()
    base, _, joints = fit_stance(gpu.ground_grid, xy, yaw.flatten(), .162)
    assert torch.equal(base, base[:1].expand_as(base))
    assert torch.equal(joints, joints[:1].expand_as(joints))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA reset sampler")
def test_batch_draws_exact_for_paired_and_strided_worlds():
    import warp as wp
    from steadybot.training.mjlab_pipeline.world_rng import uniform_batch

    wp.init()
    ids = torch.arange(2048)
    counters = ids * 39 + 100000
    for paired in (0, 128):
        def draw(device, shape):
            env = NS(device=device, cfg=NS(seed=42), paired_trials=paired)
            return uniform_batch(env, ids.to(device)[::3], counters.to(device)[::3],
                                 8621, -3., 7., shape).cpu()
        for shape in ((), (3,), (12,), (3, 4), (512, 2)):
            assert torch.equal(draw("cpu", shape), draw("cuda", shape))


def test_contact_tail_never_terminates_world_zero():
    from steadybot.training.mjlab_pipeline.scenario_runtime import contact_count

    contact = NS(geom=torch.tensor([[3, 5], [3, 5], [3, 5]]),
                 worldid=torch.tensor([1, 0, 0]), dim=torch.tensor([3, 3, 3]))
    data = NS(contact=contact, nacon=torch.tensor([1]))
    env = NS(sim=NS(data=data), num_envs=2, device="cpu")
    assert contact_count(env).tolist() == [0, 1]
    data.nacon.fill_(2)
    assert contact_count(env).tolist() == [1, 1]
    data.nacon.zero_()
    assert contact_count(env).tolist() == [0, 0]


def test_leg_ground_contact_excludes_wheels_self_contacts_and_stale_slots():
    import re
    from steadybot.training.mjlab_pipeline.jump import leg_ground_contact

    names = ["left_upper_link_geom", "left_lower_link_geom",
             "right_upper_link_geom", "right_lower_link_geom", "left_wheel_geom"]
    robot = NS(indexing=NS(geom_ids=torch.arange(5)),
               find_geoms=lambda expr: ([i for i, n in enumerate(names)
                                         if re.fullmatch(expr[0], n)], []),
               find_bodies=lambda expr: ([], []))
    pairs = [[0, 5], [5, 1], [2, 5], [5, 3], [4, 5], [1, 2], [0, 5]]
    contact = NS(geom=torch.tensor(pairs), worldid=torch.arange(7), dim=torch.full((7,), 3))
    env = NS(sim=NS(data=NS(contact=contact, nacon=torch.tensor([6]))),
             scene={"robot": robot}, steadybot_geom_name_map={"dsl_jump_floor": 5},
             num_envs=7, device="cpu")
    assert leg_ground_contact(env).tolist() == [True] * 4 + [False] * 3
