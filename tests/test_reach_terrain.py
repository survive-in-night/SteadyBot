from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program, compile_scene_spec
from steadybot.training.mjlab_pipeline.terrain import spawn, record
from steadybot.training.mjlab_pipeline.terrain_view import TerrainView


def test_training_resets_match_full_route_initialization():
    from steadybot.training.mjlab_pipeline.follow_point import Pursuit
    from steadybot.training.mjlab_pipeline.pursuit_stages import PursuitStages
    cfg = load_scenario_program(Path("modes/reach_point_terrain/scenario.json")).document
    ids = torch.arange(128)
    env = SimpleNamespace(num_envs=128, step_dt=.02, device="cpu", land_region=ids % 4,
                          steadybot_episode_counters=ids, episode_length_buf=ids,
                          scene={"robot": SimpleNamespace(find_bodies=lambda *a, **k: ([1, 2], []))},
                          cfg=SimpleNamespace(seed=42, auto_reset=True))
    def reset(auto):
        env.cfg.auto_reset = auto
        path = Pursuit(env, cfg["pursuit_limits"], cfg["pursuit_recovery"],
                       cfg["target_spawn_radius_m"], cfg["stationary_target"])
        path.stages = PursuitStages(env, cfg["group_weights"], adaptive_reach="return_v4")
        path.reset(env, ids, torch.zeros(128, 3), torch.tensor([[1., 0., 0., 0.]]).expand(128, 4))
        return path.target, path.stages.stage, path.stages.previous_angle, path.stages.best_distance
    torch.testing.assert_close(reset(True), reset(False), atol=0, rtol=0)


def test_terrain_resume_keeps_flat_reference(tmp_path):
    import json
    from steadybot.training.mjlab_pipeline.terrain_eval import flat_source
    flat, first, second = [tmp_path / name for name in ("flat", "first", "second")]
    for folder in (flat, first, second):
        folder.mkdir()
        (folder / "scenario.json").write_text("{}" if folder == flat else '{"terrain_seed": 1}')
    for folder, source in ((first, flat), (second, first)):
        (folder / "provenance.json").write_text(json.dumps({"source": str(source / "model.pt")}))
    assert flat_source(second) == flat / "model.pt"


def test_map_and_random_routes():
    config = load_scenario_program(Path("modes/reach_point_terrain/scenario.json"))
    assert config.document["target_spawn_radius_m"] == [1.5, 15.]
    assert config.document["stationary_target"]["deadline_s"] == 45
    assert config.document["stationary_target"]["radius_m"] == .35
    assert "ppo_passes" not in config.document
    model = compile_scene_spec(config).compile()
    surface = TerrainView(model)
    assert surface.half == 128
    assert surface.step == .125
    for start in ([33.3, -96.1], [-65.2, 45.1], [92, 48], [-96, -30]):
        anchor, grid = surface.patch(np.array(start), False)
        middle = len(grid)//2
        np.testing.assert_allclose(grid[middle,middle,2], surface.height(anchor[:2]))
        assert np.linalg.norm(anchor[:2]-start) <= 3.
        offset = surface.overview_offsets(np.array([start]), np.zeros((1,3)))
        anchor, grid = surface.patch(np.array(start), True)
        np.testing.assert_allclose(anchor + offset[0], 0, atol=1e-6)
        assert not grid[[0,-1],:,2].any() and not grid[:,[0,-1],2].any()
    z = surface.z
    assert np.ptp(z) > 6.
    assert np.median(abs(z[:, 40:] - z[:, :-40])) > .45
    # Keep gentle meadows but avoid broad, completely horizontal plateaus.
    from scipy.ndimage import maximum_filter, minimum_filter
    span_4m = maximum_filter(z, 33) - minimum_filter(z, 33)
    assert (span_4m < .01).mean() < .001
    assert ((span_4m > .035) & (span_4m < .30)).mean() > .08
    # Check both collision triangles, including the steepest diagonal.
    for corner in (z[1:, :-1], z[:-1, 1:]):
        grade = np.hypot(z[:-1, :-1] - corner, z[1:, 1:] - corner) / surface.step
        assert 38 < np.degrees(np.arctan(grade.max())) < 40
    n = 16384
    env = SimpleNamespace(sim=SimpleNamespace(mj_model=model), device="cpu", num_envs=n,
                          steadybot_episode_counters=torch.ones(n, dtype=torch.long),
                          cfg=SimpleNamespace(seed=42, auto_reset=False))
    ids = torch.arange(n)
    first = torch.zeros(n, 3)
    spawn(env, ids, first)
    assert torch.unique(first[:, :2], dim=0).size(0) == n
    assert (first[:, :2].abs() + 15 < 128).all()
    gap = first[:, 2].numpy() - surface.height(first[:, :2].numpy())
    assert gap.min() > 0 and gap.max() < .014
    other = torch.zeros_like(first)
    spawn(env, ids, other)
    torch.testing.assert_close(first, other)
    env.cfg.auto_reset = True
    spawn(env, ids, torch.zeros_like(first))
    torch.testing.assert_close(env.land_region.bincount()/n, torch.tensor([.25,.4,.25,.1]), atol=.015, rtol=0.)
    env.cfg.auto_reset = False
    env.steadybot_episode_counters += 1
    other.zero_()
    spawn(env, ids, other)
    assert ((other - first).norm(dim=1) > .001).all()


def test_terrain_roll_penalty():
    from steadybot.training.mjlab_pipeline.pursuit_stages import roll_alignment, roll_cost
    terrain = load_scenario_program(Path("modes/reach_point_terrain/scenario.json"))
    flat = load_scenario_program(Path("modes/reach_point/scenario.json"))
    assert "roll_penalty" not in flat.document["stationary_target"]
    angles = torch.tensor([0., 4., -10., 10., 15., 20., 80.])
    assert terrain.document["far_speed_reward_boost"] == 1.5
    roll = angles.deg2rad()
    for pitch in (0., .45, -.45):
        c = float(np.cos(pitch))
        g = torch.stack((torch.full_like(roll, np.sin(pitch)), -roll.sin()*c, -roll.cos()*c), 1)
        alignment = roll_alignment(g)
        torch.testing.assert_close(alignment, roll.cos())
        cost = roll_cost(alignment, terrain.document["stationary_target"])
        torch.testing.assert_close(cost[:2], torch.zeros(2))
        assert cost[2] == cost[3] and 0 < cost[3] < cost[4] < cost[5]
        torch.testing.assert_close(cost[5:], torch.full((2,), .50))
        if pitch == 0.:
            baseline = cost
        else:
            torch.testing.assert_close(cost, baseline)


def test_terrain_curriculum():
    ids = torch.arange(4096)
    stages = SimpleNamespace(stage=torch.ones_like(ids), window=[0]*3, level=1, streak=0,
                             best_distance=torch.zeros(len(ids)))
    env = SimpleNamespace(last_episode_outcome=torch.ones_like(ids),
                          pursuit=SimpleNamespace(stationary={"radius_m": .1}))
    record(stages, env, ids)
    assert stages.level == 2
    stages.stage.fill_(2)
    stages.best_distance.fill_(1)
    env.last_episode_outcome.fill_(4)
    record(stages, env, ids)
    assert stages.level == 1
