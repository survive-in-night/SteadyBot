import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from steadybot.entrypoints.scenario_editor import save_course
from steadybot.training.mjlab_pipeline.commands import SteadyBotMotionCommand
from steadybot.training.mjlab_pipeline.live_viewer import replay_clip
from steadybot.training.mjlab_pipeline.scenario_dsl import load_scenario_program
from steadybot.training.mjlab_pipeline.scenario_runtime import phase_timeout


def test_reach_conditions_use_selected_hold_and_instantaneous_checks():
    from steadybot.training.mjlab_pipeline.live_viewer import _reach_conditions
    j = np.zeros((2, 47))
    j[1, 43:46] = 1
    frame = dict(reach_flat=True, jump_data=j, exercise_data=np.zeros((2, 7)),
                 done=[1, 0], episode_step=[0, 40], goal_error=[1, .34], hold_radius=[.35]*2)
    assert "new episode" in _reach_conditions(frame, 0)
    assert _reach_conditions(frame, 1).count("WAIT") == 1
    j[1, 39] = 1
    frame["exercise_data"][1, 5] = .28
    text = _reach_conditions(frame, 1)
    assert "0.28 / 2.00" in text and text.count("OK") == 7
    frame["exercise_data"][1, 5] = 0
    frame["reach_support"] = [[0, 0, .3], [-.3, .2, .3]]
    assert _reach_conditions(frame, 1).count("WAIT") == 2
    frame["reach_limits"] = [.2, .4]
    frame["exercise_data"][1, 2] = .2
    frame["reach_support"][1] = [-.4, .3, .3]
    frame["hold_radius"][1] = .25
    text = _reach_conditions(frame, 1)
    assert text.count("WAIT") == 1 and "0.200 m/s" in text and "0.400 rad/s" in text
    frame["reach_grace"] = [[0, 0, .1, 0], [1, .04, .1, 12]]
    text = _reach_conditions(frame, 1)
    assert "Paused" in text and "0.04 / 0.10 s" in text and "Yaw rate, Support" in text
    frame["goal_error"][1] = 4.
    frame["reach_turn"] = [[0, 0, 1, 0], [.025, 0, .5, .5]]
    text = _reach_conditions(frame, 1)
    assert "Turning toward" in text and "+0.0250" in text and "50%" in text
    frame["reach_turn"][1] = [0, .01, 1, -.5]
    assert "Away -0.0100" in _reach_conditions(frame, 1)
    frame["wheel_guide"] = np.zeros((2, 11))
    frame["wheel_guide"][1] = [1, 2, -3, 3, -1.4, 2.6, .6, 0, 0, 750, .012]
    text = _reach_conditions(frame, 1)
    assert "Assisted" in text and "Turn · 60.0%" in text
    assert "Final L/R -1.40 / +2.60" in text and "0.012000" in text
    frame["leg_guide"] = np.zeros((2, 24))
    frame["leg_guide"][1, :3] = [.25, .3, .2]
    frame["leg_guide"][1, 19:21] = [-1.5, 1.5]
    text = _reach_conditions(frame, 1)
    assert "Hip · 25.0%" in text and "Knee · 30.0%" in text
    assert "Hip Roll · 20.0%" in text and "-1.5/+1.5" in text
    frame["wheel_boost"] = [[0, 0], [1, 3]]
    assert "Drive +2.00 · Steering +1.00" in _reach_conditions(frame, 1)
    del frame["reach_flat"]
    assert not _reach_conditions(frame, 1)


def test_hold_status_shows_actual_blockers_and_handles_old_frames():
    from steadybot.training.mjlab_pipeline.live_viewer import _hold_status
    assert _hold_status({}, 0) == ""
    frame = dict(done=[0], episode_step=[8], goal_error=[.02], hold_radius=[.1],
                 hold_speed=[.08], hold_speed_limit=[.08], hold_yaw=[.39], hold_yaw_limit=[.25])
    summary = _hold_status(frame, 0)
    assert summary.count("OVER") == 1 and "Yaw rate 0.390 / 0.250 rad/s" in summary
    frame["done"] = [1]
    assert "new episode" in _hold_status(frame, 0)


def test_stand_batched_phase_updates_match_individual_transitions(monkeypatch):
    document = load_scenario_program(Path("modes/stand/scenario.json")).document
    ready = torch.tensor([True, False, True, True, True, False])
    monkeypatch.setattr("steadybot.training.mjlab_pipeline.commands.scenario_condition",
                        lambda *args, **kwargs: ready)
    results = []
    for batched in (False, True):
        env = SimpleNamespace(step_dt=.02, steadybot_scenario_ids=torch.tensor([0, 0, 1, 1, 2, 2]),
                              steadybot_phase_index=torch.tensor([0, 1, 1, 3, 0, 1]),
                              steadybot_phase_hold=torch.tensor([0, 4, 149, 99, 0, 120]),
                              steadybot_course_complete=torch.zeros(6, dtype=torch.bool),
                              steadybot_phase_start_step=torch.zeros(6, dtype=torch.long),
                              steadybot_phase_last_step=torch.zeros(6, dtype=torch.long),
                              episode_length_buf=torch.full((6,), 200))
        command = SimpleNamespace(cfg=SimpleNamespace(scenario_program=document), _env=env,
                                  _apply_phase_events=lambda *args: None, _set_phase_commands=lambda *args: None,
                                  _zero_commands=batched)
        SteadyBotMotionCommand._update_command(command)
        results.append((env.steadybot_phase_index, env.steadybot_phase_hold,
                        env.steadybot_course_complete, env.steadybot_phase_start_step))
    torch.testing.assert_close(*results)


@pytest.mark.parametrize("path", sorted(Path("config/scenarios/courses").glob("*.json")))
def test_course_editor_and_sequential_phases(tmp_path, path, monkeypatch):
    dest = tmp_path / path.name
    save_course(dest, path.read_text())
    scenarios = load_scenario_program(dest).document["scenarios"]
    for sc in scenarios:
        doc = {"scenarios": [sc]}
        env = SimpleNamespace(num_envs=1, device="cpu", step_dt=.02, steadybot_episode_difficulty=torch.ones(1), steadybot_phase_index=torch.zeros(1, dtype=torch.long),
                              steadybot_scenario_ids=torch.tensor([0]), steadybot_phase_start_step=torch.tensor([0]),
                              steadybot_phase_last_step=torch.tensor([-1]), steadybot_phase_hold=torch.tensor([0]), episode_length_buf=torch.tensor([1]),
                              steadybot_course_complete=torch.tensor([False]))
        command = SimpleNamespace(cfg=SimpleNamespace(scenario_program=doc), _env=env,
                                  _apply_phase_events=lambda *args: None, _set_phase_commands=lambda *args: None)
        reached = torch.tensor([True])
        monkeypatch.setattr("steadybot.training.mjlab_pipeline.commands.scenario_condition",
                            lambda *args, **kwargs: reached)
        for index, phase in enumerate(sc["phases"]):
            assert env.steadybot_phase_index.item() == index
            start = env.episode_length_buf.clone()
            env.episode_length_buf += int(phase["timeout_s"] / env.step_dt) + 1
            assert phase_timeout(env, doc).item()
            env.episode_length_buf.copy_(start)
            if "hold_s" in phase:
                SteadyBotMotionCommand._update_command(command)
                env.episode_length_buf += 1
                reached.fill_(False)
                SteadyBotMotionCommand._update_command(command)
                assert env.steadybot_phase_hold.item() == 0
                env.episode_length_buf += 1
                reached.fill_(True)
            for _ in range(max(1, round(phase.get("hold_s", 0)/env.step_dt))):
                SteadyBotMotionCommand._update_command(command)
                env.episode_length_buf += 1
        assert env.steadybot_course_complete.item()
    invalid = json.loads(dest.read_text())
    invalid["scenarios"][0]["phases"][0]["next"] = "missing"
    with pytest.raises(ValueError):
        save_course(dest, json.dumps(invalid))
    assert load_scenario_program(dest).document["scenarios"] == scenarios


def test_replay_selects_contiguous_world_episode():
    def frame(step, episode):
        return {"episode": np.array([4, episode]), "episode_step": np.array([99, step]),
                "env_ids": np.array([17, 91]), "snapshot_time": np.array([3.2])}
    frames = [frame(25, 3), frame(1, 4), frame(4, 4)]
    clip = replay_clip(frames, 1, False)
    assert [step for step, _ in clip] == [1, 4]
    assert all(f["env_ids"].tolist() == [91] for _, f in clip)
    assert frames[0]["env_ids"].tolist() == [17, 91]

def test_replay_ignores_duplicate_final_step_and_short_reset():
    def frame(ep, step):
        return {"episode": np.array([ep]), "episode_step": np.array([step]), "env_ids": np.array([0])}
    frames = [frame(27, i) for i in range(18)] + [frame(28, i) for i in (0, 1, 2, 2)]
    assert [step for step, _ in replay_clip(frames, 0, False)] == list(range(18))
    assert [step for step, _ in replay_clip(frames[-4:], 0, False)] == [0, 1, 2]
