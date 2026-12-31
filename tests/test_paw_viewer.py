"""World navigation without a browser or a running trainer."""
import asyncio
from collections import deque
from types import SimpleNamespace

import numpy as np

from steadybot.training.mjlab_pipeline.paw_viewer import (
    PawViewer, WorldSelection, movement, ppo_reward, residual_table, walk_course, world_target,
)


class Gui:
    def add_dropdown(self, label, options, initial_value, **kwargs):
        return SimpleNamespace(options=options, value=initial_value or options[0])

    def add_button_group(self, label, options, **kwargs):
        return SimpleNamespace(on_click=lambda fn: setattr(self, "navigate", fn))

    def add_markdown(self, content):
        return SimpleNamespace(content=content)

    def click(self, name):
        asyncio.run(self.navigate(SimpleNamespace(target=SimpleNamespace(value=name), client=None)))


def _frame():
    return dict(env_ids=np.array([0, 1092, 2184]), age=np.ones(3), episode=np.ones(3, dtype=int),
                qpos=np.arange(9).reshape(3, 3), command=np.array([[.15], [0.], [.1]]))


def test_select_task_once_and_keep_world_on_new_episode_and_reconnect(tmp_path):
    gui, frame = Gui(), _frame()
    selector = WorldSelection(gui, frame["env_ids"], tmp_path)
    assert selector.resolve(frame) == 0
    gui.click("Prev")
    assert selector.resolve(frame) == 2
    gui.click("Next")
    assert selector.resolve(frame) == 0
    gui.click("Stand")
    assert selector.resolve(frame) == 1
    frame["episode"][1] += 1
    frame["command"][1] = .12
    gui.click("Stand")
    assert selector.resolve(frame) == 1
    selector.describe(frame, 1)
    assert "env 1092 · Walk" in selector.note.content
    assert "0 Stand" in selector.note.content
    reordered = {k: v[[2, 0, 1]] for k, v in frame.items()}
    assert selector.resolve(reordered) == 2
    restored = WorldSelection(gui, reordered["env_ids"], tmp_path)
    assert restored.resolve(reordered) == 2
    assert "env 1092" in restored.dropdown.value
    gui.click("Walk")
    assert restored.resolve(reordered) == 0


def test_switch_frozen_snapshot_moves_probe_and_draws_without_duplicate_trail(tmp_path):
    gui, frame = Gui(), _frame()
    drawn, probes = [], []
    viewer = PawViewer.__new__(PawViewer)
    viewer.selection = WorldSelection(gui, frame["env_ids"], tmp_path)
    viewer.stamp = viewer.selected = None
    viewer.episodes = {}
    viewer.trails = {world: deque() for world in frame["env_ids"]}
    viewer.attention = SimpleNamespace(freeze=SimpleNamespace(value=False))
    viewer.request_attention = probes.append
    viewer.draw = lambda f, i: drawn.append(int(f["env_ids"][i]))
    viewer.update_selection(frame, 1)
    viewer.attention.freeze.value = True
    viewer.selection.dropdown.value = "2: env 2184"
    viewer.update_selection(frame, 1)
    viewer.update_selection(frame, 1)
    assert drawn == [0, 2184] and probes[-1] == 2184
    assert not viewer.attention.freeze.value
    assert [len(v) for v in viewer.trails.values()] == [1, 1, 1]
    frame["episode"][2] += 1
    frame["qpos"] += 1
    viewer.update_selection(frame, 2)
    assert [len(v) for v in viewer.trails.values()] == [2, 2, 1]
    assert drawn[-1] == 2184


def test_ppo_summary_uses_real_step_costs_and_episode_total():
    frame = dict(reward_names=["Velocity", "Oscillation", "Body rocking"],
                 terms=np.array([[.09, -.001, -.003]]), score=[2.5], reward=[.086])
    text = ppo_reward(frame, 0)
    assert "+0.08600" in text and "+2.500" in text
    assert "-0.001000" in text and "-0.003000" in text


def test_residual_details_use_selected_group_and_unscaled_teacher_in_motor_order():
    frame = _frame()
    frame.update(
        reward_names=["Oscillation", "Body rocking"], terms=np.zeros((3, 2)),
        score=np.zeros(3), reward=np.zeros(3), assist=np.array([.8, 0., .1]),
        actor=np.zeros((3, 30)), reference=np.full((3, 6), .5),
        policy=np.zeros((3, 6)), oscillation=np.zeros((3, 6)),
    )
    assert "Teacher" not in residual_table(frame, 2)
    frame.update(minimal=np.array([False, True, True]), teacher=np.zeros((3, 6)))
    frame["teacher"][2, 3] = -.45  # Motor order starts with the entire left leg.
    frame["policy"][2, 3] = -.25
    frame["actor"][2, 11] = -.15  # Observations pair left/right by joint.
    text = residual_table(frame, 2)
    assert "Minimal assistance group" in text and "Reference weight 10.00%" in text
    assert "| Hip R | +0.05 | -0.45 | -0.25 | -0.200 | -0.15 |" in text
    assert "Regular assistance group" in residual_table(frame, 0)
    stand = residual_table(frame, 1)
    assert "Teacher" not in stand and "assistance group" not in stand
    frame["age"][2] = 0
    assert "Waiting" in residual_table(frame, 2)


def test_walk_course_uses_world_speed_and_the_selected_robots_gait():
    frame = _frame()
    frame.update(velocity=np.array([[.12, 0.], [0., 0.], [.08, -.04]]),
                 contacts=np.ones((3, 6)), angular=np.zeros((3, 3)),
                 last_end=np.zeros((3, 3)), end_reasons=["None"],
                 step_count=np.zeros(3), assist=np.ones(3))
    # Older recordings only provided a target along the robot's own heading.
    assert "Along +X" not in movement(frame, 2)
    frame.update(gait_hz=np.array([2.2, 0., 2.4]), roll_scale=np.array([.8, 0., .6]),
                 stride_scale=np.array([.9, 0., 1.1]), qpos=np.zeros((3, 7)))
    frame["qpos"][2, 1] = -.083
    frame["qpos"][2, [3, 6]] = np.sqrt(.5)  # 90° yaw, so world +X is local -Y.
    text = movement(frame, 2)
    assert "Along +X **+0.040 m/s** · target 0.100 m/s" in text
    assert "Heading +90.0° · cross-track Y -8.3 cm" in text
    assert "2.40 Hz" in text and "stride ×1.10" in text and "roll ×0.60" in text
    assert "Gait" not in movement(frame, 1)
    frame["age"][2] = 0.
    assert "Along +X" not in movement(frame, 2)


def test_walk_shows_selected_filtered_speed_actual_step_costs_and_weights():
    frame = _frame()
    frame.update(
        qpos=np.zeros((3, 7)), velocity=np.array([[.15, 0.], [0., 0.], [.08, .03]]),
        tracked_speed=np.array([.14, 0., .124]), route=np.tile([1., 0.], (3, 1)),
        cross_track=np.zeros(3), mean_cross_track=np.zeros(3), contacts=np.ones((3, 6)),
        gait_hz=np.ones(3), stride_scale=np.ones(3), roll_scale=np.ones(3),
        angular=np.zeros((3, 3)), last_end=np.zeros((3, 3)), end_reasons=["None"],
        step_count=np.zeros(3), assist=np.array([1., 0., .9875]), correction=np.array([.3, 1., .42]),
        reward_names=["Overspeed", "Body rocking", "Oscillation", "Line drift", "Course", "Cross-track"],
        terms=np.array([[0.] * 6, [0.] * 6, [-.001234, -.001998, 0., 0., 0., 0.]]),
        reward=np.zeros(3), score=np.zeros(3),
    )
    text = movement(frame, 2)
    assert "Filtered speed +0.124 m/s" in text
    assert "Reference weight 98.75% · policy scale 42.00%" in text
    for panel in (text, ppo_reward(frame, 2)):
        assert "overspeed -0.001234" in panel.lower() and "body rocking -0.001998" in panel
    assert "Overspeed" not in movement(frame, 1)


def test_random_route_and_return_arrow_match_selected_world_and_reward():
    frame = _frame()
    frame.update(
        command=np.array([[.15, 0., .2], [0., 0., .2], [.20, 0., .2]]),
        gait_hz=np.array([2.2, 0., 2.4]), qpos=np.zeros((3, 7)),
        route=np.array([[1., 0.], [1., 0.], [0., 1.]]),
        guide=np.array([[1., 0.], [1., 0.], [.28, .96]]),
        cross_track=np.array([0., 0., .12]), mean_cross_track=np.array([0., 0., .08]),
        reward_names=["Line drift", "Course", "Cross-track"],
        terms=np.array([[0.] * 3, [0.] * 3, [-.007, -.05, -.003]]),
        velocity=np.array([[.1, 0.], [0., 0.], [.04, -.11]]),
    )
    # Facing -X on a +Y route, so local -Y is forward along the route.
    frame["qpos"][2, 6] = 1.
    text = walk_course(frame, 2)
    assert "Along course **+0.110 m/s**" in text
    assert "Course +90.0° · heading error +90.0°" in text
    assert "Offset +12.0 cm" in text and "filtered +8.0 cm" in text
    assert "Cross-track -0.00300 · line drift -0.00700" in text
    np.testing.assert_allclose(world_target(frame, 2), [.056, .192, .2])

    viewer = PawViewer.__new__(PawViewer)
    viewer.course, viewer.arrow = SimpleNamespace(), SimpleNamespace()
    viewer.target = np.array([-.12, .65, .20])
    viewer.guide_height = .20
    viewer.update_course(frame, 2)
    assert viewer.course.visible and viewer.arrow.visible
    np.testing.assert_allclose(viewer.arrow.position, [-.12, .65, .40])
    for handle, field in ((viewer.course, "route"), (viewer.arrow, "guide")):
        w, _, _, z = handle.wxyz
        np.testing.assert_allclose([1 - 2 * z * z, 2 * w * z], frame[field][2], atol=1e-6)
    viewer.update_course(frame, 1)
    assert not viewer.course.visible and not viewer.arrow.visible
    viewer.update_course(frame, 0)
    np.testing.assert_allclose(viewer.arrow.wxyz, [1., 0., 0., 0.])
    frame["age"][0] = 0.
    viewer.update_course(frame, 0)
    assert not viewer.course.visible and not viewer.arrow.visible
