from types import SimpleNamespace

import numpy as np

from steadybot.training.mjlab_pipeline.paw_rewards import RewardPanel, _GROUPS, _values


def _panel():
    return RewardPanel(SimpleNamespace(
        add_markdown=lambda content: SimpleNamespace(content=content),
        add_uplot=lambda data, series, **kw: SimpleNamespace(data=data, visible=kw["visible"]),
    ))


def _frame():
    terms = np.array([[.25, -.1, .6, -.2], [.4, .1, .2, -.3]])
    return dict(reward_names=np.array(["Velocity", "Oscillation", "Upright", "Slip"]),
                terms=terms, totals=terms * 7, reward=terms.sum(1), score=terms.sum(1) * 7,
                episode=np.array([3, 5]), age=np.array([.14, .14]), env_ids=np.array([7, 42]))


def test_groups_partition_all_paw_rewards():
    from steadybot.training.mjlab_pipeline.paw_env import REWARD_NAMES

    assert sorted(name for group in _GROUPS.values() for name in group) == sorted(REWARD_NAMES)
    values = _values(_frame())
    np.testing.assert_allclose(values[0, 0], [.6, .05, -.1, .55])
    np.testing.assert_allclose(values[:, :, :-1].sum(-1), values[:, :, -1])


def test_course_and_cross_track_terms_only_change_motion():
    frame = _frame()
    frame["reward_names"] = np.array(["Course", "Oscillation", "Upright", "Cross-track"])
    values = _values(frame)
    np.testing.assert_allclose(values[0, 0], [.6, .05, -.1, .55])
    np.testing.assert_allclose(values[:, :, :-1].sum(-1), values[:, :, -1])


def test_overspeed_charges_motion_and_rocking_charges_balance():
    frame = _frame()
    frame["reward_names"] = np.array(["Velocity", "Body rocking", "Upright", "Overspeed"])
    values = _values(frame)
    np.testing.assert_allclose(values[0, 0], [.5, .05, 0., .55])
    np.testing.assert_allclose(values[:, :, :-1].sum(-1), values[:, :, -1])


def test_switch_robot_on_same_frame_without_mixing_or_recounting_samples():
    panel, frame = _panel(), _frame()
    panel.update(frame, 0)
    assert not panel.charts[0].visible
    frame["age"] += .04
    frame["totals"] *= 2
    frame["score"] *= 2
    panel.update(frame, 0)
    step, episode = panel.charts
    assert step.visible and episode.visible
    np.testing.assert_allclose(episode.data[-1], [3.85, 7.7])
    frame["phase"] = "optimizer"
    panel.update(frame, 1)
    panel.update(frame, 1)
    assert "Env 42 · episode 5" in panel.summary.content
    assert "| Total | +0.40000 | +5.600 |" in panel.summary.content
    np.testing.assert_allclose(step.data[0], [.14, .18])
    np.testing.assert_allclose(step.data[-1], [.4, .4])
    np.testing.assert_allclose(episode.data[-1], [2.8, 5.6])
    panel.update(frame, 0)
    np.testing.assert_allclose(step.data[-1], [.55, .55])


def test_episode_reset_clears_only_the_affected_robot():
    panel, frame = _panel(), _frame()
    panel.update(frame, 0)
    frame["age"] += .02
    panel.update(frame, 0)
    frame["episode"][0] += 1
    frame["age"][0] = 0.
    panel.update(frame, 0)
    assert "Waiting" in panel.summary.content
    assert all(not chart.visible for chart in panel.charts)
    panel.update(frame, 1)
    assert all(chart.visible for chart in panel.charts)
    for age in [.02, .04]:
        frame["age"][0] = age
        panel.update(frame, 0)
    np.testing.assert_allclose(panel.charts[0].data[0], [.02, .04])
