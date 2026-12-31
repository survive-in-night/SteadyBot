"""World navigation without a browser or a running trainer."""
import asyncio
from collections import deque
from types import SimpleNamespace

import numpy as np

from steadybot.training.mjlab_pipeline.paw_viewer import PawViewer, WorldSelection, ppo_reward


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
