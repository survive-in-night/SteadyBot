"""Replay sampled worlds in separate MuJoCo models, data and OS viewports."""

from __future__ import annotations

import json
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

from steadybot.training.scenarios import ScenarioName
from steadybot.training.tasks import SCENE_PARAMETER_NAMES, training_task


class _WorldView:
    def __init__(self, base_xml: Path, environment_id: int) -> None:
        self.base_xml, self.environment_id = base_xml, environment_id
        self.task_id = self.episode_id = -1
        self.model = self.data = self.viewer = None

    def _rebuild(self, task_id: int, episode_id: int, parameters: np.ndarray,
                 variant: int, qpos: np.ndarray) -> None:
        if self.viewer is not None:
            self.viewer.close()
        task_name = list(ScenarioName)[int(task_id)]
        task = training_task(task_name)
        model = task.build_host_model(self.base_xml)
        values = dict(zip(SCENE_PARAMETER_NAMES, map(float, parameters)))
        task.apply_parameters(model, values,
                              rough_seed=0xB3A1+task.task_id*1009+int(variant))
        data = mujoco.MjData(model)
        mujoco.mj_setConst(model, data)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        viewer = mujoco.viewer.launch_passive(
            model, data, show_left_ui=False, show_right_ui=True)
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = data.body("base").xpos
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.8, 135, -18
        self.model, self.data, self.viewer = model, data, viewer
        self.task_id, self.episode_id = int(task_id), int(episode_id)
        print(f"preview env={self.environment_id} task={task_name.value} episode={episode_id}")

    def update(self, *, task_id: int, episode_id: int, parameters: np.ndarray,
               variant: int, qpos: np.ndarray) -> None:
        if (self.viewer is None or self.task_id != int(task_id) or
                self.episode_id != int(episode_id)):
            self._rebuild(task_id, episode_id, parameters, variant, qpos)
        if not self.viewer.is_running():
            return
        with self.viewer.lock():
            self.data.qpos[:] = qpos
            mujoco.mj_forward(self.model, self.data)
        self.viewer.sync()

    def is_open(self) -> bool:
        return self.viewer is None or bool(self.viewer.is_running())

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()


class IndependentTrainingPreview:
    """Hot-reload schema-v2 artifacts without constructing a shared arena."""

    def __init__(self, base_xml: str | Path, rollout_path: str | Path,
                 *, max_environments: int = 4) -> None:
        self.base_xml, self.path = Path(base_xml), Path(rollout_path)
        self.max_environments = max(1, int(max_environments))
        self._mtime_ns = -1
        self._arrays: dict[str, np.ndarray] = {}
        self._views: list[_WorldView] = []

    def _reload(self) -> None:
        try:
            stamp = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            return
        if stamp == self._mtime_ns:
            return
        try:
            with np.load(self.path, allow_pickle=False) as raw:
                metadata = json.loads(str(raw["metadata_json"]))
                if int(metadata.get("schema_version", 0)) != 2:
                    raise ValueError("legacy combined-arena rollout is not accepted")
                required = ("qpos", "task_ids", "scene_parameters",
                            "episode_ids", "model_variants")
                arrays = {name: np.asarray(raw[name]).copy() for name in required}
        except (OSError, ValueError, KeyError) as exc:
            print(f"preview artifact ignored: {exc}")
            return
        count = min(self.max_environments, arrays["qpos"].shape[1])
        self._arrays = {name: value[:, :count] for name, value in arrays.items()}
        if len(self._views) != count:
            for view in self._views:
                view.close()
            self._views = [_WorldView(self.base_xml, index) for index in range(count)]
        self._mtime_ns = stamp
        print(f"independent preview update={metadata.get('update')} worlds={count}/"
              f"{metadata.get('training_environments')}")

    def run(self) -> None:
        print("Each window is a separate MuJoCo model/data world; mouse controls its camera.")
        started = time.monotonic()
        try:
            while True:
                self._reload()
                if self._arrays:
                    frame = int((time.monotonic()-started)/0.02) % self._arrays["qpos"].shape[0]
                    for index, view in enumerate(self._views):
                        view.update(
                            task_id=int(self._arrays["task_ids"][frame, index]),
                            episode_id=int(self._arrays["episode_ids"][frame, index]),
                            parameters=self._arrays["scene_parameters"][frame, index],
                            variant=int(self._arrays["model_variants"][frame, index]),
                            qpos=self._arrays["qpos"][frame, index])
                    if self._views and not any(view.is_open() for view in self._views):
                        break
                time.sleep(.01)
        finally:
            for view in self._views:
                view.close()
