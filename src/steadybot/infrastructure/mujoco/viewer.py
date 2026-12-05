"""Passive MuJoCo viewer for the protected interactive plant.

The viewer renders MjData. It does not own the physics loop:
`MujocoInteractiveRobotPlant.step()` calls `mujoco.mj_step()`.
"""

import mujoco
import mujoco.viewer

from steadybot.domain.perception import DualLidarScan
from steadybot.infrastructure.mujoco.camera_window import (
    CameraWindowConfig,
    MujocoCameraWindow,
    add_lidar_rays_to_scene,
)
from steadybot.infrastructure.mujoco.lidar import MujocoDualLidar
from steadybot.infrastructure.mujoco.plant import (
    MujocoInteractiveRobotPlant,
)


class MujocoViewerAdapter:
    def __init__(
        self,
        *,
        plant: MujocoInteractiveRobotPlant,
        key_callback,
        show_joints: bool = False,
        show_camera_window: bool = True,
        show_lidar_rays: bool = False,
        camera_config: CameraWindowConfig | None = None,
    ) -> None:
        self._plant = plant
        self._command_key_callback = key_callback
        self._show_lidar_rays = bool(show_lidar_rays)
        self._lidar = MujocoDualLidar(plant.model, plant.data)
        self._latest_scan = None
        self._next_lidar_scan_time_s = 0.0
        self._last_lidar_time_s = 0.0
        self._lidar_period_s = 1.0 / 15.0

        self._viewer = mujoco.viewer.launch_passive(
            plant.model,
            plant.data,
            key_callback=self._on_keycode,
            show_left_ui=False,
            show_right_ui=True,
        )

        with self._viewer.lock():
            self._viewer.cam.type = (
                mujoco.mjtCamera.mjCAMERA_TRACKING
            )
            self._viewer.cam.trackbodyid = (
                plant.model.body("base").id
            )
            self._viewer.cam.distance = 1.25
            self._viewer.cam.azimuth = 135
            self._viewer.cam.elevation = -18

            self._viewer.opt.flags[
                mujoco.mjtVisFlag.mjVIS_JOINT
            ] = show_joints

        self._camera_window = None
        if show_camera_window:
            self._camera_window = MujocoCameraWindow(
                model=plant.model,
                data=plant.data,
                key_callback=self._on_keycode,
                config=camera_config,
            )

    @property
    def latest_lidar_scan(self) -> DualLidarScan | None:
        """Latest portable dual scan for perception/diagnostic consumers."""

        return self._latest_scan

    @property
    def lidar_rays_visible(self) -> bool:
        return self._show_lidar_rays

    def _on_keycode(self, keycode: int) -> None:
        if int(keycode) == ord("L"):
            self._show_lidar_rays = not self._show_lidar_rays
            print(
                "Lidar rays: "
                + ("VISIBLE" if self._show_lidar_rays else "HIDDEN")
            )
            return
        self._command_key_callback(int(keycode))

    def _update_lidar(self) -> None:
        now_s = float(self._plant.data.time)
        if now_s < self._last_lidar_time_s:
            self._next_lidar_scan_time_s = now_s
        self._last_lidar_time_s = now_s
        if now_s + 1e-12 < self._next_lidar_scan_time_s:
            return
        self._latest_scan = self._lidar.scan()
        self._next_lidar_scan_time_s = now_s + self._lidar_period_s

    def _update_main_lidar_visuals(self) -> None:
        user_scene = self._viewer.user_scn
        if user_scene is None:
            return
        with self._viewer.lock():
            user_scene.ngeom = 0
            if self._show_lidar_rays:
                add_lidar_rays_to_scene(
                    user_scene,
                    self._lidar.latest_geometry,
                )

    def is_open(self) -> bool:
        return bool(self._viewer.is_running())

    def sync(self) -> None:
        self._update_lidar()
        self._update_main_lidar_visuals()
        if self._camera_window is not None:
            self._camera_window.render(
                lidar_geometry=(
                    self._lidar.latest_geometry
                    if self._show_lidar_rays
                    else None
                )
            )
        self._viewer.sync()

    def close(self) -> None:
        if self._camera_window is not None:
            self._camera_window.close()
        self._viewer.close()
