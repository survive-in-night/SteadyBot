"""Native GLFW window showing the fixed MuJoCo front camera."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import glfw
import mujoco
import numpy as np

from steadybot.infrastructure.mujoco.lidar import DualLidarRayGeometry


@dataclass(frozen=True)
class CameraWindowConfig:
    width_px: int = 640
    height_px: int = 480
    frame_rate_hz: float = 30.0
    visible: bool = True


def add_lidar_rays_to_scene(
    scene: mujoco.MjvScene,
    geometry: DualLidarRayGeometry | None,
) -> None:
    """Append measured lidar segments to a scene without affecting physics."""

    if geometry is None:
        return

    identity = np.eye(3, dtype=float).reshape(-1)
    zero = np.zeros(3, dtype=float)
    for fan in (geometry.left, geometry.right):
        for origin, endpoint, hit in zip(
            fan.origins_world_m,
            fan.endpoints_world_m,
            fan.hit_mask,
            strict=True,
        ):
            if scene.ngeom >= scene.maxgeom:
                return
            rgba = np.array(
                [0.05, 1.0, 0.35, 0.80]
                if bool(hit)
                else [0.05, 0.65, 1.0, 0.16],
                dtype=np.float32,
            )
            visual = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                visual,
                mujoco.mjtGeom.mjGEOM_LINE,
                zero,
                zero,
                identity,
                rgba,
            )
            mujoco.mjv_connector(
                visual,
                mujoco.mjtGeom.mjGEOM_LINE,
                1.0,
                np.asarray(origin, dtype=float),
                np.asarray(endpoint, dtype=float),
            )
            scene.ngeom += 1


class MujocoCameraWindow:
    """Render ``front_camera`` into an independent native window."""

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        key_callback: Callable[[int], None],
        config: CameraWindowConfig | None = None,
    ) -> None:
        self._model = model
        self._data = data
        self._key_callback = key_callback
        self.config = config or CameraWindowConfig()
        self._closed = False
        self._next_frame_time_s = 0.0
        self._last_sim_time_s = 0.0

        if not glfw.init():
            raise RuntimeError("GLFW initialization failed for camera window.")
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE if self.config.visible else glfw.FALSE)
        self._window = glfw.create_window(
            self.config.width_px,
            self.config.height_px,
            "SteadyBot — front camera",
            None,
            None,
        )
        if self._window is None:
            raise RuntimeError("Could not create the front-camera window.")

        glfw.set_key_callback(self._window, self._on_glfw_key)
        glfw.make_context_current(self._window)
        glfw.swap_interval(0)

        self._scene = mujoco.MjvScene(model, maxgeom=4096)
        self._option = mujoco.MjvOption()
        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._camera.fixedcamid = model.camera("front_camera").id
        self._context = mujoco.MjrContext(
            model,
            mujoco.mjtFontScale.mjFONTSCALE_100.value,
        )
        glfw.make_context_current(None)

    def _on_glfw_key(
        self,
        _window,
        key: int,
        _scancode: int,
        action: int,
        _mods: int,
    ) -> None:
        if action in (glfw.PRESS, glfw.REPEAT):
            self._key_callback(int(key))

    def is_open(self) -> bool:
        return not self._closed and not glfw.window_should_close(self._window)

    def render(
        self,
        *,
        lidar_geometry: DualLidarRayGeometry | None = None,
        force: bool = False,
    ) -> None:
        if not self.is_open():
            self.close()
            return
        now_s = float(self._data.time)
        if now_s < self._last_sim_time_s:
            self._next_frame_time_s = now_s
        self._last_sim_time_s = now_s
        if not force and now_s + 1e-12 < self._next_frame_time_s:
            return
        self._next_frame_time_s = now_s + 1.0 / self.config.frame_rate_hz

        glfw.make_context_current(self._window)
        try:
            width, height = glfw.get_framebuffer_size(self._window)
            mujoco.mjv_updateScene(
                self._model,
                self._data,
                self._option,
                None,
                self._camera,
                mujoco.mjtCatBit.mjCAT_ALL.value,
                self._scene,
            )
            add_lidar_rays_to_scene(self._scene, lidar_geometry)
            mujoco.mjr_render(
                mujoco.MjrRect(0, 0, max(1, width), max(1, height)),
                self._scene,
                self._context,
            )
            glfw.swap_buffers(self._window)
            glfw.poll_events()
        finally:
            glfw.make_context_current(None)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        glfw.make_context_current(self._window)
        self._context.free()
        glfw.make_context_current(None)
        glfw.destroy_window(self._window)
        # Do not call glfw.terminate(): the main MuJoCo viewer owns another
        # GLFW window in the same process.
