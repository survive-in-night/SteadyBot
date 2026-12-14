"""Render a recorded or live MuJoCo pose, independent of Torch."""

from collections import deque
from functools import lru_cache
from math import cos, hypot, sin
from pathlib import Path

import moderngl as gl
import mujoco as mj
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

from .robot import DEFAULT, Profile, body_id, vertices

ASSETS = Path(__file__).parent / "assets"


def unit(v):
    return v / max(np.linalg.norm(v), 1e-8)


def cones():
    rows = []
    for x, y in [(-2, 1.9), (2, 2.4), (-2.2, -2.5), (1.6, -2.2), (4, 2.4)]:
        rows.append(
            vertices(
                trimesh.creation.box([0.21, 0.21, 0.03]).apply_translation(
                    [x, y, 0.015]
                ),
                (0.2, 0.22, 0.24),
            )
        )
        for k, col in enumerate(
            [(0.93, 0.31, 0.06), (0.95, 0.94, 0.9), (0.93, 0.31, 0.06)]
        ):
            z = 0.03 + 0.066 * k
            mesh = trimesh.creation.revolve(
                [[0.079 - 0.019 * k, z], [0.06 - 0.019 * k, z + 0.066], [0, z + 0.066]],
                sections=24,
            )
            rows.append(vertices(mesh.apply_translation([x, y, 0]), col))
    return np.vstack(rows)


@lru_cache
def font(size):
    for path in ["C:/Windows/Fonts/trebucbd.ttf", "DejaVuSans-Bold.ttf"]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


class Scene:
    def __init__(self, model, size, robot=None):
        if robot is None:
            robot = Profile(DEFAULT).resolve(model)
        self.base = body_id(model, robot.base)
        self.wheels = [body_id(model, name) for name in robot.wheels]
        self.speed_start = model.nq + model.jnt_dofadr[model.body_jntadr[self.base]]
        self.m = model
        self.d = mj.MjData(model)
        self.size = size
        self.ctx = gl.create_standalone_context()
        self.ctx.enable(gl.DEPTH_TEST)
        self.fb = self.ctx.simple_framebuffer(
            size, samples=min(4, self.ctx.max_samples)
        )
        self.output = self.ctx.simple_framebuffer(size)
        self.program = self.ctx.program(
            vertex_shader=(ASSETS / "scene.vert").read_text(),
            fragment_shader=(ASSETS / "scene.frag").read_text(),
        )
        self.robot = {body_id(model, k): self.vao(v) for k, v in robot.meshes.items()}
        self.hill = bool(model.nhfield)
        self.program["terrain"].value = self.hill
        self.patch = None
        if self.hill:
            self.heights = (
                model.hfield_data.reshape(model.hfield_nrow[0], model.hfield_ncol[0])
                * model.hfield_size[0, 2]
            )
            self.scale = (self.heights.shape[0] - 1) / (2 * model.hfield_size[0, 0])
        else:
            self.floor = self.vao(
                vertices(
                    trimesh.creation.box([80, 80, 0.1]).apply_translation(
                        [0, 0, -0.05]
                    ),
                    (1, 1, 1),
                )
            )
            self.walls = self.vao(
                vertices(
                    trimesh.creation.box([28, 28, 8]).apply_translation([0, 0, 3.98]),
                    (1, 1, 1),
                )
            )
            self.props = self.vao(cones())
        self.ribbon = self.ctx.buffer(reserve=5000 * 2 * 9 * 4)
        self.trace = self.vao(self.ribbon)
        self.reset()

    def reset(self):
        self.path = deque(maxlen=5000)
        self.look = None
        self.speed = 0

    def vao(self, data, indices=None):
        buf = (
            data
            if isinstance(data, gl.Buffer)
            else self.ctx.buffer(data.astype("f").tobytes())
        )
        return self.ctx.vertex_array(
            self.program, [(buf, "3f 3f 3f", "position", "normal", "color")], indices
        )

    def height(self, xy):
        if not self.hill:
            return np.zeros(xy.shape[:-1])
        ij = np.clip(
            xy * self.scale + (len(self.heights) - 1) / 2, 0, len(self.heights) - 1.001
        )
        x, y = ij.astype(int).T
        u, v = (ij - ij.astype(int)).T
        a = self.heights
        return (a[y, x] * (1 - u) + a[y, x + 1] * u) * (1 - v) + (
            a[y + 1, x] * (1 - u) + a[y + 1, x + 1] * u
        ) * v

    def terrain_patch(self, pos):
        if self.patch is not None and np.linalg.norm(pos - self.patch) < 5:
            return
        if self.patch is not None:
            for resource in self.patch_objects:
                resource.release()
        self.patch = pos.copy()
        n = len(self.heights)
        x, y = np.round(pos * self.scale + (n - 1) / 2).astype(int)
        xx, yy = np.meshgrid(
            np.arange(max(0, x - 160), min(n, x + 161)),
            np.arange(max(0, y - 160), min(n, y + 161)),
        )
        z = self.heights[yy, xx]
        dy, dx = np.gradient(z, 1 / self.scale)
        p = np.c_[
            ((xx - (n - 1) / 2) / self.scale).ravel(),
            ((yy - (n - 1) / 2) / self.scale).ravel(),
            z.ravel(),
            -dx.ravel(),
            -dy.ravel(),
            np.ones((z.size, 4)),
        ]
        a = np.arange(z.size).reshape(z.shape)[:-1, :-1].ravel()
        b = a + z.shape[1]
        ib = self.ctx.buffer(np.c_[a, a + 1, b + 1, a, b + 1, b].astype("i").tobytes())
        vb = self.ctx.buffer(p.astype("f").tobytes())
        self.floor = self.vao(vb, ib)
        self.patch_objects = (self.floor, vb, ib)

    def matrix(self, name, value):
        self.program[name].write(value.T.astype("f").tobytes())

    def draw(self, obj, kind, transform=None, **args):
        self.matrix("model", np.eye(4) if transform is None else transform)
        self.program["kind"].value = kind
        obj.render(**args)

    def path_mesh(self):
        p = np.asarray(self.path)
        tangent = np.gradient(p, axis=0)
        side = np.c_[-tangent[:, 1], tangent[:, 0]]
        side *= 0.012 / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
        xy = np.stack([p + side, p - side], axis=1).reshape(-1, 2)
        rows = np.c_[
            xy,
            self.height(xy) + (0.009 if self.hill else 0.001),
            np.tile([0, 0, 1, 0.19, 0.37, 0.43], (len(xy), 1)),
        ]
        self.ribbon.write(rows.astype("f").tobytes())
        self.draw(self.trace, 3, mode=gl.TRIANGLE_STRIP, vertices=len(rows))

    def frame(self, state, command, camera, tick, flags):
        """Camera = azimuth, elevation (radians), distance in metres."""
        w, h = self.size
        m, d = self.m, self.d
        d.qpos[:] = state[: m.nq]
        mj.mj_normalizeQuat(m, d.qpos)
        mj.mj_kinematics(m, d)
        pos = d.xpos[self.base]
        if self.hill:
            self.terrain_patch(pos[:2])
        target = pos + [0, 0, -0.055]
        self.look = target if self.look is None else 0.64 * self.look + 0.36 * target
        az, el, dist = camera
        eye = self.look + dist * np.array(
            [cos(el) * cos(az), cos(el) * sin(az), sin(el)]
        )
        forward = unit(self.look - eye)
        right = unit(np.cross(forward, [0, 0, 1]))
        view = np.eye(4)
        view[:3, :3] = np.array([right, np.cross(right, forward), -forward])
        view[:3, 3] = -view[:3, :3] @ eye
        f = 2.65 * min(1, w / h)
        proj = np.array(
            [[f * h / w, 0, 0, 0], [0, f, 0, 0], [0, 0, -1.001, -0.04], [0, 0, -1, 0]]
        )
        self.matrix("vp", proj @ view)
        for key, val in [
            ("eye", eye),
            ("center", pos),
            ("wheelA", d.xpos[self.wheels[0], :2]),
            ("wheelB", d.xpos[self.wheels[1], :2]),
            ("command", command if flags[0] else (0, 0)),
        ]:
            self.program[key].value = tuple(val)
        self.fb.use()
        self.fb.clear(0.91, 0.93, 0.94)
        self.draw(self.floor, 1)
        if not self.hill:
            self.draw(self.walls, 2)
            self.draw(self.props, 0)
        if not self.path or np.linalg.norm(self.path[-1] - pos[:2]) > 0.008:
            self.path.append(pos[:2].copy())
        if flags[1] and len(self.path) > 2:
            self.path_mesh()
        for body, obj in self.robot.items():
            tr = np.eye(4)
            tr[:3, :3] = d.xmat[body].reshape(3, 3)
            tr[:3, 3] = d.xpos[body]
            self.draw(obj, 0, tr)
        self.ctx.copy_framebuffer(self.output, self.fb)
        image = Image.frombytes(
            "RGB",
            self.size,
            self.output.read(components=3, alignment=1),
            "raw",
            "RGB",
            0,
            -1,
        )
        if tick % 5 == 0:
            self.speed = hypot(*state[self.speed_start : self.speed_start + 2])
        if flags[2]:
            portrait = h > w
            xy = (w * 0.07, h * 0.75) if portrait else (w * 0.95, h * 0.93)
            ImageDraw.Draw(image).text(
                xy,
                f"{self.speed:.1f} m/s",
                anchor="lm" if portrait else "rm",
                font=font(round(min(w, h) * (0.053 if portrait else 0.041))),
                fill=(24, 36, 44),
            )
        return image
