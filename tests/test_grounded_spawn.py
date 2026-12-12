import mujoco
import numpy as np
import torch

from steadybot.training.mjlab_pipeline.grounded_spawn import WheelKinematics
from steadybot.training.mjlab_pipeline.robot import get_steadybot_spec


def test_sampled_wheels_touch_ground_at_reset():
    parent = mujoco.MjSpec()
    parent.attach(get_steadybot_spec(), prefix="robot/", frame=parent.worldbody.add_frame())
    model = parent.compile()
    data = mujoco.MjData(model)
    geometry = WheelKinematics(model, "cpu")
    rng = np.random.default_rng(42)
    samples = np.tile(model.qpos0, (64, 1))
    samples[:, 7:] += rng.uniform(-0.15, 0.15, samples[:, 7:].shape)
    samples[:, 3:7] = rng.normal(size=(64, 4))
    samples[:, 3:7] /= np.linalg.norm(samples[:, 3:7], axis=1, keepdims=True)
    qpos = torch.tensor(samples, dtype=torch.float32)
    worlds = torch.tensor([51, 2, 19, 0, 60, 17])
    lowest = geometry.lowest_point(qpos, worlds, qpos[worlds, 3:7]).numpy()
    if torch.cuda.is_available():
        gpu_geometry = WheelKinematics(model, "cuda")
        with torch.inference_mode():
            for subset in (worlds, worlds[:2], worlds.flip(0), worlds[1:4]):
                expected = geometry.lowest_point(qpos, subset, qpos[subset, 3:7])
                actual = gpu_geometry.lowest_point(qpos.cuda(), subset.cuda(), qpos[subset, 3:7].cuda())
                torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-5)
    for i, world in enumerate(worlds.tolist()):
        data.qpos[:] = samples[world]
        data.qpos[2] = -lowest[i]
        mujoco.mj_forward(model, data)
        bottoms = []
        for side in ("left", "right"):
            wheel = model.geom(f"robot/{side}_wheel_geom").id
            axis_z = data.geom_xmat[wheel, 8]
            radius, half_width = model.geom_size[wheel, :2]
            bottoms.append(data.geom_xpos[wheel, 2] - radius*np.sqrt(max(0, 1-axis_z**2))
                           - half_width*abs(axis_z))
        assert abs(min(bottoms)) < 1e-6
