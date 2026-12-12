import pytest
import torch
import warp as wp
import mujoco
import mujoco_warp as mjw
from mjlab.sim.sim import Simulation, SimulationCfg

from steadybot.training.mjlab_pipeline.physics import configure_physics


@pytest.mark.skipif(not torch.cuda.is_available() or mjw.__version__ != "3.8.1",
                    reason="requires the supported Warp CUDA backend")
def test_solver_dispatch_preserves_busy_world(monkeypatch):
    wp.init()
    spheres = "".join(
        f'<geom type="sphere" size=".05" pos="{x * .12} {y * .12} 0"/>'
        for x in range(-2, 3) for y in range(-2, 3)
    )
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
        f'<body pos="0 0 .1"><freejoint/>{spheres}'
        '<geom type="sphere" size=".05" pos="0 0 -.002"/></body></worldbody></mujoco>'
    )
    sim = Simulation(8, SimulationCfg(nconmax=48, njmax=512), model, "cuda:0")
    original = sim.step_graph, sim.forward_graph
    monkeypatch.setenv("STEADYBOT_PHYSICS_PROFILE", "optimized")
    assert configure_physics(sim)
    optimized = sim.step_graph, sim.forward_graph

    def run(graphs, busy):
        sim.step_graph, sim.forward_graph = graphs
        sim.reset()
        wp.to_torch(sim.wp_data.qpos)[-1, 2] = .049 if busy else .051
        sim.forward()
        count = wp.to_torch(sim.wp_data.nefc).max().item()
        assert count > 0 and (count > 64) == busy
        sim.step()
        wp.synchronize()
        return wp.to_torch(sim.wp_data.qvel).clone()

    for busy in [False, True, False]:
        torch.testing.assert_close(run(original, busy), run(optimized, busy), atol=1e-5, rtol=1e-5)
