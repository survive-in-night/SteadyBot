"""Run an isolated PPO benchmark or collect repeatable physics traces.

Pass "bench", "profile", "verify", "hold" or a new trace .pt filename, then the input checkpoint,
then steadybot.entrypoints.train arguments with --_probe-envs instead of
--num-envs. The probe uses a temporary run directory, no viewer.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
import mjlab.tasks  # noqa: F401 - register environments before the custom runner

from steadybot.entrypoints.train import main
from steadybot.training.mjlab_pipeline.runner import SteadyBotOnPolicyRunner


def benchmark(runner, env):
    iterations = int(os.getenv("STEADYBOT_BENCH_ITERATIONS", "25"))
    print("Runner", sys.modules[SteadyBotOnPolicyRunner.__module__].__file__)
    samples = []
    log = runner.logger.log
    calls = {"step": [], "forward": []}

    def instrument(obj, name, label):
        calls[label] = []
        original = getattr(obj, name)

        def timed(*args, **kwargs):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            result = original(*args, **kwargs)
            end.record()
            calls[label].append((start, end))
            return result

        setattr(obj, name, timed)

    def report(**kw):
        torch.cuda.synchronize()
        elapsed = kw["collect_time"] + kw["learn_time"]
        row = dict(seconds=elapsed, ppo=kw["learn_time"], clock=time.time(),
                   steps=env.num_envs * runner.cfg["num_steps_per_env"],
                   memory_mb=torch.cuda.max_memory_reserved() / 2**20)
        for key, events in calls.items():
            row[key] = sum(a.elapsed_time(b) for a, b in events) / 1000
            events.clear()
        samples.append(row)
        print("BENCH", json.dumps(row))
        log(**kw)

    for name in calls:
        instrument(env.sim, name, name)
    for obj, name, label in ((env, "_reset_idx", "reset"), (runner.alg, "act", "policy"),
                             (env.reward_manager, "compute", "reward"),
                             (runner.alg, "process_env_step", "storage")):
        instrument(obj, name, label)
    runner.logger.log = report
    runner.save = lambda *args, **kwargs: None
    original_learn(runner, iterations)
    assert len(samples) == iterations


@torch.inference_mode()
def profile(runner, env):
    """Time individual graphs on a disposable rollout, never the live simulator."""
    import mujoco_warp as mjw
    import warp as wp
    from mujoco_warp._src import collision_driver
    from steadybot.training.mjlab_pipeline.physics import _solve

    sim = env.sim
    m, d = sim.wp_model, sim.wp_data
    actor = runner.get_inference_policy()
    obs = runner.env.get_observations()
    for _ in range(64):
        obs, _, done, _ = runner.env.step(actor(obs))
        actor.reset(done)

    with wp.ScopedDevice(sim.wp_device):
        def measure(label, operation):
            with wp.ScopedCapture() as capture:
                operation()
            wp.capture_launch(capture.graph)
            wp.synchronize_device()
            start = time.perf_counter()
            for _ in range(40):
                wp.capture_launch(capture.graph)
            wp.synchronize_device()
            print("PROFILE", label, (time.perf_counter() - start) * 25, "ms")

        print("PROFILE max rows", wp.to_torch(d.nefc).max().item())
        measure("solver_full", lambda: mjw.solve(m, d))
        expected = wp.to_torch(d.qacc).clone()
        for width in (32, 64, 96, 128):
            measure(f"solver_{width}", lambda: _solve(m, d, width))
            print("PROFILE acceleration error", (wp.to_torch(d.qacc) - expected).abs().max().item())
        measure("collision", lambda: collision_driver.collision(m, d))
        # Restore the matching constraint rows before integration.
        mjw.forward(m, d)
        measure("implicit", lambda: mjw.implicit(m, d))


def solver_pair(sim):
    """Replay exactly the same contact rows, without re-running collision detection."""
    import mujoco_warp as mjw
    import warp as wp
    from steadybot.training.mjlab_pipeline.physics import _solve

    m, d = sim.wp_model, sim.wp_data
    with wp.ScopedDevice(sim.wp_device):
        with wp.ScopedCapture() as full:
            mjw.solve(m, d)
        with wp.ScopedCapture() as adaptive:
            _solve(m, d, 64)

    def replay(graph):
        wp.capture_launch(graph)
        rows = wp.to_torch(d.nefc)
        force = wp.to_torch(d.efc.force)
        mask = torch.arange(force.shape[1], device=force.device) >= rows[:, None]
        return torch.cat((wp.to_torch(d.qacc), wp.to_torch(d.qfrc_constraint),
                          force.masked_fill(mask, 0), wp.to_torch(d.solver_niter).reshape(len(rows), -1)), dim=1)

    def compare():
        baseline = replay(full.graph)
        repeat = replay(full.graph)
        candidate = replay(adaptive.graph)
        return torch.stack([(other - baseline).abs().amax(dim=1) for other in (repeat, candidate)])

    return compare


@torch.inference_mode()
def trace(runner, env, output):
    import warp as wp
    import mujoco_warp as mjw

    actor = runner.get_inference_policy()
    obs = runner.env.get_observations()
    data = env.sim.wp_data
    ids = torch.arange(data.naconmax, device=env.device, dtype=torch.int32)
    force = wp.empty(data.naconmax, dtype=wp.spatial_vector, device=env.sim.wp_device)
    world = wp.to_torch(data.contact.worldid)
    nacon = wp.to_torch(data.nacon)
    history = []
    verify = solver_pair(env.sim) if output is None else None
    generator = torch.Generator(device=env.device).manual_seed(742)
    for i in range(600):
        action = (torch.randn((env.num_envs, 8), generator=generator, device=env.device) * .2
                  if i < 32 else actor(obs))
        obs, rewards, dones, _ = runner.env.step(action)
        actor.reset(dones)
        if verify:
            history.append(verify())
            continue
        nefc = wp.to_torch(data.nefc)
        mjw.contact_force(env.sim.wp_model, data, wp.from_torch(ids), True, force)
        active = ids < nacon[0]
        contacts = torch.zeros((env.num_envs, 2), device=env.device)
        impulse = wp.to_torch(force)[:, :3].norm(dim=1) * env.physics_dt
        contacts.index_add_(0, world.masked_fill(~active, 0).long(),
                            torch.stack((active, impulse.masked_fill(~active, 0)), dim=1))
        state = [wp.to_torch(data.qpos), wp.to_torch(data.qvel), nefc[:, None],
                 contacts,
                 rewards.reshape(-1, 1), dones.reshape(-1, 1),
                 env.scene["robot"].data.projected_gravity_b]
        if hasattr(env, "pursuit"):
            state.extend([env.pursuit.distance[:, None], env.pursuit.stages.good[:, None]])
        history.append(torch.cat(state, dim=1))
        if i == 31:
            env.reset(seed=742)
            obs = runner.env.get_observations()
    result = torch.stack(history).cpu()
    assert result.isfinite().all()
    if verify:
        print("SOLVER mean/max", result.mean((0, 2)), result.amax((0, 2)))
        assert result[:, 1].mean() <= result[:, 0].mean() * 1.1 + 1e-6
    else:
        torch.save(result, output)
    print("TRACE", result.shape)


@torch.inference_mode()
def hold(runner, env):
    """Diagnostic starts inside the target, with the original stopping criteria."""
    actor = runner.get_inference_policy()
    env.reset(seed=742)
    path = env.pursuit
    path.spawn_offset.zero_()
    path.refresh(env)
    obs = runner.env.get_observations()
    best = torch.zeros_like(path.stages.good)
    inside = torch.zeros_like(best)
    for _ in range(250):
        obs, _, dones, _ = runner.env.step(actor(obs))
        actor.reset(dones)
        best = torch.maximum(best, path.stages.good)
        inside += path.distance <= path.stationary["radius_m"]
    print("HOLD", "inside seconds", inside.float().mean().item() * env.step_dt,
          "best stationary seconds", best.float().mean().item() * env.step_dt,
          "completed", (best * env.step_dt >= path.stationary["hold_s"]).sum().item())


def run(self, *args, **kwargs):
    self.load(checkpoint)
    env = self._steadybot_training_env.unwrapped
    print("PHYSICS", env.sim.use_cuda_graph, env.sim.wp_model.opt.broadphase,
          env.sim.wp_model.nv, env.sim.wp_model.ngeom, env.sim.wp_model.block_dim)
    if mode == "bench":
        benchmark(self, env)
    elif mode == "profile":
        profile(self, env)
    elif mode == "verify":
        trace(self, env, None)
    elif mode == "hold":
        hold(self, env)
    else:
        trace(self, env, Path(mode))


if __name__ == "__main__":
    mode, checkpoint = sys.argv[1:3]
    if mode not in {"bench", "profile", "verify", "hold"} and (Path(mode).exists() or not mode.endswith(".pt")):
        raise ValueError("Provide a new trace .pt path or bench, verify, hold")
    del sys.argv[1:3]
    original_learn = SteadyBotOnPolicyRunner.learn
    SteadyBotOnPolicyRunner.learn = run
    main()
