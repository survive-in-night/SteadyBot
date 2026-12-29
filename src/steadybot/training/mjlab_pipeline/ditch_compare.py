"""Compare a saved joint gap policy with current settings, including optional training help."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .ditch import Ditch, SOLO_SEED, SOLO_TRIALS
from .jump_eval import evaluate
from .mit_eval import check_pairs
from .precision import set_command_precision
from .scenario_dsl import load_scenario_program


def start_digest(env, sensors):
    """Check all paired groups. Exclude only the intentionally changed XYZ command."""
    data, model = env.sim.data, env.sim.model
    motor = env.action_manager.get_term("torque")
    d = env.jump.ditch
    fields = dict(qpos=data.qpos, qvel=data.qvel, heading=d.heading, width=d.width,
                  sensors=sensors[:, :-3], encoder=env.scene["robot"].data.encoder_bias)
    for k in ("body_mass", "body_ipos", "body_inertia", "body_iquat", "dof_damping", "geom_friction"):
        fields[k] = getattr(model, k)
    for k in ("mit_gains", "strength_scale", "battery_scale", "response_time_scale",
              "dead_zone", "thermal_scale", "delay_jitter_steps"):
        fields[k] = getattr(motor, k)
    digest = hashlib.sha256()
    for name, value in fields.items():
        digest.update(check_pairs(value, name).cpu().numpy().tobytes())
    return digest.hexdigest()


def compare(checkpoint, *, saved=False, sweep=False):
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)
    info, update = snapshot["infos"], snapshot["iter"] + 1
    del snapshot
    level = info["ditch_state"][0]
    prior = info["jump"]["universal"]["ditch"]
    cfg = dict(prior if saved else load_scenario_program(
        Path("modes/universal_c/joint.json")).document["jump"]["universal"]["ditch"])
    for name in ("widths_m", "approach_m", "yaw_by_level_deg"):
        if cfg[name] != prior[name]:
            raise ValueError(f"Unpaired courses: {name}")
    cfg.pop("stairs", None)
    cfg.update(replay_fraction=0., preview_fraction=0., fraction=1.)
    variants = {"solo": (0., 0.)}
    if not saved:
        variants["assisted"] = (1., 1.)
        if sweep:
            variants.update(legs=(1., 0.), wheels=(0., 1.), light=(.5, .5),
                            strong_legs=(2., 1.), light_legs=(.5, 1.), strong_wheels=(1., 2.))

    def trial(w, policy, env, actor):
        env.paired_trials = SOLO_TRIALS
        j = env.jump
        j.guide.off = True
        j.ditch = d = Ditch(env, cfg)
        d.restore(level, 0)
        if saved:
            fine = info.get("compute", {}).get("fine_commands", False)
        else:
            from .config_overlay import load_overlay
            fine = load_overlay(Path("modes/universal_c/joint_training.json"))["compute"]["fine_commands"]
            d.schedule(update)
            # Apply the residual to every paired assisted world, keeping the
            # first 128 fully autonomous, just like the progression gate.
            d.guided[SOLO_TRIALS:] = True
            gains = d.width.new_tensor(list(variants.values())).repeat_interleave(SOLO_TRIALS, 0)
            d.bias = d.bias * gains[:, :1]
            d.assist = dict(d.assist, wheel=d.assist["wheel"] * gains[:, 1])
        set_command_precision(actor, fine)
        w.seed(SOLO_SEED)
        env.steadybot_episode_counters.zero_()
        env.instruments.last.fill_(-1)
        obs, _ = w.reset()
        policy.reset()
        fingerprint = start_digest(env, obs[actor.obs_groups[0]])
        assert (d.width == d.target).all()
        alive = torch.ones_like(d.active)
        won, cue, flight, bank, clean, stable, helped = [torch.zeros_like(alive) for _ in range(7)]
        vx, distance, approach, height = [torch.zeros_like(d.width) for _ in range(4)]
        for t in range(int(cfg["timeout_s"] / env.step_dt) + 2):
            action = policy(obs)
            obs, _, done, _ = w.step(action)
            ended = done.flatten().bool()
            policy.reset(ended)
            won |= alive & (d.result == 1)
            alive &= ~ended & (d.result < 0)
            approach.copy_(torch.where(alive & ~cue & d.triggered, j.xy_speed, approach))
            cue |= alive & d.triggered
            first = alive & ~flight & (j.flight > 0)
            vx.copy_(torch.where(first, d.launch_speed, vx))
            distance.copy_(torch.where(first, d.launch_distance, distance))
            flight |= first
            height.copy_(torch.where(alive, torch.maximum(height, d.clearance), height))
            clean |= alive & ~bank & d.crossed & j.touchdown
            bank |= alive & d.crossed
            stable |= alive & d.settled
            helped |= alive & (d.help_used > 0)
            if t % 50 == 49 and not alive.any().item():
                break
        if alive.any() or helped[:SOLO_TRIALS].any():
            raise RuntimeError("Incomplete or assisted solo episode")
        if cfg.get("substep_takeoff") and not hasattr(d, "takeoff"):
            raise RuntimeError("Missing solver-rate contact metric")
        near, far = cfg["flight"]["ideal_departure_m"]
        timely = flight & (distance >= near) & (distance <= far)
        report = dict(checkpoint=checkpoint.name, starts=fingerprint, seed=SOLO_SEED,
                      trials=SOLO_TRIALS, width_m=float(d.target), fine_commands=fine,
                      speed_m_s=cfg["speed_by_level"][level], variants={})
        for i, name in enumerate(variants):
            rows = slice(i * SOLO_TRIALS, (i + 1) * SOLO_TRIALS)
            def median(values, selected):
                data = values[rows][selected[rows]]
                return round(data.median().item(), 5) if data.numel() else None
            counts = dict(flight=flight, timely=timely, crossed=bank | won, direct=clean,
                          stabilized=stable | won, stopped=won, clean_stops=clean & won, push_help=helped)
            report["variants"][name] = dict(
                **{k: int(v[rows].sum()) for k, v in counts.items()},
                cue_speed=median(approach, cue), launch_vx=median(vx, flight),
                launch_m=median(distance, flight), clearance_m=median(height, flight))
        return report

    # Keep the reset batch shape identical for the reference run. Several
    # randomizers draw full-batch tensors before sharing the first 128 rows.
    batches = 8 if sweep else 2
    return evaluate(checkpoint, scenario=Path("modes/universal_c/ditch.json"), seed=SOLO_SEED,
                    mit_trials=range(batches), terrain_trials=True, callback=trial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--saved", action="store_true", help="Use the original course and actor quantizer")
    parser.add_argument("--sweep", action="store_true", help="Include alternate residual strengths")
    parser.add_argument("--reference", type=Path, help="Require the same initial conditions as this report")
    args = parser.parse_args()
    result = compare(args.checkpoint, saved=args.saved, sweep=args.sweep)
    if args.reference:
        previous = json.loads(args.reference.read_text())
        if any(previous[key] != result[key] for key in ("checkpoint", "starts", "width_m", "seed", "trials")):
            raise RuntimeError("Comparison used different initial conditions or weights")
    args.output.write_text(json.dumps(result, indent=2))
    print(result, flush=True)
