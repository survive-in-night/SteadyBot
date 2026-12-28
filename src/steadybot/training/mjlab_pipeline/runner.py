"""SteadyBot runner additions that do not alter rsl_rl's PPO implementation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from mjlab.rl import MjlabOnPolicyRunner

from .live_bridge import ResilientLiveBridge, LiveVecEnvProxy, LiveViewConfig
from steadybot.domain.motion import DEFAULT_MORPHOLOGY


class SteadyBotOnPolicyRunner(MjlabOnPolicyRunner):
    """Publish an atomic ``latest.pt`` beside ordinary rsl_rl checkpoints."""

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None,
                 device: str = "cpu", **kwargs) -> None:
        self._steadybot_training_env = env
        self.mit_mode = env.unwrapped.cfg.actions["torque"].mit_mode
        if os.getenv("STEADYBOT_PHYSICS_PROFILE", "default") != "default":
            from .physics import configure_physics
            configure_physics(env.unwrapped.sim)
        self.live_bridge: ResilientLiveBridge | None = None
        live_cfg = LiveViewConfig.from_environment()
        is_primary = os.getenv("RANK", "0") == "0"
        if live_cfg.enabled and is_primary and log_dir is not None:
            self.live_bridge = ResilientLiveBridge(env, log_dir, live_cfg)
            env = LiveVecEnvProxy(env, self.live_bridge)
        # Per-world validation in SteadyBotPPO precedes normalization and losses.
        if train_cfg["algorithm"]["class_name"].endswith(("SteadyBotPPO", "ObjectivePPO")):
            train_cfg["check_for_nan"] = False
        program = self._steadybot_training_env.unwrapped.cfg.commands["motion"].scenario_program
        objectives = (program or {}).get("ppo_objectives")
        if objectives:
            train_cfg["critic"]["objectives"] = len(objectives)
        self.velocity_cfg = getattr(env.unwrapped.cfg.commands["motion"],"velocity_estimation",None)
        if self.velocity_cfg:
            train_cfg["actor"]["velocity_estimation"]=self.velocity_cfg
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        self.compute = getattr(self._steadybot_training_env.unwrapped.cfg.commands["motion"], "policy_compute", {})
        if self.compute:
            from .precision import configure_precision
            configure_precision(self.alg.actor, **self.compute)
            configure_precision(self.alg.critic, precision=self.compute.get("precision", "fp32"))
            print("Policy compute", self.compute)
        self.jump = (program or {}).get("jump")
        link_mm = round(1000 * (self.jump or {}).get("link_m", .1))
        self.jump_geometry = "center55" if link_mm == 100 else f"center55-{link_mm}"
        if (self.jump or {}).get("universal"):
            self.jump_geometry+="-dual"
            if self.jump["universal"].get("knee_max_deg", 26) == 100:
                self.jump_geometry += "-full-knee"
            self.alg.actor.diagnostics=log_dir is not None
            if log_dir is not None:
                env.unwrapped.universal_actor=self.alg.actor
        self.alg.staged_pursuit = bool(self.jump) or bool((program or {}).get("group_weights"))
        # Within a rollout this actor starts each new episode with zero valid
        # context. Only the initial context of each world is needed for replay.
        # Moving targets use the same recurrent state as ReachPoint. Keeping
        # every step's state costs 24.2 GiB at 96 steps and 16,384 worlds.
        terrain_pursuit = (
            self.alg.staged_pursuit and ("terrain_seed" in program or self.jump is not None)
            and hasattr(self.alg.actor, "replay_worlds") and not self.alg.critic.is_recurrent
        )
        self.alg.replay_initial_context = terrain_pursuit or (program or {}).get("adaptive_reach_rewards") in ("hold_v3", "return_v4")
        replay = os.getenv("STEADYBOT_PPO_REPLAY", "graph")
        if (self.alg.replay_initial_context and self.alg.staged_pursuit
                and hasattr(self.alg.actor, "replay_worlds") and not self.alg.critic.is_recurrent
                and replay in ("graph", "eager")):
            self.alg.enable_world_replay(capture=replay == "graph")
            print("[PPO] Reset-aware world replay", replay, flush=True)
        if self.compute and (program or {}).get("family") == "stand" and self.alg.actor.is_recurrent and not self.alg.critic.is_recurrent:
            self.alg.enable_compact_rollout()
        # Match the saved 150-iteration ReachPoint reference before the
        # regular 500-update evaluations.
        self.terrain = "terrain_seed" in (program or {})
        self.reach_reference_iteration = 150 if (program or {}).get("adaptive_reach_rewards") == "return_v4" else None
        self.alg.adaptive_lr_ceiling = 3e-5 if (program or {}).get("adaptive_reach_rewards") in ("hold_v3", "return_v4") else 5e-5
        if objectives:
            self.alg.configure_objectives(self._steadybot_training_env.unwrapped, objectives, program["ppo_passes"])
        if self.velocity_cfg and log_dir is not None:
            if replay not in ("graph","eager") or not terrain_pursuit:
                raise ValueError("Physical profile requires reset-aware world replay")
            from .velocity import Rollout
            self.alg.velocity=Rollout(self.alg,env.unwrapped,self.velocity_cfg)
        self._imitation_state = None
        if (self.jump or {}).get("imitation") and log_dir is not None:
            from .jump_imitation import Imitation
            self.alg.imitation = Imitation(self.alg,env.unwrapped,self.jump["imitation"])
        self._steadybot_action_std_min = float(os.getenv("STEADYBOT_ACTION_STD_MIN", "0.05"))
        self._steadybot_action_std_max = float(os.getenv("STEADYBOT_ACTION_STD_MAX", "1.0"))
        initial_action_std = float(os.getenv("STEADYBOT_INITIAL_ACTION_STD", "1.0"))
        self.lr_decay = json.loads(os.getenv("STEADYBOT_LR_DECAY", "null"))
        self.lr_decay_updates = 0
        warm_start = os.getenv("STEADYBOT_INITIALIZE_ACTOR")
        if warm_start:
            self.load(
                warm_start, load_cfg={"actor": True}, strict=True,
                map_location=device,
            )
            print(f"[WARM START] Loaded actor/normalizer; reset PPO state from {warm_start}")
        self._set_or_clamp_action_std(initial_action_std if warm_start and not self.velocity_cfg else None)
        requested_lr = float(train_cfg["algorithm"]["learning_rate"])
        if self.terrain:
            self.alg.adaptive_lr_ceiling = requested_lr
        actual_lr = float(self.alg.optimizer.param_groups[0]["lr"])
        print(json.dumps({
            "ppo_learning_rate": {
                "requested": requested_lr,
                "initial": float(self.alg.learning_rate),
                "optimizer": actual_lr,
                "schedule": self.alg.schedule,
                "desired_kl": self.alg.desired_kl,
            }
        }))
        original_update = self.alg.update

        def update_with_metrics():
            if self.live_bridge is not None:
                self.live_bridge.update_training(
                    self.current_learning_iteration, "ppo_update"
                )
            started = time.perf_counter()
            if self.lr_decay:
                initial, half_life, floor = self.lr_decay
                rate = max(floor, initial * 2 ** (-self.lr_decay_updates / half_life))
                self.alg.learning_rate = rate
                for group in self.alg.optimizer.param_groups:
                    group["lr"] = rate
            if (self.jump or {}).get("universal"):
                from .universal import cosine_lr
                self.alg.learning_rate = cosine_lr(
                    requested_lr, self.jump["universal"], self._steadybot_training_env.unwrapped.ppo_updates
                )
                mopd = getattr(self.alg.imitation, "mopd", None)
                if mopd is not None:
                    self.alg.learning_rate *= mopd.lr_scale
                for group in self.alg.optimizer.param_groups:
                    group["lr"]=self.alg.learning_rate
            result = original_update()
            if (self.jump or {}).get("universal"):
                self._steadybot_training_env.unwrapped.ppo_updates += 1
            if getattr(self.alg,"imitation",None) is not None:
                used_pose = self.alg.imitation.guide.fade
                result["assistance_multiplier"]=self.alg.imitation.finish()
                wheels = self.alg.imitation.guide.wheels
                if wheels is not None:
                    wheels.loss = float(result.pop("movement_anchor")) * wheels.cfg["loss"]
                    result["wheel_imitation"] = wheels.loss
                    if wheels.legs is not None:
                        for i, group in enumerate(("hip", "knee", "roll")):
                            key = group + "_imitation"
                            result[key] *= wheels.legs.cfg[group]["loss"]
                            wheels.legs.losses[i] = result[key]
                        result["total_imitation"] = wheels.loss + sum(wheels.legs.losses)
                        if self.alg.imitation.combined:
                            for key, name in (("imitation_angles", "angles"), ("imitation_height", "height")):
                                gain = used_pose if name == "height" else 1.
                                result["total_imitation"] += result[key] * gain * self.alg.imitation.cfg[name]
                            result["jump_help"] = self.alg.imitation.guide.jump_factor
                            result["get_up_help"] = self.alg.imitation.guide.rise_factor
                            for mode, counts in self.alg.imitation.gate.get("report", {}).items():
                                if mode in ("supine", "prone"):
                                    result[f"solo_{mode}_stood"] = counts["stood"] / counts["trials"]
                                if mode in ("stationary", "moving"):
                                    for metric in ("lift", "landed"):
                                        result[f"solo_{mode}_{metric}"] = counts[metric] / counts["trials"]
            if self.lr_decay:
                self.lr_decay_updates += 1
            self._set_or_clamp_action_std()
            if self.live_bridge is not None:
                self.live_bridge.ppo_update_ms = (time.perf_counter() - started) * 1000.0
            result["learning_rate"] = float(self.alg.optimizer.param_groups[0]["lr"])
            stages = getattr(getattr(self._steadybot_training_env.unwrapped, "pursuit", None), "stages", None)
            if self.jump:
                jump = self._steadybot_training_env.unwrapped.jump
                if hasattr(jump, "ditch"):
                    # The saved Jump Mix gate predates distillation. It is not
                    # an evaluation of the current student's retained skills.
                    for name in tuple(result):
                        if name.startswith("solo_"):
                            del result[name]
                    transfer = self.jump["universal"].get("mopd")
                    joint = transfer and transfer.get("joint_ppo")
                    jump.ditch.advance(promote=transfer is None or joint)
                    if joint:
                        result["reach_world_fraction"] = (jump.task == 7).float().mean().item()
                        if jump.ditch.stair_plan:
                            result["stair_target_m"] = jump.ditch.rise_limit.item()
                        result["ditch_yaw_deg"] = jump.ditch.cfg["yaw_by_level_deg"][jump.ditch.level]
                        course_cfg = jump.ditch.cfg
                        if "speed_by_level" in course_cfg:
                            result["ditch_target_speed"] = course_cfg["speed_by_level"][jump.ditch.level]
                        if mopd is not None and mopd.reach_rate is not None:
                            result["reach_solo"] = mopd.reach_rate
                            result["reach_teacher_weight"] = mopd.reach_weight
                            if mopd.replay is not None:
                                result["reach_extra_replays"] = mopd.replay.extra_reach
                        for label, rate in zip(("stand", "reach"), jump.skills.retention):
                            if rate is not None:
                                result["legacy_" + label] = rate
                    result["ditch_width_m"] = jump.ditch.cfg["widths_m"][jump.ditch.level]
                    if jump.ditch.rate >= 0:
                        result["ditch_success"] = jump.ditch.rate
                    if jump.ditch.solo_interval:
                        result["ditch_solo_streak"] = jump.ditch.streak
                        if jump.ditch.training_rate >= 0:
                            result["ditch_ppo_success"] = jump.ditch.training_rate
                        if jump.ditch.last_solo:
                            result["ditch_solo_width_m"] = jump.ditch.last_solo["width"]
                    result["ditch_push_help"] = jump.ditch.help_scale.item()
                    result["ditch_all_crossings"] = (jump.total[0] / jump.total[1].clamp_min(1)).item()
                    count, vx, vz = jump.ditch.takeoff_stats.tolist()
                    if count:
                        result["ditch_takeoff_vx"] = vx / count
                        result["ditch_takeoff_vz"] = vz / count
                    jump.ditch.takeoff_stats.zero_()
                    # The old Jump Mix rates in the checkpoint are stale here.
                    return result
                if "universal" in self.jump:
                    steps = (self.current_learning_iteration + 1) * self.cfg["num_steps_per_env"]
                    if (self.logger.log_dir and jump.skills.probe_due(steps)
                            and (Path(self.logger.log_dir) / "provenance.json").is_file()):
                        self._check_stand(jump.skills)
                    if jump.skills.stand_eval >= 0:
                        result["stand_eval"] = jump.skills.stand_eval
                    result["stand_windows"] = jump.skills.windows
                    if jump.mix is not None and jump.mix.course:
                        result.update(reach_level=jump.skills.reach_level + 1,
                                      reach_mastery=jump.skills.reach_mastery,
                                      reach_hold_rate=jump.skills.reach_rate)
                    imitation_key = "wheel_imitation" if "wheel_imitation" in result else "imitation_angles"
                    if "total_imitation" in result:
                        imitation_key = "total_imitation"
                    jump.metrics=[float(result.get(k,0)) for k in ("surrogate","value","velocity_loss",imitation_key,"learning_rate")]
                from .jump_skills import SKILLS
                result.update({f"skill_{k}":v for k,v in zip(SKILLS,jump.skills.rates) if v>=0})
                if jump.mix is not None:
                    from .jump_skills import EXTRA
                    result.update({f"skill_{k}":v for k,v in zip(EXTRA,jump.skills.extra) if v>=0})
                if jump.guide is not None:
                    result.update({f"jump_{k}":v for k,v in zip(("lift","stable","accurate"),jump.skills.jump_rates) if v>=0})
                result["jump_stage"] = jump.level
                result["jump_success"] = (jump.total[0]/jump.total[1].clamp_min(1)).item()
            if stages is not None and stages.adaptive_reach:
                result["reach_speed_mix"] = stages.mix
                result["reach_useful_start_rate"] = stages.start_rate
                stages.mix = stages.pending_mix
                stages.learning_rate = result["learning_rate"]
            return result

        self.alg.update = update_with_metrics
        if self.jump:
            jump_log = self.logger.log

            def log_jump(*args, **kwargs):
                value = jump_log(*args, **kwargs)
                it = self.current_learning_iteration
                # Keep the first updated controller for the wheel comparison as
                # well as the usual periodic checkpoints.
                if self.logger.log_dir and (it+1 in self._jump_evaluations or
                                            it == getattr(self, "_wheel_first_update", None)):
                    self.log_checkpoint_for_comparison(it)
                return value

            self.logger.log = log_jump
        if self.live_bridge is not None:
            original_log = self.logger.log

            def log_with_live_metrics(*args, **log_kwargs):
                iteration = int(log_kwargs.get("it", self.current_learning_iteration))
                collect = float(log_kwargs.get("collect_time", 0.0))
                learn = float(log_kwargs.get("learn_time", 0.0))
                elapsed = collect + learn
                fps = (
                    self.env.num_envs * self.cfg["num_steps_per_env"] / elapsed
                    if elapsed > 0 else 0.0
                )
                assert self.live_bridge is not None
                self.live_bridge.update_training(iteration, "rollout", fps)
                value = original_log(*args, **log_kwargs)
                if not self.terrain and not self.jump and (iteration + 1) % 500 == 0 and self.logger.log_dir:
                    self.log_checkpoint_for_comparison(iteration)
                return value

            self.logger.log = log_with_live_metrics

    def _set_or_clamp_action_std(self, reset_to: float | None = None) -> None:
        distribution = self.alg.actor.distribution
        parameter = getattr(distribution, "std_param", None)
        logarithmic = False
        if parameter is None:
            parameter = getattr(distribution, "log_std_param", None)
            logarithmic = True
        if parameter is None:
            raise RuntimeError("actor distribution exposes no trainable action std")
        with torch.no_grad():
            if reset_to is not None:
                parameter.fill_(
                    float(np.log(reset_to)) if logarithmic else float(reset_to)
                )
            if logarithmic:
                parameter.clamp_(
                    float(np.log(self._steadybot_action_std_min)),
                    float(np.log(self._steadybot_action_std_max)),
                )
            else:
                parameter.clamp_(self._steadybot_action_std_min, self._steadybot_action_std_max)

    def learn(self, num_learning_iterations: int,
              init_at_random_ep_len: bool = False) -> None:
        # RSL-RL publishes the current iteration only after alg.update().
        if (self.jump or {}).get("universal"):
            training_env = self._steadybot_training_env.unwrapped
            training_env.ppo_updates = self.current_learning_iteration
            course = getattr(getattr(training_env, "jump", None), "ditch", None)
            if course is not None and course.stair_plan:
                course.schedule(training_env.ppo_updates)
            # The wrapper initially spawned Stand before the checkpoint was loaded.
            warm = self.jump["universal"].get("map_spawn", {}).get("stand_updates")
            if (warm and self.current_learning_iteration >= warm) or hasattr(getattr(training_env, "jump", None), "ditch"):
                self._steadybot_training_env.reset()
            if course is not None and course.solo_interval:
                gaps = course.width[:course.gap_count]
                print(f"[Joint starts] mix={training_env.num_envs - course.count} "
                      f"stairs={course.count - course.gap_count} ditches={course.gap_count} "
                      f"current={int((gaps == course.target).sum())} "
                      f"preview={int((gaps > course.target).sum())} replay={int((gaps < course.target).sum())} "
                      f"solo={course.cfg['threshold']:.0%} x{course.cfg['windows']} "
                      f"every {course.solo_interval} updates", flush=True)
        if self.live_bridge is not None:
            self.live_bridge.update_training(
                self.current_learning_iteration, "rollout"
            )
        try:
            program = self._steadybot_training_env.unwrapped.cfg.commands["motion"].scenario_program
            course = program and any(s["success"]["operator"] == "course_complete" for s in program["scenarios"])
            if getattr(self.alg,"imitation",None) is not None:
                self.alg.imitation.start(self.alg.actor,self._imitation_state)
                self._imitation_state=None
            self._jump_evaluations=(0,100,250,500)
            if getattr(self.alg,"imitation",None) is not None:
                start=self.current_learning_iteration-self.alg.imitation.updates
                self._jump_evaluations=tuple(start+i for i in (0,100,250,500,800))
                if "min_push_gain" in self.jump:
                    self._jump_evaluations += tuple(range(1500, self.current_learning_iteration+num_learning_iterations, 500))
            self._final_iteration = self.current_learning_iteration + num_learning_iterations - 1
            if ((os.getenv("STEADYBOT_WHEEL_BASELINE") or os.getenv("STEADYBOT_UPGRADE_TERRAIN_WHEELS") == "1")
                    and (self.jump or {}).get("universal", {}).get("focus") == "reach_terrain"):
                self._wheel_first_update = self.current_learning_iteration
            if (self.jump or {}).get("universal"):
                self._jump_evaluations=(0,100,250,*range(500,10001,500))
                u = self.jump["universal"]
                solo_interval = u.get("ditch", {}).get("solo_interval")
                if "mopd" in u and (os.getenv("STEADYBOT_BC_DATA") or solo_interval):
                    start = u["lr_start_step"]
                    interval = solo_interval or (100 if u["mopd"].get("joint_ppo") else 50)
                    self._jump_evaluations = {start + 50, *range(start + interval, self._final_iteration + 2, interval)}
            if self.jump and self.current_learning_iteration == 0 and self.logger.log_dir and (Path(self.logger.log_dir)/"provenance.json").is_file():
                self.save(str(Path(self.logger.log_dir) / "initial.pt"))
            super().learn(num_learning_iterations, init_at_random_ep_len and not course)
        except BaseException as exc:
            if self.live_bridge is not None:
                self.live_bridge.close(fault=f"{type(exc).__name__}: {exc}")
            raise
        else:
            if self.live_bridge is not None:
                self.live_bridge.close()
        finally:
            # rsl_rl only stops external tracking writers. Flush TensorBoard
            # before a Windows preflight removes its temporary run directory.
            if getattr(self.logger, "logger_type", None) == "tensorboard" and self.logger.writer:
                self.logger.writer.close()

    def _check_transfer(self, checkpoint, updates, infos=None):
        output = checkpoint.parent / "evaluations" / str(updates)
        output.mkdir(parents=True, exist_ok=True)
        if self.live_bridge:
            self.live_bridge.set_evaluating(True)
        try:
            torch.cuda.empty_cache()
            domains = ["ditch", "stop", "mix", "probe"]
            if self.jump["universal"]["mopd"].get("joint_ppo"):
                domains.insert(0, "course")
                if self.jump["universal"]["ditch"].get("stairs"):
                    domains.append("stairs")
            for domain in domains:
                if domain == "course":
                    (output / "course.json").unlink(missing_ok=True)
                with (output / f"{domain}.log").open("w") as stream:
                    result = subprocess.run(
                        [sys.executable, "-u", "-m", "steadybot.training.mjlab_pipeline.demonstrations",
                         domain, str(checkpoint), str(output), "--validation"],
                        stdout=stream, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                print(f"[Solo] {domain} updates={updates} exit={result.returncode}", flush=True)
                if result.returncode:
                    return
                if domain == "course":
                    ditch = self._steadybot_training_env.unwrapped.jump.ditch
                    if ditch.solo_interval:
                        try:
                            report = json.loads((output / "course.json").read_text())
                            changed = ditch.observe_solo(report, updates)
                        except (OSError, ValueError, TypeError) as exc:
                            print(f"[Ditch solo] Invalid report at {updates}: {exc}", flush=True)
                            return
                        if changed:
                            # Publish the decision before longer retention checks
                            # or best-model selection. Weights and iteration stay fixed.
                            tmp = checkpoint.with_suffix(".pt.tmp")
                            self._save_snapshot(str(tmp), infos)
                            os.replace(tmp, checkpoint)
                if domain == "mix":
                    teachers = self.alg.imitation.mopd
                    teachers.restore_reach(checkpoint, updates, teachers.reach_rate)
            from .mopd import save_best
            save_best(checkpoint, output, updates)
        finally:
            if self.live_bridge:
                self.live_bridge.set_evaluating(False)

    def log_checkpoint_for_comparison(self, iteration):
        self.save(str(Path(self.logger.log_dir) / f"model_{iteration}.pt"))

    def _check_wheels(self, checkpoint, baseline):
        """Compare a saved policy without disturbing rollout buffers or training RNG."""
        output = checkpoint.parent / "evaluations"
        output.mkdir(exist_ok=True)
        log = output / f"wheels_{checkpoint.stem}.log"
        report = log.with_suffix(".json")
        if self.live_bridge:
            self.live_bridge.set_evaluating(True)
        try:
            limit = self.jump["universal"]["wheel"]["limit_rad_s"]
            with log.open("w") as stream:
                subprocess.run(
                    [sys.executable, "-m", "steadybot.training.mjlab_pipeline.wheel_eval",
                     str(checkpoint), str(report), str(limit)],
                    env={k: v for k, v in os.environ.items()
                         if not k.startswith("STEADYBOT_LIVE") and k != "STEADYBOT_INITIALIZE_ACTOR"},
                    stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=600,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            before = json.loads(Path(baseline).read_text())[0]
            after = json.loads(report.read_text())[0]
            if before["starts"] != after["starts"] or before["limit"] != after["limit"]:
                raise ValueError("Unmatched wheel trials")
            print(f"[Wheel eval] {checkpoint.stem} " + ", ".join(
                f"{key} {before[key]} -> {after[key]}" for key in ("falls", "holds", "mean_peak_deg", "recovery_s")
            ), flush=True)
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as exc:
            print(f"[Wheel eval] {exc}, see {log}", flush=True)
        finally:
            if self.live_bridge:
                self.live_bridge.set_evaluating(False)

    def _check_stand(self, skills):
        # Use a separate simulator so evaluation cannot overwrite PPO history,
        # consume training RNG, or insert deterministic actions into a rollout.
        import tempfile

        folder = Path(self.logger.log_dir)
        update = self.current_learning_iteration + 1
        output = folder / "evaluations"
        output.mkdir(exist_ok=True)
        log = output / f"stand_{update}.log"
        if self.live_bridge:
            self.live_bridge.set_evaluating(True)
        try:
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                root = Path(temp)
                for name in ("scenario.json", "training.json"):
                    shutil.copyfile(folder / name, root / name)
                checkpoint = root / "probe.pt"
                self._save_snapshot(str(checkpoint))
                report = root / "result.json"
                with log.open("w") as stream:
                    subprocess.run(
                        [sys.executable, "-m", "steadybot.training.mjlab_pipeline.jump_eval",
                         str(checkpoint), "--stand-probe", str(report)],
                        env={k: v for k, v in os.environ.items()
                             if not k.startswith("STEADYBOT_LIVE") and k != "STEADYBOT_INITIALIZE_ACTOR"},
                        stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=180,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                data = json.loads(report.read_text(encoding="utf-8"))
                shutil.copyfile(report, log.with_suffix(".json"))
                skills.observe_stand(data["passed"], data["trials"])
                print(f"[Stand eval] update={update} passed={data['passed']}/128 "
                      f"windows={skills.windows}/3", flush=True)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            skills.windows = 0
            skills.stand_eval = -1.
            print(f"[Stand eval] failed, streak reset. See {log}: {exc}", flush=True)
        finally:
            if self.live_bridge:
                self.live_bridge.set_evaluating(False)

    def _save_snapshot(self, path: str, infos=None) -> None:
        checkpoint_infos = dict(infos or {})
        stages = getattr(getattr(self._steadybot_training_env.unwrapped,"pursuit",None),"stages",None)
        if stages is not None:
            checkpoint_infos["pursuit_curriculum"] = (stages.level, list(map(int, stages.window)), stages.streak)
            if stages.adaptive_reach:
                checkpoint_infos["reach_mastery"] = (stages.mix, stages.pending_mix, stages.start_rate, list(map(int, stages.mastery_window)))
        if self.jump:
            if getattr(self.alg,"imitation",None) is not None:
                checkpoint_infos["jump_imitation"]=self.alg.imitation.state()
            ditch = getattr(self._steadybot_training_env.unwrapped.jump, "ditch", None)
            if ditch is not None:
                checkpoint_infos["ditch_state"] = (ditch.level, ditch.streak)
                if ditch.last_solo:
                    checkpoint_infos["ditch_solo"] = ditch.last_solo
                if ditch.stair_plan:
                    checkpoint_infos["stair_target_m"] = ditch.rise_limit.item()
                mopd = getattr(self.alg.imitation, "mopd", None)
                if mopd is not None:
                    checkpoint_infos["mopd_lr_scale"] = mopd.lr_scale
                    checkpoint_infos["reach_solo"] = mopd.reach_rate
            checkpoint_infos.update(jump=self.jump, jump_initial=Path(path).name == "initial.pt", geometry=self.jump_geometry, jump_level=self._steadybot_training_env.unwrapped.jump.level,
                                    jump_skills=vars(self._steadybot_training_env.unwrapped.jump.skills))
        checkpoint_infos.update({
            "steadybot_checkpoint_schema": 2,
            "mit_mode": self.mit_mode,
            "control_mode": "mit_mode" if self.mit_mode else "torque",
            "actuator_config": (vars(self._steadybot_training_env.unwrapped.cfg.actions["torque"]).copy()
                                if self.mit_mode else None),
            "compute": self.compute,
            "lr_decay": self.lr_decay,
            "lr_decay_updates": self.lr_decay_updates,
            "actor_observation_terms": list(self._steadybot_training_env.cfg.observations["actor"].terms),
            "morphology_hash": DEFAULT_MORPHOLOGY.schema_hash,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "curriculum_level": float(getattr(self._steadybot_training_env, "steadybot_curriculum_level", 1.0)),
            "episode_counters": getattr(self._steadybot_training_env, "steadybot_episode_counters", None),
        })
        if self.velocity_cfg:
            checkpoint_infos.update(velocity_estimation=self.velocity_cfg,sensor_profile="universal_60" if (self.jump or {}).get("universal") else "physical_v1",
                velocity_statistics=self.alg.velocity.state(),velocity_schema=1)
        super().save(path, infos=checkpoint_infos)

    def save(self, path: str, infos=None) -> None:
        self._save_snapshot(path, infos)
        if hasattr(getattr(self._steadybot_training_env.unwrapped, "jump", None), "ditch"):
            updates = self.current_learning_iteration + 1
            u = self.jump["universal"]
            if ("mopd" in u and (os.getenv("STEADYBOT_BC_DATA") or u["ditch"].get("solo_interval"))
                    and updates in self._jump_evaluations and getattr(self, "_solo_checked", None) != updates):
                self._solo_checked = updates
                self._check_transfer(Path(path), updates, infos)
            return
        stages = getattr(getattr(self._steadybot_training_env.unwrapped, "pursuit", None), "stages", None)
        if getattr(self,"_evaluated_path",None) == path:
            return
        checkpoint = Path(path)
        imitation = getattr(getattr(self, "alg", None), "imitation", None)
        it = self.current_learning_iteration
        if (getattr(imitation, "combined", False) and it > 0 and it % 100 == 0
                and checkpoint.name == f"model_{it}.pt"
                and it > imitation.gate.get("iteration", -1)
                and (checkpoint.parent / "provenance.json").is_file()):
            from .jump_probe import advance
            output = checkpoint.parent / "evaluations"
            probe = output / f"jump_{it}.json"
            if self.live_bridge:
                self.live_bridge.set_evaluating(True)
            try:
                output.mkdir(exist_ok=True)
                clean = {k:v for k,v in os.environ.items() if not k.startswith("STEADYBOT_LIVE")
                         and k != "STEADYBOT_INITIALIZE_ACTOR"}
                with probe.with_suffix(".log").open("w") as stream:
                    subprocess.run(
                        [sys.executable, "-m", "steadybot.training.mjlab_pipeline.jump_eval",
                         str(checkpoint), "--jump-probe", str(probe)],
                        env=clean, stdout=stream, stderr=subprocess.STDOUT, check=True,
                        timeout=600, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                gate = advance(imitation.gate, it, json.loads(probe.read_text(encoding="utf-8")))
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
                print(f"[Solo jumps] {it} failed, keeping assistance: {exc}", flush=True)
            else:
                imitation.gate = gate
                imitation.guide.jump_factor = gate["level"] / 5
                imitation.guide.rise_factor = gate.get("rise_level", 4) / 5
                print(f"[Solo jumps] {gate}", flush=True)
                self._save_snapshot(path, infos)
            finally:
                if self.live_bridge:
                    self.live_bridge.set_evaluating(False)
        latest = checkpoint.parent / "latest.pt"
        temporary = checkpoint.parent / ".latest.pt.tmp"
        shutil.copyfile(checkpoint, temporary)
        os.replace(temporary, latest)
        iteration = self.current_learning_iteration
        baseline = os.getenv("STEADYBOT_WHEEL_BASELINE")
        if (baseline and str(iteration) == os.getenv("STEADYBOT_WHEEL_CHECKPOINT")
                and (self.jump or {}).get("universal", {}).get("focus") == "reach_terrain"
                and getattr(self, "_wheel_eval", None) != iteration):
            self._wheel_eval = iteration
            self._check_wheels(checkpoint, baseline)
        # rsl_rl numbers updates from zero. Evaluate actual update counts.
        updates = 0 if checkpoint.name == "initial.pt" else iteration + 1
        if (self.jump and os.getenv("STEADYBOT_SKIP_JUMP_EVAL") != "1" and (updates in getattr(self,"_jump_evaluations",(0,100,250,500)) or iteration == getattr(self, "_final_iteration", -1))
                and (checkpoint.parent/"provenance.json").is_file()
                and getattr(self,"_jump_eval",None) != updates):
            self._jump_eval = updates
            output = checkpoint.parent/"evaluations"
            output.mkdir(exist_ok=True)
            clean = {k:v for k,v in os.environ.items() if not k.startswith("STEADYBOT_LIVE")
                     and k != "STEADYBOT_INITIALIZE_ACTOR"}
            if self.live_bridge:
                self.live_bridge.set_evaluating(True)
            with (output/f"{updates}.log").open("w") as stream:
                result = subprocess.run(
                    [sys.executable,"-m","steadybot.training.mjlab_pipeline.jump_eval",str(checkpoint),str(updates)],
                    env=clean,stdout=stream,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if self.live_bridge:
                self.live_bridge.set_evaluating(False)
            print(f"[Jump evaluation] updates={updates} exit={result.returncode}",flush=True)
        if self.terrain:
            if ((checkpoint.parent / "provenance.json").is_file()
                    and (iteration % 250 == 0 or iteration == 4999)
                    and getattr(self, "_last_terrain_eval", None) != iteration):
                output = checkpoint.parent / "evaluations"
                output.mkdir(exist_ok=True)
                clean = {k:v for k,v in os.environ.items() if k not in
                         {"STEADYBOT_INITIALIZE_ACTOR", "STEADYBOT_LIVE_PORT", "STEADYBOT_LIVE_VIEWER"}}
                # Don't time-slice the GPU between two Warp contexts or let
                # evaluations race to replace the current best checkpoint.
                started = time.monotonic()
                self._last_terrain_eval = iteration
                print(f"[EVAL] Starting terrain and flat checks for {iteration}", flush=True)
                if self.live_bridge is not None:
                    self.live_bridge.set_evaluating(True)
                with (output / f"{iteration}.log").open("w") as stream:
                    result = subprocess.run(
                        [sys.executable, "-u", "-m", "steadybot.training.mjlab_pipeline.terrain_eval", str(checkpoint)],
                        stdout=stream, stderr=subprocess.STDOUT, env=clean,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if self.live_bridge is not None:
                    self.live_bridge.set_evaluating(False)
                print(f"[EVAL] exit={result.returncode} seconds={time.monotonic()-started:.1f}", flush=True)
        elif stages is not None and ((iteration + 1) % 500 == 0 or iteration == self.reach_reference_iteration):
            output = checkpoint.parent / "evaluations"
            output.mkdir(exist_ok=True)
            settings = checkpoint.parent / "training.json"
            command = [sys.executable, "-u", "-m", "steadybot.entrypoints.eval_mjlab",
                       "Mjlab-FollowPoint-Flat-SteadyBot", "--checkpoint", str(checkpoint),
                       "--config", str(settings), "--scenario-config", str(checkpoint.parent/"scenario.json"),
                       "--num-envs","128","--steps","2200","--seed","742",
                       "--output",str(output/f"{iteration}.json")]
            if settings.exists():
                self._evaluated_path = path
                with (output/f"{iteration}.log").open("w") as stream:
                    subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        status = checkpoint.parent / "policy_status.json"
        status.write_text(
            json.dumps(
                {
                    "status": "experimental",
                    "deployable": False,
                    "blocker": "actuator parameters are uncalibrated",
                    "latest_checkpoint": checkpoint.name,
                    "morphology_hash": DEFAULT_MORPHOLOGY.schema_hash,
                    "checkpoint_schema": 2,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def load(self, path: str, load_cfg=None, strict: bool = True, map_location=None):
        from .mit import check_mode
        saved = torch.load(path, map_location="cpu", weights_only=False)
        check_mode(saved, self.mit_mode)
        meta = saved.get("infos", {})
        mopd = getattr(getattr(self.alg, "imitation", None), "mopd", None)
        if load_cfg is None and mopd is not None:
            mopd.lr_scale = meta.get("mopd_lr_scale", 1.)
            mopd.restore_reach(Path(path), saved["iter"] + 1, meta.get("reach_solo"))
        if (self.jump or {}).get("universal") and meta.get("geometry")!=self.jump_geometry:
            raise ValueError("Universal C requires a matching dual-roll checkpoint")
        physical_transfer=bool(self.velocity_cfg and not meta.get("sensor_profile") and load_cfg=={"actor":True})
        if not physical_transfer and (meta.get("velocity_estimation")!=self.velocity_cfg
            or (self.velocity_cfg and (meta.get("sensor_profile")!=("universal_60" if (self.jump or {}).get("universal") else "physical_v1") or meta.get("velocity_schema")!=1))):
            raise ValueError("Incompatible velocity profile or architecture")
        if physical_transfer and not meta.get("jump"):
            raise ValueError("Physical transfer requires a Jump MIT checkpoint")
        transfer = bool(self.jump) and not meta.get("jump") and load_cfg == {"actor": True}
        if bool(self.jump) != bool(meta.get("jump")) and not transfer:
            raise ValueError("Jump geometry requires an explicit actor-only transfer")
        if self.jump:
            if not transfer and meta.get("geometry") != self.jump_geometry:
                raise ValueError("Jump checkpoint has different hip mounts or leg length")
            terms=list(self._steadybot_training_env.cfg.observations["actor"].terms)
            migrate=(self.jump.get("residual") and meta.get("jump_initial")
                     and not meta["jump"].get("residual") and load_cfg=={"actor":True})
            if physical_transfer:
                from .velocity import LEGACY
                terms=LEGACY
            if migrate:
                terms.remove("jump_phase_state")
            if self.jump.get("universal"):
                old_wheel = (meta.get("jump") or {}).get("universal", {}).get("wheel", {})
                new_wheel = self.jump["universal"]["wheel"]
                if old_wheel.get("mode", "velocity") != new_wheel.get("mode", "velocity"):
                    raise ValueError("Incompatible wheel command units: torque vs velocity")
            same_gains = meta.get("mit_mode") == self.mit_mode
            if not same_gains and self.jump.get("universal") and new_wheel.get("mode") == "torque":
                from .mit import wheel_limit_upgrade
                same_gains = wheel_limit_upgrade(meta.get("mit_mode"), self.mit_mode)
                if same_gains:
                    print("[MIT] Direct wheel torque limit: 3.2 -> 4.8 Nm", flush=True)
            if (not same_gains and load_cfg is None
                    and os.getenv("STEADYBOT_UPGRADE_TERRAIN_WHEELS") == "1"
                    and self.jump.get("universal", {}).get("focus") == "reach_terrain"
                    and (meta.get("jump") or {}).get("universal", {}).get("focus") == "reach_terrain"):
                from .mit import terrain_wheel_upgrade
                same_gains = terrain_wheel_upgrade(meta.get("mit_mode"), self.mit_mode)
                if same_gains:
                    print("[MIT] Terrain wheel upgrade: 2.2 -> 3.2 Nm, Kt 0.45", flush=True)
            if (not same_gains and self.jump.get("universal")
                    and os.getenv("STEADYBOT_RETUNE_WHEEL_KT") == "1"
                    and (load_cfg is None or load_cfg == {"actor": True})):
                from .mit import wheel_kt_only
                same_gains = wheel_kt_only(meta.get("mit_mode"), self.mit_mode)
                if same_gains:
                    print(f"[MIT] Updated simulated wheel Kt to {self.mit_mode['wheel']['kt_nm_a']} Nm/A", flush=True)
            if (not same_gains and load_cfg is None and self.jump.get("universal")
                    and os.getenv("STEADYBOT_RETUNE_MIT") == "1"):
                from .mit import same_motor_hardware
                same_gains = same_motor_hardware(meta.get("mit_mode"), self.mit_mode)
                if same_gains:
                    print("[MIT] Resuming with updated PD gains on matching hardware", flush=True)
            if (not self.mit_mode or not same_gains
                    or meta.get("morphology_hash") != DEFAULT_MORPHOLOGY.schema_hash
                    or meta.get("actor_observation_terms") != terms):
                raise ValueError("Incompatible Jump MIT actuator, joint or observation layout")
            jump = self._steadybot_training_env.unwrapped.jump
            if hasattr(jump, "ditch") and "ditch_state" in meta:
                # The standalone staircase uses rise levels, not gap widths.
                prior = meta["jump"]["universal"].get("ditch", {})
                prior_stairs = prior.get("stairs", {}).get("fraction") == 1.0
                if jump.ditch.stairs_only == prior_stairs:
                    jump.ditch.resume(meta)
            if physical_transfer:
                from .velocity import migrate as migrate_physical
                if not meta["jump"].get("residual"):
                    raise ValueError("Expected 65-input Jump MIT")
                self.alg.actor.load_state_dict(migrate_physical(saved["actor_state_dict"],self.alg.actor),strict=True)
                self.alg.critic.load_state_dict(saved["critic_state_dict"],strict=True)
                jump.level = meta["jump_level"]
                jump.skills.restore(meta["jump_skills"],False)
                if "jump_imitation" in meta:
                    info=meta["jump_imitation"]
                    self._imitation_state=dict(updates=info["updates"],teacher=migrate_physical(info["teacher"],self.alg.actor))
                print("[Velocity] Migrated Jump actor, critic and curriculum with a fresh optimizer",flush=True)
                return meta
            if migrate:
                from .jump_residual import expand_inputs
                self.alg.actor.load_state_dict(expand_inputs(saved["actor_state_dict"],True))
                self.alg.critic.load_state_dict(expand_inputs(saved["critic_state_dict"],False))
                print("[Residual] Expanded actor and critic from Jump initial.pt; fresh optimizer",flush=True)
                return meta
            jump.level = meta.get("jump_level", 1)
            if self.jump.get("imitation"):
                from .jump_imitation import assistance
                saved_imitation=meta.get("jump_imitation")
                if load_cfg is None:
                    self._imitation_state=saved_imitation
                jump.guide.fade=assistance(self.jump["imitation"],(saved_imitation or {}).get("updates",0))
            # Survival-only scores cannot seed the stationary-hold thresholds.
            if load_cfg is None and "jump_skills" in meta and "spin" in meta["jump"].get("weights", {}):
                jump.skills.restore(meta["jump_skills"], meta["jump"]["heights_m"] != self.jump["heights_m"])
        if load_cfg is not None:
            del saved
        if load_cfg is None:
            if self.velocity_cfg:
                self.alg.velocity.restore(meta["velocity_statistics"])
            if saved.get("infos", {}).get("actor_only_migration"):
                raise ValueError("migrated checkpoint supports actor initialization only, not resume")
            del saved
            # Critic columns and optimizer state are meaningful only with the
            # same grouping. Actor-only transfers are independent of this.
            snapshot = Path(path).parent / "scenario.json"
            previous = json.loads(snapshot.read_text(encoding="utf-8")) if snapshot.is_file() else {}
            current = self._steadybot_training_env.unwrapped.cfg.commands["motion"].scenario_program or {}
            for key in ("ppo_objectives", "ppo_passes"):
                if current.get(key) != previous.get(key):
                    raise ValueError("PPO objectives differ from the checkpoint; use --initialize-actor for transfer")
        hook = None
        if load_cfg is None and hasattr(self.alg.actor, "pool"):
            def migrate_pool(optimizer, state):
                # Insert an empty Adam slot exactly at the new parameter's index.
                for live, saved_group in zip(optimizer.param_groups, state["param_groups"]):
                    if len(live["params"]) == len(saved_group["params"]) + 1:
                        for index, param in enumerate(live["params"]):
                            if param is self.alg.actor.pool["query"]:
                                saved_group["params"].insert(index, -1)
                                print("[Resume] Added learned pooling query to Adam", flush=True)
            hook = self.alg.optimizer.register_load_state_dict_pre_hook(migrate_pool)
        try:
            infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        finally:
            if hook is not None:
                hook.remove()
        if load_cfg is None and self.alg.schedule == "fixed":
            for group in self.alg.optimizer.param_groups:
                group["lr"] = self.alg.learning_rate
        if not infos or infos.get("morphology_hash") != DEFAULT_MORPHOLOGY.schema_hash:
            raise RuntimeError(
                "checkpoint morphology is incompatible with the common hip-roll schema; "
                "old six-actuator checkpoints are legacy experimental"
            )
        if transfer:
            # Z used to be zero. Preserve the old embedding for neutral Z=.2.
            with torch.no_grad():
                layer = self.alg.actor.embedding[0]
                layer.bias.sub_(.2 * layer.weight[:, -1])
        if load_cfg is not None:
            return infos
        if self.terrain or (self.jump and not meta.get("jump_initial")):
            # The saved iteration already includes its optimizer update.
            self.current_learning_iteration += 1
        if self.terrain:
            # Preserve adapted LR unless the scenario's configured rate changed.
            settings = Path(path).parent / "training.json"
            previous_lr = (json.loads(settings.read_text(encoding="utf-8")).get("ppo", {}).get("learning_rate")
                           if settings.is_file() else None)
            ceiling = self.alg.adaptive_lr_ceiling
            rate = min(float(self.alg.optimizer.param_groups[0]["lr"]), ceiling)
            if previous_lr is not None and previous_lr != ceiling:
                rate = ceiling
            self.alg.learning_rate = rate
            for group in self.alg.optimizer.param_groups:
                group["lr"] = rate
            print(f"[RESUME] Terrain optimizer LR={rate:g}, ceiling={ceiling:g}", flush=True)
        if state := infos.get("pursuit_curriculum"):
            stages = self._steadybot_training_env.unwrapped.pursuit.stages
            stages.level, stages.window, stages.streak = state
            if stages.adaptive_reach and "reach_mastery" in infos:
                stages.mix, stages.pending_mix, stages.start_rate, stages.mastery_window = infos["reach_mastery"]
        if self.lr_decay and infos.get("lr_decay") == self.lr_decay:
            self.lr_decay_updates = int(infos["lr_decay_updates"])
        if "torch_rng_state" in infos:
            torch.set_rng_state(infos["torch_rng_state"].cpu())
        if torch.cuda.is_available() and infos.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all([state.cpu() for state in infos["cuda_rng_state"]])
        if "python_rng_state" in infos:
            random.setstate(infos["python_rng_state"])
        if "numpy_rng_state" in infos:
            np.random.set_state(infos["numpy_rng_state"])
        self._steadybot_training_env.steadybot_curriculum_level = float(infos.get("curriculum_level", 1.0))
        counters = infos.get("episode_counters")
        if counters is not None:
            worlds = self._steadybot_training_env.num_envs
            restored = counters.new_zeros(worlds, device=self._steadybot_training_env.device)
            shared = min(worlds, len(counters))
            restored[:shared].copy_(counters[:shared])
            self._steadybot_training_env.steadybot_episode_counters = restored
        return infos
