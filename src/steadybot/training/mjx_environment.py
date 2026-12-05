"""One MJX-Warp pool of mutually isolated native physics worlds."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple


class MjxTrainingState(NamedTuple):
    data: Any
    observation: Any
    previous_action: Any
    command: Any
    step_count: Any
    rng: Any
    actuator_scale: Any
    actuator_dead_zone: Any
    sensor_bias: Any
    sensor_noise: Any
    joint_offset: Any
    model_variant: Any
    scene_parameters: Any
    privileged_observation: Any
    observation_fifo: Any
    action_fifo: Any
    observation_delay_steps: Any
    control_delay_steps: Any
    episode_id: Any


class SteadyBotMjxEnvironment:
    """A scenario pool; `num_envs` is MJX-Warp's native nworld dimension."""

    observation_size = 45
    action_size = 8

    def __init__(self, model_xml: str | Path, *, skill: str,
                 scenario: str | None = None, num_envs: int = 1,
                 episode_seconds: float = 8.0, action_repeat: int = 10,
                 low_pass_new_weight: float = 0.7, reward_weights=None,
                 randomization=None, solver_iterations: int = 3,
                 linesearch_iterations: int = 4) -> None:
        try:
            import jax
            import jax.numpy as jnp
            import mujoco
            from mujoco import mjx
        except ImportError as exc:
            raise RuntimeError("Legacy MJX training dependencies are not installed") from exc
        from steadybot.training.rewards import RewardWeights
        from steadybot.training.scenarios import ScenarioName
        from steadybot.training.tasks import BATCHED_MODEL_FIELDS, SCENE_PARAMETER_NAMES, training_task

        self.jax, self.jnp, self.mujoco, self.mjx = jax, jnp, mujoco, mjx
        self.skill = str(skill)
        default_scenario = {"stand": "stand", "drive": "velocity_tracking",
                            "jump_land": "jump_drive", "get_up": "self_righting"}[self.skill]
        self.task = training_task(scenario or default_scenario)
        if self.task.skill != self.skill:
            raise ValueError(f"scenario {self.task.name.value} does not belong to {self.skill}")
        self.scenario = self.task.name.value
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.task_count = len(ScenarioName)
        self.scene_parameter_names = SCENE_PARAMETER_NAMES
        self.privileged_size = self.task_count+len(SCENE_PARAMETER_NAMES)
        self.action_repeat, self.alpha = int(action_repeat), float(low_pass_new_weight)
        self.rewards, self.randomization = reward_weights or RewardWeights(), randomization or {}
        self.model_xml = Path(model_xml).resolve()
        self.model = self.task.build_host_model(self.model_xml)
        self.model.opt.iterations, self.model.opt.ls_iterations = int(solver_iterations), int(linesearch_iterations)
        self.host_data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.host_data)
        self.variant_bank = self.task.build_variant_bank(
            self.model, self.randomization, seed=0xB3A1+self.task.task_id*1009, size=64)
        self.mx = mjx.put_model(
            self.model, impl="warp",
            batch_sizes={field: self.num_envs for field in BATCHED_MODEL_FIELDS})
        self._model_bank = {field: jnp.asarray(values)
                            for field, values in self.variant_bank.fields.items()}
        self._scene_bank = jnp.asarray(self.variant_bank.scene_parameters)
        self.contact_capacity_per_world = max(64, self.model.ngeom*4)
        self.contact_capacity_total = self.contact_capacity_per_world*self.num_envs
        self.constraint_capacity_per_world = max(256, self.model.nv*16)
        self.base_data = mjx.put_data(
            self.model, self.host_data, impl="warp",
            naconmax=self.contact_capacity_total,
            njmax=self.constraint_capacity_per_world,
        )
        duration = min(float(episode_seconds), float(self.task.duration_s))
        self.max_steps = int(round(duration/(self.model.opt.timestep*self.action_repeat)))
        self._sensor = {name: int(self.model.sensor_adr[self.model.sensor(name).id]) for name in (
            "left_hip_position", "left_hip_velocity", "left_knee_position", "left_knee_velocity",
            "left_wheel_position", "left_wheel_velocity", "right_hip_position", "right_hip_velocity",
            "right_knee_position", "right_knee_velocity", "right_wheel_position", "right_wheel_velocity",
            "imu_gyro", "imu_accel", "imu_orientation")}
        self._limits = jnp.asarray([4.0, 4.0, 2.2, 0.0, 4.0, 4.0, 2.2, 0.0])
        self._mask = jnp.asarray([1, 1, 1, 0, 1, 1, 1, 0], jnp.float32)
        self._actuator_action_indices = jnp.asarray([0, 1, 2, 4, 5, 6])
        self._sensor_noise_mask = jnp.asarray([1]*25+[0]*8+[0]*3+[0]*8+[1], jnp.float32)
        self._task_one_hot = jax.nn.one_hot(self.task.task_id, self.task_count)

    @property
    def native_world_count(self) -> int:
        return self.num_envs

    def _sample_range(self, name, key, default):
        value = self.randomization.get(name)
        if value is None or not value.enabled:
            return self.jnp.asarray(value.nominal if value is not None else default)
        return self.jax.random.uniform(key, (), minval=value.minimum, maxval=value.maximum)

    def _command(self, key):
        jax, jnp = self.jax, self.jnp
        moving = {"start", "velocity_tracking", "trajectory", "single_wheel_obstacle",
                  "rough_terrain", "slope", "ramp"}
        if self.scenario in moving:
            return jnp.asarray([jax.random.uniform(key, (), minval=-0.8, maxval=0.8), 0.0,
                                jax.random.uniform(jax.random.fold_in(key, 1), (), minval=-1.0, maxval=1.0)])
        if self.scenario in {"edge_landing", "jump_drive"}:
            return jnp.asarray([0.6, 0.0, 0.0])
        return jnp.zeros(3)

    def _observe(self, data, command, previous_action):
        jnp, s, sensor = self.jnp, self._sensor, data.sensordata
        gyro = sensor[s["imu_gyro"]:s["imu_gyro"]+3]
        accel = sensor[s["imu_accel"]:s["imu_accel"]+3]
        w, x, y, z = sensor[s["imu_orientation"]:s["imu_orientation"]+4]
        gravity = jnp.asarray([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)])
        positions = jnp.asarray([sensor[s["left_hip_position"]], sensor[s["left_knee_position"]],
            sensor[s["left_wheel_position"]], 0.0, sensor[s["right_hip_position"]],
            sensor[s["right_knee_position"]], sensor[s["right_wheel_position"]], 0.0])
        velocities = jnp.asarray([sensor[s["left_hip_velocity"]], sensor[s["left_knee_velocity"]],
            sensor[s["left_wheel_velocity"]], 0.0, sensor[s["right_hip_velocity"]],
            sensor[s["right_knee_velocity"]], sensor[s["right_wheel_velocity"]], 0.0])
        speed = -0.5*0.075*(velocities[2]+velocities[6])
        return jnp.concatenate((gyro, accel, gravity, positions, velocities,
                                self._mask, command, previous_action, speed[None]))

    def _reset_one(self, key):
        jax, jnp, mjx = self.jax, self.jnp, self.mjx
        keys = jax.random.split(key, 12)
        variant = jax.random.randint(keys[8], (), 0, self.variant_bank.size)
        scene = self._scene_bank[variant]
        data, qpos = self.base_data, self.base_data.qpos
        if self.task.spawn_kind == "fallen":
            candidates = jnp.asarray([[.707, .707, 0., 0.], [.707, -.707, 0., 0.],
                                      [.707, 0., .707, 0.], [.707, 0., -.707, 0.], [.02, 0., 1., 0.]])
            qpos = qpos.at[3:7].set(jax.random.choice(keys[0], candidates)).at[2].set(.15)
        else:
            pitch = jax.random.uniform(keys[0], (), minval=-.04, maxval=.04)
            qpos = qpos.at[3:7].set(jnp.asarray([jnp.cos(pitch/2), 0., jnp.sin(pitch/2), 0.]))
            if self.task.spawn_kind == "edge":
                qpos = qpos.at[0].set(-.25).at[2].set(scene[10]+.23)
        qvel = jnp.zeros_like(data.qvel).at[0].set(scene[-1]/1.59)
        data = data.replace(qpos=qpos, qvel=qvel, time=jnp.zeros_like(data.time))
        command, previous = self._command(keys[2]), jnp.zeros(self.action_size)
        strength = self._sample_range("actuator_strength", keys[3], 1.)
        battery = self._sample_range("battery_scale", keys[4], 1.)
        dead_zone = self._sample_range("actuator_dead_zone", keys[5], 0.)
        bias = self._sample_range("sensor_bias", keys[6], 0.)
        noise = self._sample_range("sensor_noise", keys[7], 0.)
        joint_offset = self._sample_range("joint_zero_offset", keys[6], 0.)
        obs = self._observe(data, command, previous)
        obs = obs.at[9:17].add(joint_offset*self._mask)+bias*self._sensor_noise_mask
        obs_delay = jnp.clip(jnp.rint(self._sample_range("sensor_latency_s", keys[9], 0.)/.02), 0, 1).astype(jnp.int32)
        ctrl_delay = jnp.clip(jnp.rint(self._sample_range("control_latency_s", keys[10], 0.)/.02), 0, 1).astype(jnp.int32)
        privileged = jnp.concatenate((self._task_one_hot, scene))
        return MjxTrainingState(data, obs, previous, command, jnp.asarray(0, jnp.int32), keys[11],
            strength*battery, dead_zone, bias, noise, joint_offset, variant, scene, privileged,
            jnp.stack((obs, obs)), jnp.zeros((2, self.action_size)), obs_delay, ctrl_delay,
            jnp.asarray(0, jnp.int32))

    def reset(self, keys):
        if int(keys.shape[0]) != self.num_envs:
            raise ValueError(f"pool {self.scenario} expects {self.num_envs} reset keys")
        state = self.jax.vmap(self._reset_one)(keys)
        model = self._model_for_variants(state.model_variant)
        data = self.jax.vmap(lambda item: self.mjx.forward(model, item))(state.data)
        observation = self.jax.vmap(self._observe)(
            data, state.command, state.previous_action)
        observation = observation.at[:, 9:17].add(
            state.joint_offset[:, None]*self._mask[None])
        observation = observation+state.sensor_bias[:, None]*self._sensor_noise_mask[None]
        return state._replace(
            data=data, observation=observation,
            observation_fifo=self.jnp.stack((observation, observation), axis=1),
        )

    def _model_for_variants(self, variants):
        return self.mx.replace(**{
            field: bank[variants] for field, bank in self._model_bank.items()
        })

    def _step_one(self, model, state, raw_action):
        jax, jnp, mjx = self.jax, self.jnp, self.mjx
        action_fifo = jnp.concatenate((state.action_fifo[1:], raw_action[None]), axis=0)
        action = jnp.clip(action_fifo[1-state.control_delay_steps], -1., 1.)*self._mask
        action = jnp.where(jnp.abs(action) < state.actuator_dead_zone, 0., action)
        filtered = self.alpha*action+(1-self.alpha)*state.previous_action
        normalized_slew = jnp.where(self._limits > 0, .4/self._limits, 0.)
        filtered = jnp.clip(filtered, state.previous_action-normalized_slew,
                            state.previous_action+normalized_slew)*self._mask
        torque = filtered*self._limits*state.actuator_scale
        data = state.data.replace(ctrl=torque[self._actuator_action_indices])
        data, _ = jax.lax.scan(lambda value, _: (mjx.step(model, value), None),
                               data, None, length=self.action_repeat)
        raw_obs = self._observe(data, state.command, filtered)
        rng, noise_key = jax.random.split(state.rng)
        raw_obs = raw_obs.at[9:17].add(state.joint_offset*self._mask)
        raw_obs = raw_obs+state.sensor_bias*self._sensor_noise_mask
        raw_obs = raw_obs+jax.random.normal(noise_key, raw_obs.shape)*state.sensor_noise*self._sensor_noise_mask
        observation_fifo = jnp.concatenate((state.observation_fifo[1:], raw_obs[None]), axis=0)
        obs = observation_fifo[1-state.observation_delay_steps]
        gravity, gyro, speed = obs[6:9], obs[0:3], obs[-1]
        rw = self.rewards
        reward = (rw.upright*jnp.exp(-10*jnp.sum(gravity[:2]**2))+
                  rw.angular_rate*jnp.exp(-.2*jnp.sum(gyro**2))+
                  rw.velocity_tracking*jnp.exp(-4*(speed-state.command[0])**2)-
                  rw.action_rate*jnp.mean((filtered-state.previous_action)**2)-
                  rw.effort*jnp.mean(torque**2)+
                  rw.transition*jnp.where(self.skill == "get_up", jnp.maximum(gravity[2], 0.), 0.)+
                  rw.survival)
        count = state.step_count+1
        done = count >= self.max_steps
        done = jnp.where(self.skill == "get_up", done, jnp.logical_or(done, gravity[2] < .05))
        return MjxTrainingState(data, obs, filtered, state.command, count, rng, state.actuator_scale,
            state.actuator_dead_zone, state.sensor_bias, state.sensor_noise, state.joint_offset,
            state.model_variant, state.scene_parameters, state.privileged_observation,
            observation_fifo, action_fifo, state.observation_delay_steps, state.control_delay_steps,
            state.episode_id), reward, done

    def step(self, state, action):
        model = self._model_for_variants(state.model_variant)
        next_state, reward, done = self.jax.vmap(self._step_one, in_axes=(None, 0, 0))(
            model, state, action)
        return next_state, next_state.observation, reward, done, {
            "capacity_overflow": next_state.data._impl.overflow != 0,
        }

    def where(self, done, reset_state, state):
        jnp = self.jnp
        def choose(new, old):
            condition = done.reshape(done.shape+(1,)*(new.ndim-done.ndim))
            return jnp.where(condition, new, old)
        values = []
        for name in MjxTrainingState._fields:
            if name == "data":
                values.append(self.jax.vmap(lambda old, new, condition: old.where(condition, new))(
                    state.data, reset_state.data, done))
            else:
                values.append(choose(getattr(reset_state, name), getattr(state, name)))
        selected = MjxTrainingState(*values)
        return selected._replace(episode_id=jnp.where(done, state.episode_id+1, state.episode_id))
