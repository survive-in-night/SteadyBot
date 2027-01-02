"""SteadyBot PPO with per-world validity checks and batched GAE."""

from types import SimpleNamespace

import torch
import warp as wp
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel


@wp.kernel
def _returns(values: wp.array3d(dtype=float), rewards: wp.array3d(dtype=float),
             dones: wp.array3d(dtype=wp.uint8), bootstrap: wp.array2d(dtype=float),
             gamma: float, lam: float, returns: wp.array3d(dtype=float)):
    world = wp.tid()
    next_value = bootstrap[world, 0]
    advantage = float(0.0)
    for offset in range(values.shape[0]):
        t = values.shape[0] - 1 - offset
        discount = (1.0 - float(dones[t, world, 0])) * gamma
        value = values[t, world, 0]
        delta = rewards[t, world, 0] + discount * next_value - value
        advantage = delta + discount * lam * advantage
        returns[t, world, 0] = advantage + value
        next_value = value


@wp.kernel
def _masked_gae(values: wp.array3d(dtype=float), rewards: wp.array3d(dtype=float),
                dones: wp.array3d(dtype=wp.uint8), valid: wp.array3d(dtype=wp.bool),
                bootstrap: wp.array2d(dtype=float), gamma: float, lam: float,
                returns: wp.array3d(dtype=float)):
    world = wp.tid()
    following = bootstrap[world, 0]
    tail = float(0.0)
    for offset in range(values.shape[0]):
        t = values.shape[0] - 1 - offset
        # A rejected sample breaks both the bootstrap and the GAE chain.
        if not valid[t, world, 0]:
            following = float(0.0)
            tail = float(0.0)
            returns[t, world, 0] = 0.0
        else:
            if dones[t, world, 0] != wp.uint8(0):
                following = float(0.0)
                tail = float(0.0)
            value = values[t, world, 0]
            delta = rewards[t, world, 0] + gamma * following - value
            tail = delta + gamma * lam * tail
            returns[t, world, 0] = tail + value
            following = value


def finite_rows(*values):
    return torch.stack([x.isfinite().reshape(x.shape[0], -1).all(1) for x in values]).all(0)


def clean_rows(x, valid):
    return torch.where(valid.reshape((-1,) + (1,) * (x.ndim - 1)), x, 0.)


def standardize(values):
    return (values - values.mean()) / (values.std(unbiased=values.numel() > 1) + 1e-8)


def masked_returns(st, valid, bootstrap, gamma, lam, per_batch):
    following = torch.nan_to_num(bootstrap)
    if (st.values.is_cuda and st.values.dtype == st.rewards.dtype == st.returns.dtype
            == following.dtype == torch.float32 and st.dones.dtype == torch.uint8):
        wp.launch(_masked_gae, dim=st.values.shape[1], inputs=[
            wp.from_torch(st.values), wp.from_torch(st.rewards), wp.from_torch(st.dones),
            wp.from_torch(valid), wp.from_torch(following), gamma, lam, wp.from_torch(st.returns)],
            stream=wp.stream_from_torch(torch.cuda.current_stream(st.values.device)))
    else:
        _masked_reference(st, valid, following, gamma, lam)
    advantages = (st.returns - st.values)[valid]
    if advantages.numel() and not per_batch:
        advantages = standardize(advantages)
    st.advantages.fill_(float("nan"))
    st.advantages[valid] = advantages


def _masked_reference(st, valid, following, gamma, lam):
    tail = torch.zeros_like(following)
    for t in reversed(range(len(st.rewards))):
        continuing = ~st.dones[t].bool()
        if t + 1 < len(valid):
            continuing &= valid[t + 1]
        delta = st.rewards[t] - st.values[t] + gamma * torch.where(continuing, following, 0.)
        tail = torch.where(valid[t], delta + gamma * lam * torch.where(continuing, tail, 0.), 0.)
        st.returns[t] = torch.where(valid[t], tail + st.values[t], 0.)
        following = st.values[t]


class SteadyBotPPO(PPO):
    pass_heads = None
    imitation = None
    velocity = None

    def enable_world_replay(self, capture=True):
        from .ppo_replay import ReplayGraph
        self.world_replay = True
        self.compact_rollout = True
        self.initial_context = None
        cuda = torch.device(self.device).type == "cuda"
        self.critic_stream = torch.cuda.Stream(device=self.device) if cuda else None
        self.replay_graph = ReplayGraph() if cuda and capture else None

    def enable_compact_rollout(self):
        self.compact_rollout = True
        self.initial_context = None
        self.critic_stream = torch.cuda.Stream(device=self.device) if torch.device(self.device).type == "cuda" else None
        generator = self.storage.recurrent_mini_batch_generator

        def compact_batches(num_mini_batches, num_epochs):
            # Only the first segment of each world can inherit pre-rollout memory.
            # Later segments start at episode resets and have zero valid history.
            context = self.initial_context
            if context is None:
                yield from generator(num_mini_batches, num_epochs)
                return
            segments = self.storage.dones[:-1, :, 0].sum(0).long() + 1
            worlds = self.storage.num_envs // num_mini_batches
            for index, batch in enumerate(generator(num_mini_batches, num_epochs)):
                start = index % num_mini_batches * worlds
                counts = segments[start:start + worlds]
                first = counts.cumsum(0) - counts
                state = context.new_zeros(context.size(0), batch.masks.size(1), context.size(2))
                state[:, first] = context[:, start:start + worlds]
                batch.hidden_states = (state, None)
                yield batch

        self.storage.recurrent_mini_batch_generator = compact_batches

    def _compact_act(self, obs):
        if self.storage.step == 0:
            self.initial_context = None
            self.initial_context = self.actor.get_hidden_state()
            if self.initial_context is not None and hasattr(self.actor, "rebase"):
                self.actor.rebase(self.initial_context[16:-1].view(-1, self.storage.num_envs, 8, 8))
        transition = self.transition
        stream = self.critic_stream
        if stream is None:
            transition.values = self.critic(obs).detach()
        else:
            current = torch.cuda.current_stream(self.device)
            # Both networks read the same observations. Join before PPO consumes the values.
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                transition.values = self.critic(obs).detach()
            transition.values.record_stream(current)
        transition.actions = self.actor(obs, stochastic_output=True).detach()
        transition.actions_log_prob = self.actor.get_output_log_prob(transition.actions).detach()
        transition.distribution_params = tuple(param.detach() for param in self.actor.output_distribution_params)
        transition.observations = obs
        if stream is not None:
            current.wait_stream(stream)
        return transition.actions

    def act(self, obs):
        if self.velocity is not None:
            self.velocity.before(self.storage.step)
        self.input_valid = finite_rows(*obs.values())
        compact = getattr(self, "compact_rollout", False)
        if compact or not self.input_valid.all():
            obs = obs.apply(lambda x: clean_rows(x, self.input_valid))
        if self.imitation is not None:
            self.imitation.before_step(self.storage.step,obs)
        actions = self._compact_act(obs) if compact else super().act(obs)
        tr = self.transition
        if getattr(self.imitation, "mopd", None) is not None:
            self.imitation.mopd.score(obs, self.imitation.targets[self.storage.step])
        self.input_valid &= finite_rows(actions, tr.values, tr.actions_log_prob, *tr.distribution_params)
        if self.velocity is not None:
            self.velocity.prediction(self.storage.step,self.actor)
            if self.velocity.enabled:
                self.input_valid &= finite_rows(self.velocity.target[self.storage.step],self.velocity.pred[self.storage.step])
        return clean_rows(actions, self.input_valid)

    def process_env_step(self, obs, rewards, dones, extras):
        if getattr(self, "replay_initial_context", False) and not getattr(self, "compact_rollout", False):
            actor_state, critic_state = self.transition.hidden_states
            if critic_state is not None:
                raise ValueError("Initial-context replay requires a feedforward critic")
            if self.storage.step == 0:
                self.initial_context = actor_state
            self.transition.hidden_states = (None, None)
        valid = self.input_valid & finite_rows(rewards, *obs.values())
        if "invalid_physics" in extras:
            valid &= ~extras["invalid_physics"].reshape(-1).bool()
        if self.imitation is not None:
            self.imitation.after_step(self.storage.step,dones,valid)
        if self.velocity is not None:
            self.velocity.after(self.storage.step,valid,dones,extras)
        if "standing_record_s" in extras:
            ended = dones.bool() & valid
            if getattr(self, "compact_rollout", False):
                # Defer variable-length indexing until the rollout ends to avoid a host wait per step.
                if not hasattr(self, "outcome_buffer"):
                    self.outcome_buffer = torch.empty((*self.storage.dones.shape[:2], 4), device=valid.device)
                duration = extras["episode_duration_s"]
                early = extras["physical_fall"] & (duration <= 2.0)
                self.outcome_buffer[self.storage.step].copy_(torch.stack(
                    (extras["standing_record_s"], duration, early.float(), ended.float()), dim=1))
            elif ended.any():
                if not hasattr(self, "outcomes"):
                    self.outcomes = []
                duration = extras["episode_duration_s"][ended]
                early = extras["physical_fall"][ended] & (duration <= 2.0)
                self.outcomes.append(torch.stack((extras["standing_record_s"][ended],
                                                  duration, early.float()), dim=1))
        if not hasattr(self, "valid_transitions"):
            self.valid_transitions = torch.empty_like(self.storage.dones, dtype=torch.bool)
        self.valid_transitions[self.storage.step, :, 0] = valid
        if valid.all():
            return super().process_env_step(obs, rewards, dones, extras)
        # Exclude bad rows before updating running observation statistics.
        if valid.any():
            self.actor.update_normalization(obs[valid])
            self.critic.update_normalization(obs[valid])
        tr = self.transition
        tr.observations = tr.observations.apply(lambda x: clean_rows(x, valid))
        tr.actions = clean_rows(tr.actions, valid)
        tr.values = clean_rows(tr.values, valid)
        tr.actions_log_prob = clean_rows(tr.actions_log_prob, valid)
        tr.distribution_params = tuple(clean_rows(p, valid) for p in tr.distribution_params)
        tr.rewards = clean_rows(rewards, valid)
        if "time_outs" in extras:
            tr.rewards += self.gamma * tr.values.flatten() * extras["time_outs"].flatten()
        tr.dones = dones.bool() | ~valid
        self.storage.add_transition(tr)
        self.actor.reset(tr.dones)
        self.critic.reset(tr.dones)
        tr.clear()

    def update(self):
        valid = self.valid_transitions
        velocity_metrics=self.velocity.prepare(valid) if self.velocity is not None else {}
        excluded = int((~valid).sum())
        if not excluded and self.pass_heads is None and not getattr(self, "staged_pursuit", False):
            result = super().update()
        else:
            result = self._update_filtered()
        if hasattr(self, "outcome_buffer"):
            rows = self.outcome_buffer.flatten(0, 1)
            selected = rows[rows[:, 3].bool(), :3]
            self.outcomes = [selected] if selected.numel() else []
        if getattr(self, "outcomes", None):
            records, durations, early = torch.cat(self.outcomes).unbind(1)
            result.update(standing_record_mean_s=records.mean().item(),
                          standing_record_median_s=records.median().item(),
                          standing_one_second_fraction=(records >= 1).float().mean().item(),
                          episode_duration_s=durations.mean().item(),
                          early_fall_fraction=early.mean().item())
            self.outcomes.clear()
        result.update(velocity_metrics)
        result["excluded_transitions"] = excluded
        return result

    def _gradients(self, b, head, keep, packed):
        if packed:
            self.actor.replay_worlds(b.observations, b.context, b.dones)
            predictions = self.critic(b.observations)
        else:
            self.actor(b.observations, masks=b.masks, hidden_state=b.hidden_states[0], stochastic_output=True)
            predictions = self.critic(b.observations, masks=b.masks, hidden_state=b.hidden_states[1])
        def select(x):
            if isinstance(head, torch.Tensor):
                return x.index_select(-1, head)
            return x[..., head:head + 1]
        log_prob = self.actor.get_output_log_prob(b.actions)[keep]
        entropy = self.actor.output_entropy[keep].mean()
        values = select(predictions)[keep]
        old_values, targets = select(b.values)[keep], select(b.returns)[keep]
        advantage = select(b.advantages).squeeze(-1)[keep]
        if self.normalize_advantage_per_mini_batch:
            advantage = standardize(advantage)
        kl = entropy.new_zeros(())
        mopd = getattr(self.imitation, "mopd", None)
        if self.desired_kl is not None or mopd is not None:
            with torch.no_grad():
                kl_rows = self.actor.get_kl_divergence(
                    tuple(p[keep] for p in b.old_distribution_params),
                    tuple(p[keep] for p in self.actor.output_distribution_params))
                kl = kl_rows.mean()
        ratio = (log_prob - b.old_actions_log_prob[..., 0][keep]).exp()
        clip = ((ratio.detach() - 1).abs() > self.clip_param).float().mean()
        policy_terms = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(
            1 - self.clip_param, 1 + self.clip_param))
        surrogate = policy_terms.mean()
        error = (values - targets).square()
        if self.use_clipped_value_loss:
            clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
            error = torch.maximum(error, (clipped - targets).square())
        value_loss = error.mean()
        loss = surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy
        if getattr(self.imitation, "mopd", None) is not None:
            from .mopd import objective
            # The frozen ditch teacher never had to turn or stop. On these
            # steps train only from returns. Joint training also retains
            # the PPO gradient for Jump Mix worlds.
            cfg = self.imitation.mopd.config
            surrogate = objective(
                tuple(p[keep] for p in self.actor.output_distribution_params),
                tuple(p[keep] for p in b.old_distribution_params),
                b.demo[keep], policy_terms, trust=cfg["trust"], ppo_weight=cfg["ppo_weight"],
                legacy_ppo_weight=cfg.get("legacy_ppo_weight", 0.),
            )
            loss = surrogate + self.value_loss_coef * value_loss
            aux = self.imitation.weights.new_zeros(6)
        elif hasattr(self.imitation, "policy_loss"):
            aux = self.imitation.policy_loss(self.actor.output_mean[keep], b.demo[keep])
            loss = loss + aux[0]
        elif self.imitation is not None:
            from .jump_imitation import losses
            aux = losses(self.actor.output_mean[keep], b.demo[keep],
                         self.imitation.guide.bounds, self.imitation.env.jump.cfg["link_m"],
                         wheels=self.imitation.guide.wheels is not None,
                         legs_cfg=self.imitation.legs_cfg,
                         hip_direction_loss=self.imitation.hip_direction_loss)
            loss = loss + (aux * self.imitation.weights).sum()
        if (self.velocity is not None and self.velocity.enabled
                and (mopd is None or mopd.config.get("joint_ppo"))):
            from .velocity import velocity_loss
            loss = loss + self.velocity.cfg["loss_coef"] * velocity_loss(
                self.actor.velocity_prediction[keep],b.body_velocity[keep],self.velocity.scale)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for model in (self.actor, self.critic):
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
        metrics = torch.stack((kl, clip, value_loss.detach(), surrogate.detach(), entropy.detach()))
        if mopd is not None:
            from .mopd import domain_stats
            return torch.cat((metrics, aux.detach(), domain_stats(kl_rows, b.demo[..., 0][keep])))
        return torch.cat((metrics,aux.detach())) if self.imitation is not None else metrics

    def _update_filtered(self):
        self.stopped_on_kl = False
        # Preserve sequence-shaped model inputs for BPTT. Select loss rows
        # after unpadding, using the same time/world order as stored actions.
        st = self.storage
        recurrent = self.actor.is_recurrent or self.critic.is_recurrent
        generator = st.recurrent_mini_batch_generator if recurrent else st.mini_batch_generator
        count = 0
        staged = getattr(self, "staged_pursuit", False)
        pending = None
        completed_batches = 0
        totals = dict(value=0., surrogate=0., entropy=0.)
        if self.imitation is not None:
            if hasattr(self.imitation, "policy_loss"):
                totals.update(dict.fromkeys(self.imitation.metric_names, 0.))
            elif self.imitation.combined:
                totals.update(hip_imitation=0., knee_imitation=0., roll_imitation=0.,
                              imitation_angles=0., imitation_height=0., movement_anchor=0.)
            elif self.imitation.legs_cfg is not None:
                totals.update(hip_imitation=0., knee_imitation=0., roll_imitation=0., movement_anchor=0.)
            else:
                totals.update(imitation_angles=0., imitation_height=0., movement_anchor=0.)
        steps_by_head = {}
        kl_sum = clip_sum = 0.
        kl_batches = 0
        initial_context = self.initial_context if getattr(self, "replay_initial_context", False) else None
        packed = getattr(self, "world_replay", False) and st.num_envs % self.num_mini_batches == 0
        from .ppo_replay import world_batches, world_slice
        interleave = packed and getattr(self.imitation, "mopd", None) is not None
        # Early stopping must not always favour the same world ranges.
        order = torch.randperm(self.num_mini_batches, device="cpu").tolist() if interleave else range(self.num_mini_batches)
        if packed:
            if self.replay_graph is not None:
                self.replay_graph.refresh_buffers(self)
            if initial_context is None:
                initial_context = (self.actor.empty_state(st.actions,st.num_envs) if hasattr(self.actor,"empty_state") else st.actions.new_zeros(32, st.num_envs, self.actor.width + 1))
            context_at_start = initial_context
            def generator(batches, epochs):
                return world_batches(st, context_at_start, batches, epochs, interleave, order)
            initial_context = None
        if initial_context is not None:
            # rsl_rl packs trajectories in world-major, then time-major order.
            segments = st.dones[:-1, :, 0].sum(0).long() + 1
        # Advantages are fixed across all PPO epochs. Check once per rollout
        # rather than synchronizing CUDA on every boolean gather in each loss.
        # World batches repeat in the same order each epoch. Transfer one
        # small bitmap instead of synchronizing for every gradient call.
        finite = torch.isfinite(st.advantages)
        if packed:
            layout = (-1, self.num_mini_batches) if interleave else (self.num_mini_batches, -1)
            flags = finite.view(finite.size(0), *layout, finite.size(-1)).all((0, 1 if interleave else 2)).tolist()
        else:
            all_finite = bool(finite.all())
        def flush_metrics():
            nonlocal completed_batches, clip_sum, kl_sum, kl_batches
            epoch_kl = 0.
            # Preserve Python accumulation order and the original KL threshold.
            for kl, clip, *losses in pending[:completed_batches, :2 + len(totals)].tolist():
                clip_sum += clip
                if self.desired_kl is not None:
                    epoch_kl += kl
                    kl_sum += kl
                    kl_batches += 1
                for key, value in zip(totals, losses, strict=True):
                    totals[key] += value
            completed_batches = 0
            return epoch_kl

        mopd = getattr(self.imitation, "mopd", None)
        if mopd is not None:
            from .mopd import GradientWindow, StepGuard, adapt_scale, domain_means
            window = GradientWindow(self.optimizer)
            limit = (self.desired_kl * mopd.config["kl_limit_factor"]
                     if self.desired_kl is not None else float("inf"))
            guard = StepGuard(self.actor, limit, mopd.config.get("kl_patience", 2))
            stats = st.actions.new_zeros(4, dtype=torch.float32)
            peak = 0.
            rehearsals = []
        scored = 0
        first_kl = None
        stopped = False
        used_graph = False
        for batch_index, b in enumerate(generator(self.num_mini_batches, self.num_learning_epochs)):
            width = st.num_envs // self.num_mini_batches
            index = order[batch_index % self.num_mini_batches]
            rows = world_slice(index, width, self.num_mini_batches, interleave)
            if self.imitation is not None:
                b.demo = self.imitation.targets[:, rows]
            if self.velocity is not None and self.velocity.enabled:
                b.body_velocity = self.velocity.target[:, rows]
            epoch = batch_index // self.num_mini_batches
            if initial_context is not None:
                batch_worlds = st.num_envs // self.num_mini_batches
                start = batch_index % self.num_mini_batches * batch_worlds
                stop = start + batch_worlds
                counts = segments[start:stop]
                first = counts.cumsum(0) - counts
                context = initial_context.new_zeros(initial_context.size(0), b.masks.size(1), initial_context.size(2))
                context[:, first] = initial_context[:, start:stop]
                b.hidden_states = (context, None)
            head = self.pass_heads[epoch] if self.pass_heads is not None else 0
            keep = slice(None)
            clean = flags[index][head] if packed else all_finite
            if not clean:
                # Share the same time/world indices across all loss terms.
                keep = torch.isfinite(b.advantages[..., head]).nonzero(as_tuple=True)
                if not keep[0].numel():
                    continue
            used_graph = packed and clean and self.replay_graph is not None
            def replay():
                if packed and self.replay_graph is not None:
                    return self.replay_graph.run(self, b, head, None if clean else keep)
                return self._gradients(b, head, keep, packed)

            metrics = replay()
            # MOPD checks KL within epochs as well. Graph replay
            # overwrites metrics in place, so save the row before replaying.
            if pending is None:
                pending = metrics.new_empty((self.num_mini_batches, metrics.numel()))
            pending[completed_batches].copy_(metrics)
            completed_batches += 1
            if self.desired_kl is not None:
                if self.schedule == "adaptive" and mopd is None:
                    kl = metrics[0].item()
                    if kl > self.desired_kl * 2:
                        self.learning_rate = max(5e-6 if staged else 1e-5, self.learning_rate / 1.5)
                    elif 0 < kl < self.desired_kl / 2:
                        self.learning_rate = min(getattr(self, "adaptive_lr_ceiling", 5e-5) if staged else 1e-2, self.learning_rate * 1.5)
                for group in self.optimizer.param_groups:
                    group["lr"] = self.learning_rate
            scored += 1
            if mopd is not None:
                if first_kl is None:
                    first_kl = float(metrics[0])
                window.add()
                if window.count < mopd.config["check_batches"] and completed_batches < self.num_mini_batches:
                    continue
                recent = pending[completed_batches-window.count:completed_batches, -4:].sum(0)
                stats.add_(recent)
                worst = float(domain_means(recent).max())
                peak = max(peak, worst)
                if not worst <= limit:
                    window = GradientWindow(self.optimizer)
                    accepted = guard.reject()
                else:
                    if mopd.replay is not None and count % mopd.config.get("replay_every", 1024) == 0:
                        rehearsals.append(window.rehearse(
                            self.actor, mopd.replay, worlds=mopd.config.get("replay_worlds", 8),
                            weight=mopd.config.get("replay_weight", .2)))

                    # Check the final strided mini-batch from both domains after
                    # Adam. Replayed gradients are never added to the window.
                    def check_candidate():
                        with torch.enable_grad():
                            return float(domain_means(replay()[-4:]).max())

                    accepted = guard.apply(window, check_candidate)
                if not accepted:
                    if guard.stopped:
                        stopped = True
                        break
                    if completed_batches == self.num_mini_batches:
                        flush_metrics()
                    continue
            else:
                self.optimizer.step()
            count += 1
            if self.pass_heads is not None:
                key = "optimizer_steps_" + self.objective_names[head]
                steps_by_head[key] = steps_by_head.get(key, 0) + 1
            if completed_batches == self.num_mini_batches:
                epoch_kl = flush_metrics()
                if mopd is None and staged and epoch_kl / self.num_mini_batches > .02:
                    self.stopped_on_kl = epoch + 1 < self.num_learning_epochs
                    break
        if completed_batches:
            flush_metrics()
        if used_graph and self.replay_graph.graph is not None:
            # Graph replay doesn't replace the Python distribution from rollout.
            # Refresh its std view after Adam so logging sees the current weights.
            self.actor.distribution.update(self.replay_graph.mean)
        st.clear()
        if first_kl is not None:
            mix_kl, ditch_kl = domain_means(stats).tolist()
            peak = max(peak, guard.accepted_peak)
            steps_by_head.update(mix_kl=mix_kl, ditch_kl=ditch_kl, peak_domain_kl=peak,
                                 proposal_kl=guard.raw_peak, accepted_kl=guard.accepted_peak,
                                 projected_steps=guard.projected, rejected_steps=guard.rejected,
                                 bc_rehearsals=len(rehearsals), lr_scale=mopd.lr_scale,
                                 applied_lr=self.learning_rate)
            if rehearsals:
                steps_by_head["bc_replay_mse"] = float(torch.stack(rehearsals).mean())
            if self.desired_kl is not None and "lr_down" in mopd.config:
                mopd.lr_scale = adapt_scale(mopd.config, mopd.lr_scale, peak, self.desired_kl, stopped)
            steps_by_head.update(mopd_batches=scored, replay_initial_kl=first_kl, mopd_kl_stop=float(stopped))
        return {**{key: value / max(1, scored) for key, value in totals.items()},
                "optimizer_steps":count, "policy_kl": kl_sum / max(1, kl_batches),
                "policy_clip_fraction": clip_sum / max(1, scored), **steps_by_head}

    def compute_returns(self, obs):
        st = self.storage
        last = self.critic(obs.apply(torch.nan_to_num)).detach()
        self.valid_transitions[-1, :, 0] &= finite_rows(last) | st.dones[-1, :, 0].bool()
        if not self.valid_transitions.all():
            masked_returns(st, self.valid_transitions, last, self.gamma, self.lam,
                           self.normalize_advantage_per_mini_batch)
            return
        if (not st.values.is_cuda or st.values.dtype != torch.float32 or
                st.dones.dtype != torch.uint8 or st.rewards.dtype != torch.float32):
            return super().compute_returns(obs)
        last = torch.nan_to_num(last)
        wp.launch(_returns, dim=st.values.shape[1], inputs=[
            wp.from_torch(st.values), wp.from_torch(st.rewards), wp.from_torch(st.dones),
            wp.from_torch(last), self.gamma, self.lam, wp.from_torch(st.returns)],
            stream=wp.stream_from_torch(torch.cuda.current_stream(last.device)))
        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)


class ObjectiveCritic(MLPModel):
    """Estimate a separate discounted return for each configured reward objective."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, *, objectives, **kwargs):
        super().__init__(obs, obs_groups, obs_set, objectives, **kwargs)


class ObjectivePPO(SteadyBotPPO):
    def configure_objectives(self, env, objectives, passes):
        # Ordering by first use survives scenario snapshots that sort mapping keys.
        self.objective_names = tuple(dict.fromkeys(passes))
        self.pass_heads = tuple(self.objective_names.index(name) for name in passes)
        manager = env.reward_manager
        self.step_terms = manager._step_reward
        self.reward_scale = env.step_dt if manager._scale_by_dt else 1.
        self.membership = self.step_terms.new_zeros((len(manager.active_terms), len(self.objective_names)))
        for head, name in enumerate(self.objective_names):
            for term in objectives[name]:
                self.membership[manager.active_terms.index(term), head] = 1.
        shape = (*self.storage.values.shape[:2], len(self.objective_names))
        self.objective_values = self.storage.values.new_empty(shape)
        self.objective_rewards = torch.empty_like(self.objective_values)
        self.objective_returns = torch.empty_like(self.objective_values)
        self.objective_advantages = torch.empty_like(self.objective_values)

    def act(self, obs):
        actions = super().act(obs)
        values = self.transition.values
        self.objective_values[self.storage.step].copy_(clean_rows(values, self.input_valid))
        # The stock rollout writer expects a scalar. Its value field is replaced
        # by the full vector only while producing the training mini-batches.
        self.transition.values = values[:, :1]
        return actions

    def process_env_step(self, obs, rewards, dones, extras):
        index = self.storage.step
        # MJLab retains the weighted per-term rates for this transition across reset.
        grouped = (self.step_terms @ self.membership) * self.reward_scale
        if "time_outs" in extras:
            grouped += self.gamma * self.objective_values[index] * extras["time_outs"].reshape(-1, 1)
        self.input_valid &= finite_rows(grouped)
        self.objective_rewards[index].copy_(clean_rows(grouped, self.input_valid))
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        last = self.critic(obs.apply(torch.nan_to_num)).detach()
        self.valid_transitions[-1, :, 0] &= finite_rows(last) | self.storage.dones[-1, :, 0].bool()
        for head in range(len(self.objective_names)):
            column = slice(head, head + 1)
            st = SimpleNamespace(values=self.objective_values[..., column],
                                 rewards=self.objective_rewards[..., column],
                                 returns=self.objective_returns[..., column],
                                 advantages=self.objective_advantages[..., column], dones=self.storage.dones)
            masked_returns(st, self.valid_transitions, last[:, column], self.gamma, self.lam,
                           self.normalize_advantage_per_mini_batch)

    def _update_filtered(self):
        st = self.storage
        original = (st.values, st.returns, st.advantages)
        st.values, st.returns, st.advantages = self.objective_values, self.objective_returns, self.objective_advantages
        try:
            return super()._update_filtered()
        finally:
            st.values, st.returns, st.advantages = original
