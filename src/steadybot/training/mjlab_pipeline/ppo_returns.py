"""SteadyBot PPO with per-world validity checks and batched GAE."""

import torch
import warp as wp
from rsl_rl.algorithms import PPO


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


def finite_rows(*values):
    return torch.stack([x.isfinite().reshape(x.shape[0], -1).all(1) for x in values]).all(0)


def clean_rows(x, valid):
    return torch.where(valid.reshape((-1,) + (1,) * (x.ndim - 1)), x, 0.)


def standardize(values):
    return (values - values.mean()) / (values.std(unbiased=values.numel() > 1) + 1e-8)


def masked_returns(st, valid, bootstrap, gamma, lam, per_batch):
    following = torch.nan_to_num(bootstrap)
    tail = torch.zeros_like(following)
    for t in reversed(range(len(st.rewards))):
        continuing = ~st.dones[t].bool()
        if t + 1 < len(valid):
            continuing &= valid[t + 1]
        delta = st.rewards[t] - st.values[t] + gamma * torch.where(continuing, following, 0.)
        tail = torch.where(valid[t], delta + gamma * lam * torch.where(continuing, tail, 0.), 0.)
        st.returns[t] = torch.where(valid[t], tail + st.values[t], 0.)
        following = st.values[t]
    advantages = (st.returns - st.values)[valid]
    if advantages.numel() and not per_batch:
        advantages = standardize(advantages)
    st.advantages.fill_(float("nan"))
    st.advantages[valid] = advantages


class SteadyBotPPO(PPO):
    def act(self, obs):
        self.input_valid = finite_rows(*obs.values())
        if not self.input_valid.all():
            obs = obs.apply(lambda x: clean_rows(x, self.input_valid))
        actions = super().act(obs)
        tr = self.transition
        self.input_valid &= finite_rows(actions, tr.values, tr.actions_log_prob, *tr.distribution_params)
        return clean_rows(actions, self.input_valid)

    def process_env_step(self, obs, rewards, dones, extras):
        valid = self.input_valid & finite_rows(rewards, *obs.values())
        if "invalid_physics" in extras:
            valid &= ~extras["invalid_physics"].reshape(-1).bool()
        if "standing_record_s" in extras:
            ended = dones.bool() & valid
            if ended.any():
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
        excluded = int((~valid).sum())
        if not excluded:
            result = super().update()
        else:
            result = self._update_filtered()
        if getattr(self, "outcomes", None):
            records, durations, early = torch.cat(self.outcomes).unbind(1)
            result.update(standing_record_mean_s=records.mean().item(),
                          standing_record_median_s=records.median().item(),
                          standing_one_second_fraction=(records >= 1).float().mean().item(),
                          episode_duration_s=durations.mean().item(),
                          early_fall_fraction=early.mean().item())
            self.outcomes.clear()
        result["excluded_transitions"] = excluded
        return result

    def _update_filtered(self):
        # Preserve sequence-shaped model inputs for BPTT. Select loss rows
        # after unpadding, using the same time/world order as stored actions.
        st = self.storage
        recurrent = self.actor.is_recurrent or self.critic.is_recurrent
        generator = st.recurrent_mini_batch_generator if recurrent else st.mini_batch_generator
        count = 0
        totals = dict(value=0., surrogate=0., entropy=0.)
        for b in generator(self.num_mini_batches, self.num_learning_epochs):
            keep = torch.isfinite(b.advantages[..., 0])
            if not keep.any():
                continue
            self.actor(b.observations, masks=b.masks, hidden_state=b.hidden_states[0], stochastic_output=True)
            log_prob = self.actor.get_output_log_prob(b.actions)[keep]
            entropy = self.actor.output_entropy[keep].mean()
            values = self.critic(b.observations, masks=b.masks, hidden_state=b.hidden_states[1])[keep]
            old_values, targets = b.values[keep], b.returns[keep]
            advantage = b.advantages[..., 0][keep]
            if self.normalize_advantage_per_mini_batch:
                advantage = standardize(advantage)
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.no_grad():
                    kl = self.actor.get_kl_divergence(
                        tuple(p[keep] for p in b.old_distribution_params),
                        tuple(p[keep] for p in self.actor.output_distribution_params)).mean()
                    if kl > self.desired_kl * 2:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif 0 < kl < self.desired_kl / 2:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.learning_rate
            ratio = (log_prob - b.old_actions_log_prob[..., 0][keep]).exp()
            surrogate = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(
                1 - self.clip_param, 1 + self.clip_param)).mean()
            error = (values - targets).square()
            if self.use_clipped_value_loss:
                clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
                error = torch.maximum(error, (clipped - targets).square())
            value_loss = error.mean()
            loss = surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy
            self.optimizer.zero_grad()
            loss.backward()
            for model in (self.actor, self.critic):
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            count += 1
            for key, value in zip(totals, (value_loss, surrogate, entropy), strict=True):
                totals[key] += value.detach().item()
        st.clear()
        return {key: value / max(1, count) for key, value in totals.items()}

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
