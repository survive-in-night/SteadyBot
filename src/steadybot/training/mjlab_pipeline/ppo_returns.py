"""Compute PPO return targets in one device launch per rollout."""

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


class SteadyBotPPO(PPO):
    def compute_returns(self, obs):
        st = self.storage
        if (not st.values.is_cuda or st.values.dtype != torch.float32 or
                st.dones.dtype != torch.uint8 or st.rewards.dtype != torch.float32):
            return super().compute_returns(obs)
        last = self.critic(obs).detach()
        wp.launch(_returns, dim=st.values.shape[1], inputs=[
            wp.from_torch(st.values), wp.from_torch(st.rewards), wp.from_torch(st.dones),
            wp.from_torch(last), self.gamma, self.lam, wp.from_torch(st.returns)],
            stream=wp.stream_from_torch(torch.cuda.current_stream(last.device)))
        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)
