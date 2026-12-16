"""Segment-recurrent causal actor for 50 Hz SteadyBot control."""
import os
import torch
from torch import nn
from rsl_rl.models import MLPModel
from rsl_rl.utils import unpad_trajectories


class AttentionBlock(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.heads = width // 16
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.relative_bias = nn.Parameter(torch.zeros(self.heads, 17))

    def forward(self, tokens, past, valid, same_episode=None):
        # Both replay and inference use the same causal 16-step window.
        context = torch.cat((past, tokens), dim=0)
        q, k, v = self.qkv(self.norm(context)).reshape(context.size(0), -1, self.heads, 48).permute(1, 2, 0, 3).chunk(3, -1)
        time = torch.arange(tokens.size(0), device=tokens.device)[:, None] + 16
        age = time - torch.arange(context.size(0), device=tokens.device)
        available = torch.cat((valid, torch.ones_like(tokens[:, :, 0], dtype=torch.bool)), 0)
        mask = (age >= 0) & (age <= 16) & available.T[:, None, None, :]
        if same_episode is not None:
            mask = mask & same_episode
        # Small inference rounding errors can flip the next quantizer bin.
        if getattr(self,"export_precision",False):
            q, k, v = q.double(), k.double(), v.double()
        scores = q[:, :, 16:] @ k.transpose(-2, -1) * 0.25
        scores = scores + self.relative_bias[:, age.clamp(0, 16)]
        attended = (scores.masked_fill(~mask, -1e9).softmax(-1) @ v).permute(2, 0, 1, 3).flatten(2)
        x = tokens + self.out(attended.float() if getattr(self,"export_precision",False) else attended)
        return x + self.ff(x)


class RecurrentTransformer(MLPModel):
    is_recurrent = True

    width = 64

    def _get_latent_dim(self):
        return self.width

    def __init__(self, *args, **kwargs):
        # Per-token LayerNorm keeps normalization identical during rollout and PPO replay.
        kwargs["obs_normalization"] = False
        super().__init__(*args, **kwargs)
        self.embedding = nn.Sequential(nn.LayerNorm(self.obs_dim), nn.Linear(self.obs_dim, self.width))
        self.blocks = nn.ModuleList([AttentionBlock(self.width), AttentionBlock(self.width)])
        self._cache = None
        self._memory = None
        self.cache_backend = os.getenv("STEADYBOT_TRANSFORMER_CACHE", "reference")
        if self.cache_backend not in {"reference", "torch", "fused", "graph"}:
            raise ValueError(f"Unknown transformer cache backend: {self.cache_backend}")

    @property
    def memory(self):
        return self._cache.snapshot() if self._cache is not None else self._memory

    @memory.setter
    def memory(self, value):
        self._cache = None
        self._memory = value

    def _apply(self, fn, recurse=True):
        state = self.memory
        self.memory = None if state is None else fn(state)
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        if self._cache is not None:
            self.memory = self._cache.snapshot()
        return super()._load_from_state_dict(*args, **kwargs)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        x = obs[self.obs_groups[0]]
        if (self.cache_backend == "reference" or masks is not None or not x.is_cuda
                or torch.is_grad_enabled() or x.dtype != torch.float32
                or self.blocks[0].qkv.weight.dtype != torch.float32 or torch.jit.is_tracing()):
            return super().forward(obs, masks, hidden_state, stochastic_output)
        if len(self.obs_groups) > 1:
            x = super().get_latent(obs)
        output = self._cached_output(x)
        if self.distribution is None:
            return output
        if stochastic_output:
            self.distribution.update(output)
            return self.distribution.sample()
        return self.distribution.deterministic_output(output)

    @torch.inference_mode()
    def _cached_output(self, x):
        from .transformer_cache import TransformerCache

        if self._cache is None:
            self._cache = TransformerCache(x, self._memory, self.width)
            self._memory = None
        cache = self._cache
        if not hasattr(cache, "quantized_layers"):
            cache.quantized_layers = [layer for layer in self.modules() if getattr(layer, "hardware", False)]
        # Graph replay bypasses Python, so refresh changed weights before launching it.
        for layer in cache.quantized_layers:
            layer.refresh_int8()
        cache.prepare(self.blocks)
        if self.cache_backend == "graph" and cache.warmed:
            if cache.graph is None:
                cache.input = x.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.device(x.device), torch.cuda.graph(graph):
                    cache.output = cache.step(self, cache.input, fused=True)
                cache.velocity = getattr(self,"velocity_prediction",None)
                cache.graph = graph
            cache.input.copy_(x)
            cache.graph.replay()
            if cache.velocity is not None:
                self.velocity_prediction = cache.velocity
            return cache.output.clone()
        output = cache.step(self, x, fused=self.cache_backend != "torch")
        cache.warmed = True
        return output

    def replay_worlds(self, obs, state, dones):
        """Replay the original time/world grid without padding after resets."""
        x = super().get_latent(obs)
        memory = state[..., :self.width].reshape(2, 16, x.size(1), self.width)
        # A terminal action still sees its own episode. The next token starts
        # a new one and cannot attend to either the old tokens or rollout memory.
        episodes = torch.nn.functional.pad(dones[:-1, :, 0].T, (17, 0)).cumsum(1)
        same = episodes[:, None, 16:, None] == episodes[:, None, None, :]
        tokens, _, _ = self.sequence(x, memory, state[0, :, self.width], same)
        self.distribution.update(self.mlp(self.actor_features(tokens)))
        # PPO scores the actions in storage. Sampling again would synchronize CUDA.

    def actor_features(self, tokens):
        if getattr(self,"velocity_head",None) is None:
            return tokens
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            velocity = self.velocity_head(tokens.float())
        self.velocity_prediction = velocity
        if self.velocity_cfg["mode"] == "auxiliary_with_actor":
            if self.velocity_cfg["detach_velocity_for_actor"]:
                velocity = velocity.detach()
            return torch.cat((tokens, velocity), -1)
        return tokens

    def sequence(self, observations, memory, lengths, same_episode=None):
        tokens = self.embedding(observations)
        valid = torch.arange(16, device=tokens.device)[:, None] >= 16 - lengths
        next_memory = []
        for i, block in enumerate(self.blocks):
            past = memory[i]
            next_memory.append(torch.cat((past, tokens), 0)[-16:])
            tokens = block(tokens, past, valid, same_episode)
        return tokens, torch.stack(next_memory), (lengths + observations.size(0)).clamp(max=16)

    def get_latent(self, obs, masks=None, hidden_state=None):
        if masks is None and self._cache is not None:
            self.memory = self._cache.snapshot()
        x = super().get_latent(obs)
        batch = x.size(-2)
        state = self.memory if masks is None else hidden_state
        if state is None:
            state = x.new_zeros(32, batch, self.width + 1)
        memory = state[:, :, :self.width].reshape(2, 16, batch, self.width)
        lengths = state[0, :, self.width]
        tokens, next_memory, lengths = self.sequence(x.unsqueeze(0) if masks is None else x, memory, lengths)
        if masks is not None:
            return self.actor_features(unpad_trajectories(tokens, masks))
        self.memory = torch.cat((next_memory.reshape(32, batch, self.width), lengths.expand(32, 1, batch).transpose(1, 2)), -1).detach()
        return self.actor_features(tokens[0])

    def get_hidden_state(self):
        return self.memory

    def reset(self, dones=None, hidden_state=None):
        if dones is None:
            self.memory = hidden_state
        elif self._cache is not None:
            with torch.inference_mode():
                self._cache.lengths.masked_fill_(dones.reshape(-1).bool(), 0)
        elif self.memory is not None:
            self.memory = self.memory.masked_fill(dones.reshape(1, -1, 1).bool(), 0)

    def detach_hidden_state(self, dones=None):
        if self._memory is not None:
            self._memory = self._memory.detach()

class PursuitEmbedding(nn.Sequential):
    def __init__(self, base_dim, features=6, width=64):
        super().__init__(nn.LayerNorm(base_dim), nn.Linear(base_dim, width))
        self.features = features
        self.target = nn.Linear(features, width, bias=False)
        nn.init.zeros_(self.target.weight)

    def forward(self, observations):
        return self[1](self[0](observations[..., :-self.features])) + self.target(observations[..., -self.features:])


class PursuitTransformer(RecurrentTransformer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.embedding = PursuitEmbedding(self.obs_dim-6)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        if "embedding.target.weight" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["embedding.target.weight"] = torch.zeros_like(self.embedding.target.weight)
        return super().load_state_dict(state_dict, strict=strict, **kwargs)


class SpatialPursuitTransformer(RecurrentTransformer):
    width = 128

    def __init__(self, *args, velocity_estimation=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.embedding = nn.Sequential(nn.Linear(self.obs_dim, self.width), nn.LayerNorm(self.width))
        if velocity_estimation and velocity_estimation["enabled"]:
            self.velocity_cfg = velocity_estimation
            # Preserve the initialization stream for the critic and the environment.
            with torch.random.fork_rng(devices=[]):
                a, b = velocity_estimation["hidden_dims"]
                self.velocity_head = nn.Sequential(nn.Linear(self.width,a),nn.SiLU(),
                    nn.Linear(a,b),nn.SiLU(),nn.Linear(b,3))
                if velocity_estimation["mode"] == "auxiliary_with_actor":
                    first = self.mlp[0]
                    wider = nn.Linear(self.width+3,first.out_features)
                    with torch.no_grad():
                        wider.weight.zero_()
                        wider.weight[:,:self.width].copy_(first.weight)
                        wider.bias.copy_(first.bias)
                    self.mlp[0] = wider


class StatefulTorquePolicy(nn.Module):
    """Single-world ONNX step. The caller owns memory and resets it per episode."""

    def __init__(self, actor, include_velocity=False):
        super().__init__()
        self.actor = actor
        self.include_velocity = include_velocity

    def forward(self, observation, memory, length):
        latent, next_memory, next_length = self.actor.sequence(observation.unsqueeze(0), memory, length)
        result = (torch.tanh(self.actor.mlp(self.actor.actor_features(latent[0]))), next_memory, next_length)
        return (*result, self.actor.velocity_prediction) if self.include_velocity else result
