"""Gated delta-rule actor. A matrix per head carries information across PPO segments."""
import torch
from torch import nn
from torch.nn import functional as F
from rsl_rl.models import MLPModel
from rsl_rl.utils import unpad_trajectories


def delta_step(memory, q, k, v, alpha, beta):
    prior = alpha.unsqueeze(-1) * memory
    error = v - (prior @ k.unsqueeze(-1)).squeeze(-1)
    memory = prior + (beta * error).unsqueeze(-1) * k.unsqueeze(-2)
    return (memory @ q.unsqueeze(-1)).squeeze(-1), memory


def delta_chunk(memory, q, k, v, alpha, beta):
    """Solve delta corrections in parallel within one short causal chunk (B,H,T,D)."""
    log_decay = alpha.squeeze(-1).clamp_min(1e-30).log().cumsum(-1)
    decay = (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)).clamp(max=0).exp().tril()
    carry = log_decay.exp().unsqueeze(-1)
    gram = k @ k.transpose(-1, -2)
    lower = (beta * decay * gram).tril(-1)
    rhs = beta * (v - carry * (k @ memory.transpose(-1, -2)))
    corrections = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    y = carry * (q @ memory.transpose(-1,-2)) + (decay * (q @ k.transpose(-1,-2))) @ corrections
    end = carry[..., -1:, :] * memory + (corrections * decay[..., -1, :].unsqueeze(-1)).transpose(-1,-2) @ k
    return y, end


class RMSNorm(nn.Module):
    """Primitive ops also work in ONNX opset 18."""
    def __init__(self,width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self,x):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * self.weight


class DeltaBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = RMSNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.gates = nn.Linear(64, 8)
        nn.init.constant_(self.gates.bias[:4], 3.0)
        self.out = nn.Linear(64, 64)
        self.ff = nn.Sequential(RMSNorm(64), nn.Linear(64,128), nn.GELU(), nn.Linear(128,64))

    def forward(self, tokens, memory, chunked=False):
        with torch.autocast("cuda", enabled=tokens.is_cuda, dtype=torch.float16):
            x = self.norm(tokens)
            projected = self.qkv(x)
            gates = self.gates(x)
        single_step = (tokens.is_cuda and tokens.shape[0] == 1 and not torch.is_grad_enabled()
                       and not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export())
        if single_step:
            from .delta_inference import recurrent_step
            attended, memory = recurrent_step(memory, projected[0], gates[0])
            attended = attended.unsqueeze(0)
        else:
            q, k, v = projected.float().reshape(*x.shape[:2], 4, 48).chunk(3, -1)
            alpha, beta = gates.float().sigmoid().unsqueeze(-1).chunk(2, -2)
            q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
            attended, memory = self._replay(memory, q, k, v, alpha, beta, chunked)
        with torch.autocast("cuda", enabled=tokens.is_cuda, dtype=torch.float16):
            residual = tokens + self.out(attended.flatten(-2))
            return residual + self.ff(residual), memory

    def _replay(self, memory, q, k, v, alpha, beta, chunked):
        if chunked:
            outputs = []
            for group in zip(*(a.permute(1,2,0,3).split(8,dim=2) for a in (q,k,v,alpha,beta))):
                y,memory = delta_chunk(memory,*group)
                outputs.append(y.permute(2,0,1,3))
            attended = torch.cat(outputs)
        else:
            outputs = []
            for group in zip(q.unbind(),k.unbind(),v.unbind(),alpha.unbind(),beta.unbind()):
                y,memory = delta_step(memory,*group)
                outputs.append(y)
            attended = torch.stack(outputs)
        return attended, memory


class DeltaActor(MLPModel):
    is_recurrent = True

    def _get_latent_dim(self):
        return 64

    def __init__(self,*args,**kwargs):
        kwargs["obs_normalization"] = False
        super().__init__(*args,**kwargs)
        self.embedding = nn.Sequential(nn.LayerNorm(self.obs_dim),nn.Linear(self.obs_dim,64))
        self.blocks = nn.ModuleList([DeltaBlock(),DeltaBlock()])
        self.memory = None

    def sequence(self,x,state,chunked=False):
        with torch.autocast("cuda",enabled=x.is_cuda,dtype=torch.float16):
            x = self.embedding(x)
        states = []
        for i,block in enumerate(self.blocks):
            x,m = block(x,state[i],chunked)
            states.append(m)
        return x.float(),torch.stack(states)

    def get_latent(self,obs,masks=None,hidden_state=None):
        x = super().get_latent(obs)
        batch = x.size(-2)
        memory = self.memory if masks is None else hidden_state
        if memory is None:
            memory = x.new_zeros(2,batch,1024)
        y,next_state = self.sequence(x.unsqueeze(0) if masks is None else x,
                                     memory.reshape(2,batch,4,16,16),
                                     chunked=masks is not None and x.shape[0] >= 8)
        if masks is not None:
            return unpad_trajectories(y,masks)
        self.memory = next_state.reshape(2,batch,1024).detach()
        return y[0]

    def get_hidden_state(self):
        return self.memory

    def reset(self,dones=None,hidden_state=None):
        if dones is None:
            self.memory = hidden_state
        elif self.memory is not None:
            self.memory = self.memory.masked_fill(dones.reshape(1,-1,1).bool(),0)

    def detach_hidden_state(self,dones=None):
        if self.memory is not None:
            self.memory = self.memory.detach()


class DeltaTorquePolicy(nn.Module):
    def __init__(self,actor):
        super().__init__()
        self.actor = actor

    def forward(self,observation,memory):
        latent,state = self.actor.sequence(observation.unsqueeze(0),memory.unsqueeze(1))
        return self.actor.mlp(latent[0]).tanh(),state.squeeze(1)
