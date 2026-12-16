"""Single-query attention over SteadyBot's 16 previous control steps."""
import torch
import warp as wp

HalfHead = wp.types.vector(16, wp.float16)
Head = wp.types.vector(16, wp.float32)


@wp.kernel
def _attend(ring: wp.array4d(dtype=HalfHead), qkv: wp.array3d(dtype=HalfHead),
            bias: wp.array2d(dtype=float), cursor: wp.array(dtype=int),
            lengths: wp.array(dtype=int), result: wp.array2d(dtype=Head)):
    world, head = wp.tid()
    q = Head(qkv[world, head, 0])
    k = qkv[world, head, 1]
    v = qkv[world, head, 2]
    maximum = wp.dot(q, Head(k)) * 0.25 + bias[head, 0]
    total = float(1.0)
    value = Head(v)
    write = cursor[0]
    for age in range(1, lengths[world] + 1):
        slot = (write + 16 - age) % 16
        score = wp.dot(q, Head(ring[world, head, slot, 0])) * 0.25 + bias[head, age]
        new_max = wp.max(maximum, score)
        old_weight = wp.exp(maximum - new_max)
        weight = wp.exp(score - new_max)
        value = value * old_weight + Head(ring[world, head, slot, 1]) * weight
        total = total * old_weight + weight
        maximum = new_max
    result[world, head] = value / total
    ring[world, head, write, 0] = k
    ring[world, head, write, 1] = v


@wp.kernel
def _snapshot(history: wp.array4d(dtype=float), cursor: wp.array(dtype=int),
              lengths: wp.array(dtype=int), result: wp.array3d(dtype=float)):
    token, world, feature = wp.tid()
    age_slot = token % 16
    length = lengths[world]
    value = float(0.0)
    if feature == history.shape[3]:
        value = float(length)
    elif age_slot >= 16 - length:
        value = history[token // 16, (cursor[0] + age_slot) % 16, world, feature]
    result[token, world, feature] = value


def fused_attention(ring, qkv, bias, cursor, lengths):
    output = torch.empty(qkv.shape[0], qkv.shape[1], 16, device=qkv.device, dtype=torch.float32)
    # Rollout reads the learned bias. Let PyTorch allocate its gradient during PPO replay.
    wp.launch(_attend, dim=output.shape[:2], inputs=[
        wp.from_torch(ring, dtype=HalfHead), wp.from_torch(qkv, dtype=HalfHead),
        wp.from_torch(bias, requires_grad=False), wp.from_torch(cursor), wp.from_torch(lengths),
        wp.from_torch(output, dtype=Head),
    ], stream=wp.stream_from_torch(torch.cuda.current_stream(qkv.device)))
    return output


class TransformerCache:
    def __init__(self, x, state, width=64):
        wp.init()
        batch = x.size(0)
        self.position = torch.zeros(1, device=x.device, dtype=torch.int32)
        self.slots = torch.arange(16, device=x.device)
        self.lengths = torch.zeros(batch, device=x.device, dtype=torch.int32)
        self.history = x.new_zeros(2, 16, batch, width)
        self.kv = torch.zeros(2, batch, width // 16, 16, 2, 16, device=x.device, dtype=torch.float16)
        self.graph = None
        self.warmed = False
        self.versions = None
        if state is not None:
            self.history.copy_(state[:, :, :width].reshape_as(self.history))
            self.lengths.copy_(state[0, :, width])
        self.restored = state is not None

    def snapshot(self):
        result = self.history.new_empty((32, self.history.size(2), self.history.size(3) + 1))
        wp.launch(_snapshot, dim=result.shape, inputs=[
            wp.from_torch(self.history), wp.from_torch(self.position),
            wp.from_torch(self.lengths), wp.from_torch(result),
        ], stream=wp.stream_from_torch(torch.cuda.current_stream(result.device)))
        return result

    def prepare(self, blocks):
        versions = tuple(p._version for block in blocks for m in (block.norm, block.qkv)
                         for p in m.parameters())
        if self.versions != versions and (self.restored or self.versions is not None):
            for i, block in enumerate(blocks):
                projected = block.qkv(block.norm(self.history[i])).unflatten(-1, (block.heads, 3, 16))
                self.kv[i].copy_(projected[:, :, :, 1:].permute(1, 2, 0, 3, 4))
        self.versions = versions

    def attention(self, i, qkv, bias, fused):
        ring = self.kv[i]
        if fused:
            return fused_attention(ring, qkv, bias, self.position, self.lengths)
        ages = (self.position - 1 - self.slots) % 16 + 1
        q, k, v = qkv.float().unbind(2)
        past_scores = (ring[:, :, :, 0].float() * q.unsqueeze(2)).sum(-1) * 0.25
        past_scores = (past_scores + bias[:, ages]).masked_fill(
            ages > self.lengths[:, None, None], -torch.inf)
        scores = torch.cat(((q*k).sum(-1, keepdim=True)*0.25 + bias[:, :1], past_scores), -1)
        weights = scores.softmax(-1)
        result = weights[:, :, :1]*v + (weights[:, :, 1:, None]*ring[:, :, :, 1]).sum(2)
        ring.index_copy_(2, self.position.long(), qkv[:, :, None, 1:])
        return result

    def step(self, actor, x, fused):
        tokens = actor.embedding(x)
        position = self.position.long()
        for i, block in enumerate(actor.blocks):
            self.history[i].index_copy_(0, position, tokens.unsqueeze(0))
            qkv = block.qkv(block.norm(tokens)).unflatten(-1, (block.heads, 3, 16)).half()
            attended = self.attention(i, qkv, block.relative_bias, fused)
            tokens = tokens + block.out(attended.flatten(1))
            tokens = tokens + block.ff(tokens)
        self.position.add_(1).remainder_(16)
        self.lengths.add_(1).clamp_max_(16)
        return actor.mlp(actor.actor_features(tokens))
