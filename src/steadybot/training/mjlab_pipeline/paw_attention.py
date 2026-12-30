"""Reproduce the selected paw robot's pre-action attention on a private ring."""

from copy import copy

from .universal_view import HEADS, attention_panel


TOKENS = ("IMU", "HL", "HR", "KL", "KR", "RL", "RR", "Cmd")
NAMES = ("Body IMU", "Left hip", "Right hip", "Left knee", "Right knee",
         "Left hip roll", "Right hip roll", "Radar + XYZ")
LEGEND = "H hip · K knee · R hip roll · L/R sides<br>IMU body · Cmd radar + XYZ"
FIELDS = ("env_ids", "spatial", "local_heads", "temporal", "pool_weights", "pool_age")


def _single_world_module(module):
    # Share parameters and constant buffers. Keep temporary attributes private.
    # The fused CUDA pass boundary requires a larger batch than one robot.
    probe = copy(module)
    probe._modules = {key: _single_world_module(child) if child is not None else None
                      for key, child in module._modules.items()}
    if hasattr(probe, "fused"):
        probe.fused = False
    return probe


def capture(actor, obs, env_id: int):
    """Run one read-only diagnostic query before act(), without sampling actions."""
    import torch

    from .live_bridge import attention_snapshot

    x = obs[actor.obs_groups[0]]
    if not 0 <= env_id < x.shape[0]:
        return {}
    with torch.inference_mode():
        selected = slice(env_id, env_id + 1)
        probe = _single_world_module(actor)
        probe.cache_backend = "reference"
        probe.diagnostics = True
        if actor._memory is not None:
            # Preserve the physical ring order and its cursor. get_hidden_state()
            # would linearize and copy the entire training batch.
            probe._memory = actor._memory[:, selected].clone()
            probe.cursor = actor.cursor.clone()
            probe.sums = actor.sums[:, selected].clone()
        probe({actor.obs_groups[0]: x[selected]})
        ids = torch.zeros(1, dtype=torch.long, device=x.device)
        snapshot = attention_snapshot(probe.attention, ids, x)
        snapshot["pool_weights"], snapshot["pool_age"] = probe.pool_snapshot(ids)
        snapshot["env_ids"] = ids + env_id
        return {"attn_" + key: value.cpu().numpy() for key, value in snapshot.items()}


class AttentionPanel:
    """Opt-in attention charts. Redraw a frozen sample on head or source changes."""

    def __init__(self, server):
        self.sample = None
        with server.gui.add_folder("Attention and memory", expand_by_default=False):
            self.enabled = server.gui.add_checkbox("Show selected robot", initial_value=False)
            self.head = server.gui.add_dropdown("Query head", options=HEADS)
            self.group = server.gui.add_dropdown("Pooling source", options=("All tokens", *NAMES))
            self.freeze = server.gui.add_checkbox("Freeze attention", initial_value=False)
            self.html = server.gui.add_html("")
        for control in (self.enabled, self.head, self.group):
            control.on_update(self._render)
        self._render()

    def _render(self, event=None):
        if not self.enabled.value:
            self.sample = None
            self.html.content = "Enable to sample attention for this robot during rollout."
        elif self.sample is None:
            self.html.content = "Waiting for the selected robot’s next attention sample…"
        else:
            self.html.content = attention_panel(
                self.sample, 0, HEADS.index(self.head.value), self.group.options.index(self.group.value),
                tokens=TOKENS, names=NAMES, legend=LEGEND,
            )

    def update(self, frame, env_id: int):
        if not self.enabled.value:
            return
        if self.sample is not None:
            if self.sample["env_ids"][0] != env_id:
                self.sample = None
                self._render()
            elif self.freeze.value:
                return
        if all("attn_" + key in frame for key in FIELDS) and frame["attn_env_ids"][0] == env_id:
            self.sample = {key: frame["attn_" + key] for key in FIELDS}
            self._render()
