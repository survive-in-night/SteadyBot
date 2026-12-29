"""Measure wheel clearance at the solver rate for the level banks of a gap."""

import torch
import warp as wp

from .hardware import HALF_WIDTH, RADIUS


@wp.kernel(enable_backward=False)
def _wheel_contacts(
    nacon: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec2i),
    dims: wp.array(dtype=int),
    count: int, left: int, right: int,
    touching: wp.array(dtype=int),
):
    i = wp.tid()
    # Contact storage beyond nacon is reused across solver calls.
    if i >= nacon[0]:
        return
    world = worlds[i]
    if world < 0 or world >= count or dims[i] <= 0:
        return
    a = pairs[i][0]
    b = pairs[i][1]
    if a >= 0 and b >= 0 and (a == left or a == right or b == left or b == right):
        wp.atomic_max(touching, world, 1)


@wp.func
def _bottom(center: wp.vec3, rotation: wp.mat33, radius: float, half_width: float):
    # Same tilted-cylinder support function as Jump.step.
    axis = wp.min(1.0, wp.abs(rotation[2, 2]))
    return center[2] - radius * wp.sqrt(1.0 - axis * axis) - half_width * axis


@wp.kernel(enable_backward=False)
def _track(
    positions: wp.array2d(dtype=wp.vec3),
    rotations: wp.array2d(dtype=wp.mat33),
    origins: wp.array2d(dtype=float),
    left: int, right: int, radius: float, half_width: float, deck: float,
    touching: wp.array(dtype=int),
    clear: wp.array(dtype=float),
    distance: wp.array(dtype=float),
):
    i = wp.tid()
    left_pos = positions[i, left]
    right_pos = positions[i, right]
    low = wp.min(_bottom(left_pos, rotations[i, left], radius, half_width),
                 _bottom(right_pos, rotations[i, right], radius, half_width))
    # Only a continuous interval of clearance can survive to the policy tick.
    # Renew the measurement after any intermediate wheel strike or support.
    if touching[i] == 0 and low - origins[i, 2] - deck > 0.002:
        if clear[i] == 0.0:
            distance[i] = origins[i, 0] - wp.max(left_pos[0], right_pos[0])
        clear[i] = 1.0
    else:
        clear[i] = 0.0
    touching[i] = 0


class DitchWheelClearance:
    """MJLab substep metric and first-clear position for the current flight."""

    def __init__(self, cfg, env):
        from .ditch import DECK

        self.deck = DECK
        self.clear = torch.zeros(env.num_envs, device=env.device)
        self.distance = torch.zeros_like(self.clear)
        self.touching = torch.zeros_like(self.clear, dtype=torch.int32)
        self.buffers = [wp.from_torch(t) for t in (self.touching, self.clear, self.distance)]
        self.origins = wp.from_torch(env.scene.env_origins)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.clear[ids] = 0.
        self.distance[ids] = 0.

    def __call__(self, env):
        # Jump is constructed during the first scenario reset, after the managers.
        course = env.jump.ditch
        course.takeoff = self
        data = env.sim.wp_data
        c = data.contact
        count = course.gap_count
        wheels = env.jump.wheels
        stream = wp.stream_from_torch(torch.cuda.current_stream(env.device)) if self.clear.is_cuda else None
        # MJLab's substep hook sees geom_xpos, geom_xmat and contacts from the
        # same forward pass. Integrated qpos would be one physics tick ahead.
        # Order the reads between consecutive physics graphs and publish the
        # result on Torch's stream via device events, without blocking the CPU.
        with wp.ScopedStream(stream, sync_enter=True, sync_exit=True):
            wp.launch(_wheel_contacts, dim=c.geom.shape[0], inputs=[
                data.nacon, c.worldid, c.geom, c.dim, count, *wheels, self.buffers[0]],
                device=env.sim.wp_device)
            wp.launch(_track, dim=count, inputs=[
                data.geom_xpos, data.geom_xmat, self.origins, *wheels, RADIUS, HALF_WIDTH,
                self.deck, *self.buffers], device=env.sim.wp_device)
        return self.clear


def takeoff_distance(course, distance):
    """Use a signed distance only for gap worlds with a current clearance sample."""
    tracker = getattr(course, "takeoff", None)
    if tracker is None:
        return distance
    return torch.where(tracker.clear > 0, tracker.distance, distance)
