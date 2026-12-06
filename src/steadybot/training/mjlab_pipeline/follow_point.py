"""Smooth, arc-length parameterized pursuit paths and local command generation."""
import math

import numpy as np
import torch

from .world_rng import uniform_batch

TASK_ID = "Mjlab-FollowPoint-Flat-SteadyBot"
PROGRAM_ID = "follow-point-v1"


def path_table(device):
    # Start bending early enough for even the slowest first leg to reach a turn.
    s = np.arange(3301) / 100
    cycle = np.remainder(s, 8.0)
    def ease(x):
        u = np.clip(x, 0, 1)
        return u * u * (3 - 2 * u)
    angle = 1.15 * (ease((cycle - .6) / 3) - ease((cycle - 4.6) / 3))
    tangent = np.column_stack((np.cos(angle), np.sin(angle)))
    points = np.vstack(([0., 0.], np.cumsum((tangent[:-1] + tangent[1:]) / 200, axis=0)))
    return torch.as_tensor(np.column_stack((points, tangent, angle)), device=device, dtype=torch.float32)


def travel(time, duration, speed):
    """Integral of a smoothstep velocity ramp, with symmetric braking."""
    t = (time - 3).clamp_min(0).minimum(duration)
    ramp = 3.
    u = t.clamp(max=ramp) / ramp
    v = (duration - t).clamp(max=ramp) / ramp
    def integral(x):
        return ramp * (x**3 - .5 * x**4)
    distance = torch.where(t < ramp, integral(u), t - ramp / 2)
    distance = torch.where(t > duration-ramp, duration-ramp-integral(v), distance)
    k = u.minimum(v)
    return distance * speed, speed * k.square() * (3 - 2*k)


def leg(table, distance, rate, scale, mirror, heading):
    index = distance / scale * 100
    left = index.long().clamp(0, len(table)-2)
    f = (index-left).unsqueeze(1)
    a, b = table[left], table[left+1]
    # Cubic Hermite interpolation matches positions and tangents across cells.
    p = (1-3*f*f+2*f**3)*a[:,:2] + (3*f*f-2*f**3)*b[:,:2]
    p += .01*((f-2*f*f+f**3)*a[:,2:4] + (f**3-f*f)*b[:,2:4])
    angle = torch.lerp(a[:,4], b[:,4], f[:,0]) * mirror
    x = torch.where(mirror == 0, distance, p[:,0]*scale)
    y = p[:,1]*scale*mirror
    c, s = heading.cos(), heading.sin()
    xy = torch.stack((c*x-s*y, s*x+c*y), 1)
    tangent = torch.stack(((heading+angle).cos(), (heading+angle).sin()), 1)
    turning = (b[:,4]-a[:,4]).abs() * mirror.abs() > 1e-7
    return xy, rate[:,None]*tangent, turning


def route(table, time, params):
    duration, speed, scale, mirror, heading, pause, split, turn = params.unbind(1)
    first_duration = (duration - pause) * split
    second_duration = duration - pause - first_duration
    second_time = time - first_duration - pause
    d1, v1 = travel(time, first_duration, speed)
    d2, v2 = travel(second_time, second_duration, speed)
    first, velocity1, bend1 = leg(table, d1, v1, scale, mirror, heading)
    second, velocity2, bend2 = leg(table, d2, v2, scale, -mirror, heading + turn)
    turning = torch.where(second_time > 3, bend2, bend1)
    stopped = (time >= 3 + first_duration) & (second_time <= 3)
    phase = torch.where(turning, 2, 1)
    phase = torch.where(stopped | (time >= 3 + duration), 3, phase)
    return first + second, velocity1 + velocity2, torch.where(time <= 3, 0, phase)


def local_command(error, velocity, yaw):
    desired = velocity + 1.4*error
    c, s = yaw.cos(), yaw.sin()
    forward = c*desired[:,0]+s*desired[:,1]
    side = -s*desired[:,0]+c*desired[:,1]
    angle = torch.atan2(side, forward)
    moving = desired.norm(dim=1) > .015
    return torch.stack((forward.clamp(0,.85), torch.zeros_like(forward),
                        torch.where(moving, (2*angle).clamp(-1.3,1.3), 0.)),1)


class Pursuit:
    def __init__(self, env):
        self.table = path_table(env.device)
        self.params = torch.zeros((env.num_envs,8),device=env.device)
        self.params[:,2] = 1
        self.origin = self.params[:,:2].clone()
        self.target = self.origin.clone()
        self.time_close = self.params[:,0].clone()
        self.wheels, _ = env.scene["robot"].find_bodies(("left_wheel","right_wheel"),preserve_order=True)

    def reset(self, env, ids, positions):
        episodes = env.steadybot_episode_counters[ids]
        def sample(stream, lo, hi):
            return uniform_batch(env,ids,episodes,stream,lo,hi)
        level = torch.as_tensor(getattr(env,"steadybot_curriculum_level",.15),device=env.device)
        difficulty = ((level-.15)/.85).clamp(0,1)
        if getattr(env.cfg, "auto_reset", True) is False:
            difficulty = torch.ones_like(difficulty)
        mirror = torch.where(sample(1603,0,1) < .5, -1., 1.)
        turn_sign = torch.where(sample(1604,0,1) < .5, -1., 1.)
        self.params[ids] = torch.stack((
            sample(1600,26,40), .25 + sample(1601,0,1)*(.10+.30*difficulty),
            sample(1602,.85,1.18), mirror, sample(1605,-math.pi,math.pi),
            sample(1606,3,6), sample(1607,.4,.6),
            turn_sign * sample(1608,math.pi/2,math.pi),
        ),1)
        self.origin[ids] = positions[:,:2]
        self.target[ids] = positions[:,:2]
        self.time_close[ids] = 0

    def refresh(self, env):
        time = env.episode_length_buf * env.step_dt
        delta,self.velocity,self.phase = route(self.table,time,self.params)
        robot = env.scene["robot"].data
        xy = robot.body_link_pos_w[:,self.wheels,:2].mean(1)
        self.origin = torch.where((time==0)[:,None],xy,self.origin)
        self.target = self.origin + delta
        self.error = self.target - xy
        self.distance = self.error.norm(dim=1)
        yaw = robot.heading_w
        self.command = local_command(self.error,self.velocity,yaw)
        self.command = torch.where((time<=3)[:,None],0.,self.command)
        return time
