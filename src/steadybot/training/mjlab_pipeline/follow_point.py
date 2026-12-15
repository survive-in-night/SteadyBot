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


def reach_speed_profile(distance, radius):
    remaining = (distance - radius).clamp_min(0.)
    # Slow creep at the boundary, with a continuous approach from cruising speed.
    return torch.where(distance > radius, (.06 + .8 * remaining).clamp(max=.85), 0.)


def maneuver_route(time, params, burst_ramp_s=1.0):
    """Analytic integrals of linear speed ramps and a constant-speed circular arc."""
    first, second, pause, cruise, peak, hold, heading, turn, turn_time = params.unbind(1)
    def ramp(t, start, duration):
        elapsed = (t - start).clamp_min(0)
        fraction = (elapsed / duration).clamp(max=1)
        return fraction, fraction * (elapsed - .5 * fraction * duration)

    def straight(t, schedule):
        distance = torch.zeros_like(t)
        speed = torch.zeros_like(t)
        for start, duration, change in schedule:
            fraction, area = ramp(t, start, duration)
            distance += change * area
            speed += change * fraction
        return distance, speed

    t = (time - 3).clamp_min(0).minimum(first)
    burst = 3.
    brake = burst + burst_ramp_s + hold
    d1, v1 = straight(t, ((0, 1, cruise), (burst, burst_ramp_s, peak-cruise),
                           (brake, 1, cruise-peak), (first-1, 1, -cruise)))
    u = (time-3-first-pause).clamp_min(0).minimum(second)
    arc_start = 4.
    before, vb = straight(u.clamp(max=arc_start), ((0, 1, cruise), (3, 1, .25-cruise)))
    angle = turn * ((u-arc_start)/turn_time).clamp(0, 1)
    radius = .25 * turn_time / torch.where(turn == 0, 1., turn)
    after_time = (u-arc_start-turn_time).clamp_min(0)
    after, va = straight(after_time, ((0, 1, cruise-.25), (second-arc_start-turn_time-1, 1, -cruise)))
    after += .25 * after_time
    arc_x = torch.where(turn == 0, .25*(u-arc_start).clamp_min(0).minimum(turn_time), radius*angle.sin())
    x = d1 + before + arc_x + after*turn.cos()
    y = radius*(1-angle.cos()) + after*turn.sin()
    c, s = heading.cos(), heading.sin()
    position = torch.stack((c*x-s*y, s*x+c*y), 1)
    speed = torch.where(u <= arc_start, vb, .25 + va)
    velocity = torch.stack((v1*c + speed*(heading+angle).cos(), v1*s + speed*(heading+angle).sin()), 1)
    stage = torch.ones_like(time, dtype=torch.long)
    stage = torch.where((t >= burst) & (t < brake+1), 4, stage)
    stage = torch.where((u >= arc_start) & (u < arc_start+turn_time) & (turn != 0), 2, stage)
    stage = torch.where(((t >= first) & (u == 0)) | (u >= second), 3, stage)
    return position, velocity, torch.where(time <= 3, 0, stage)


def target_lost(env):
    path = env.pursuit
    far = path.distance >= path.limits["lost_distance_m"]
    if path.recovery:
        # Update once per physics control step, before any individual reset.
        index = path.window_index
        closing = (path.previous_distance - path.distance) / env.step_dt
        closing = torch.where(path.window_count == 0, 0., closing)
        current = torch.stack((closing, path.approach_speed), 1)
        path.window_sum += current - path.history[index]
        path.history[index].copy_(current)
        path.window_index = (index + 1) % len(path.history)
        path.window_count.add_(1).clamp_(max=len(path.history))
        path.previous_distance.copy_(path.distance)
        mean = path.window_sum / path.window_count[:, None]
        far &= (mean[:,0] < path.recovery["closing_speed_m_s"]) & (mean[:,1] < path.recovery["approach_speed_m_s"])
    path.lost_steps = torch.where(far, path.lost_steps + 1, 0)
    return path.lost_steps >= math.ceil(path.limits["lost_duration_s"] / env.step_dt)


def target_lost_fraction(env):
    return env.termination_manager.get_term("target_lost").float()


def far_positive_reward_fraction(env):
    path = env.pursuit
    far = path.distance >= path.limits["fade_end_m"]
    path.far_steps += far
    path.far_positive_steps += far & (env.reward_buf > 0)
    return path.far_positive_steps / path.far_steps.clamp_min(1)


class Pursuit:
    def __init__(self, env, limits=None, recovery=None, spawn_radius=None, stationary=None):
        self.stationary = stationary
        self.spawn_radius = spawn_radius
        self.limits = limits
        self.recovery = recovery
        self.lost_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.far_steps = torch.zeros_like(self.lost_steps)
        self.far_positive_steps = torch.zeros_like(self.lost_steps)
        self.table = path_table(env.device)
        self.params = torch.zeros((env.num_envs,8),device=env.device)
        self.params[:,2] = 1
        if recovery:
            self.maneuvers = torch.ones((env.num_envs, 9), device=env.device)
            window = max(1, round(recovery["window_s"]/env.step_dt))
            self.history = torch.zeros((window, env.num_envs, 2), device=env.device)
            self.window_sum = torch.zeros_like(self.history[0])
            self.window_count = torch.zeros_like(self.lost_steps)
            self.previous_distance = torch.zeros_like(self.params[:,0])
            self.window_index = 0
        self.origin = self.params[:,:2].clone()
        self.spawn_offset = torch.zeros_like(self.origin)
        self.target = self.origin.clone()
        self.time_close = self.params[:,0].clone()
        self.wheels, _ = env.scene["robot"].find_bodies(("left_wheel","right_wheel"),preserve_order=True)

    def reset(self, env, ids, positions, orientations=None):
        episodes = env.steadybot_episode_counters[ids]
        def sample(stream, lo, hi):
            return uniform_batch(env,ids,episodes,stream,lo,hi)
        # Stationary terrain training uses only counter streams 1617/1618.
        # Still populate the route metadata for offline evaluation reports.
        if not (self.stationary and hasattr(env, "land_region") and env.cfg.auto_reset):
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
            if self.recovery:
                peak = sample(1613, self.recovery.get("burst_min_m_s", .55),
                              self.recovery.get("burst_max_m_s", .70))
                hold = (torch.full_like(peak, self.recovery["burst_hold_s"])
                        if "burst_hold_s" in self.recovery else sample(1614, 2, 3))
                self.maneuvers[ids] = torch.stack((
                    sample(1610,10,14), sample(1611,10,14), sample(1606,3,6),
                    sample(1612,.25,.45), peak, hold,
                    sample(1605,-math.pi,math.pi), turn_sign*sample(1615,math.radians(60),math.radians(110)),
                    sample(1616,1.5,2.5)), 1)
        if self.recovery:
            self.history[:,ids] = 0
            self.window_sum[ids] = 0
            self.window_count[ids] = 0
        if self.spawn_radius is not None:
            angle = sample(1617, -math.pi, math.pi)
            radius = sample(1618, *self.spawn_radius)
            self.spawn_offset[ids] = radius[:, None] * torch.stack((angle.cos(), angle.sin()), 1)
        self.origin[ids] = positions[:,:2] + self.spawn_offset[ids]
        if hasattr(self, "stages"):
            self.stages.assign(env, ids, self, sample, orientations)
        # Stage assignment can replace both cruise and burst speeds.
        if self.recovery and not self.stationary and "speed_scale" in self.recovery:
            self.maneuvers[ids, 3:5] *= self.recovery["speed_scale"]
        # Apply the bonus in physical units after curriculum and speed scaling.
        if (self.recovery and not self.stationary and hasattr(self, "stages")
                and "early_burst_bonus_m_s" in self.recovery):
            self.maneuvers[ids, 4] += (self.stages.stage[ids] <= 2) * self.recovery["early_burst_bonus_m_s"]
        self.target[ids] = self.origin[ids]
        self.time_close[ids] = 0
        self.lost_steps[ids] = 0
        self.far_steps[ids] = 0
        self.far_positive_steps[ids] = 0

    def refresh(self, env):
        time = env.episode_length_buf * env.step_dt
        if self.stationary:
            delta = torch.zeros_like(self.origin)
            self.velocity = delta
            self.end_time = torch.full_like(time, self.stationary["deadline_s"])
            self.phase = torch.ones_like(env.episode_length_buf)
        elif self.recovery:
            delta,self.velocity,self.phase = maneuver_route(time,self.maneuvers,self.recovery.get("burst_ramp_s", 1.0))
            self.end_time = self.maneuvers[:,:3].sum(1) + 8
        else:
            delta,self.velocity,self.phase = route(self.table,time,self.params)
            self.end_time = self.params[:,0] + 6
        robot = env.scene["robot"].data
        xy = robot.body_link_pos_w[:,self.wheels,:2].mean(1)
        self.origin = torch.where((time==0)[:,None],xy + self.spawn_offset,self.origin)
        self.target = self.origin + delta
        self.error = self.target - xy
        self.distance = self.error.norm(dim=1)
        if self.recovery:
            velocity = robot.body_link_lin_vel_w[:,self.wheels,:2].mean(1)
            self.approach_speed = (velocity*self.error).sum(1) / self.distance.clamp_min(1e-6)
        if self.limits:
            start, end = self.limits["fade_start_m"], self.limits["fade_end_m"]
            self.positive_scale = ((end - self.distance) / (end - start)).clamp(0, 1)
        yaw = robot.heading_w
        self.command = local_command(self.error,self.velocity,yaw)
        if self.stationary:
            inside = self.distance <= self.stationary["radius_m"]
            # Brake towards the edge of the stopping zone.
            remaining = (self.distance - self.stationary["radius_m"]).clamp_min(0.)
            self.command[:, 0] *= ((remaining + self.stationary["max_speed_m_s"] / 1.4)
                                   / self.distance.clamp_min(1e-6)).clamp(max=1.)
            if getattr(getattr(self, "stages", None), "adaptive_reach", False) == "return_v4":
                alignment = ((self.error[:, 0] * yaw.cos() + self.error[:, 1] * yaw.sin())
                             / self.distance.clamp_min(1e-6)).clamp(0, 1)
                self.command[:, 0] = reach_speed_profile(self.distance, self.stationary["radius_m"]) * alignment
            self.command = torch.where(inside[:, None], 0., self.command)
            self.phase = torch.where(inside, 3, 1)
        else:
            self.command = torch.where((time<=3)[:,None],0.,self.command)
        return time
