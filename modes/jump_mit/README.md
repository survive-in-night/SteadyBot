# Jump MIT

Jump uses the existing spatial actor, a flat floor and a separate geometry
version called `center55-140` with 140 mm thighs and shins. The two hip carriers move from −5 mm to +50 mm in
the base frame. The nominal base origin is 200 mm above the floor.
The original robot remains the default for other checkpoints.

## Train

Use an active SteadyBot training environment in PowerShell. Select the
compatible MIT actor explicitly when transferring from the original robot.

```powershell
$env:STEADYBOT_TRANSFORMER_CACHE = 'graph'
$env:STEADYBOT_PHYSICS_PROFILE = 'optimized'
$env:STEADYBOT_LIVE_PORT = '8082'
$source = Get-ChildItem logs/rsl_rl/*mit_chain_reach_point_terrain/*/model_2400.pt |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (!$source) { throw 'Missing ReachPoint Terrain MIT checkpoint 2400' }
python -m steadybot.entrypoints.train Mjlab-FollowPoint-Flat-SteadyBot `
  --experiment jump_mit --config modes/jump_mit/training.json `
  --scenario-config modes/jump_mit/scenario.json --initialize-actor $source.FullName `
  --num-envs 16384 --max-iterations 1000 --live-fps 15 --live-viewer viser
```

The registered task provides the spatial robot and PPO settings. The scenario
mixes posture, jumps, driving and goal tracking. Use a Jump MIT checkpoint for
full resume. Legacy transfer preserves the first linear layer output at neutral
Z by subtracting 0.2 times its Z column from its bias. The actor has no running
observation normalizer. Its embedding uses LayerNorm.

Episodes last up to 65 simulated seconds. Each robot starts with an exercise.
Ordinary exercises change at 20, 40 and 60 seconds. Both XY and Z may change.
A crouch has a 50% chance of being followed by a return to neutral.
Target episodes keep their task until success, a fall or timeout.
Drive directions stay fixed in world coordinates as the robot turns.
Drive commands turn inward beyond 23 m on the 56 m square floor. The smaller
floor restored reliable wheel support in the 128-start contact test. An active jump
finishes before the next target takes effect. Manual and evaluation commands
stay under user or evaluator control. PPO uses a fixed learning rate of 2.5e-6.

## Try a checkpoint

```powershell
$model = Get-ChildItem logs/rsl_rl/*flat_jump_mit/*/latest.pt |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m studio --demo --checkpoint $model.FullName
```

Use WASD for planar travel, Up/Down to adjust Z and Home for neutral stance.
The planar norm is bounded by one independently of Z. Hold Z above 0.5
to request repeated jumps. Returning the command to neutral cancels preparation.

| Z | Command |
|---|---|
| 0 | Crouch to 151 mm base height |
| 0.2 | Neutral stance at 200 mm |
| 0.5 | Extend to 242 mm |
| Above 0.5 through 1 | Target a 10–100 mm rise of the centre of mass |

These are training targets, not measured capabilities. The controller must
first establish support. A contact remains valid across solver jitter only
while the wheel is within 2 mm of the floor. A jump requires both wheels to
clear that gap for two control ticks and upward motion. The next attempt
requires 0.3 seconds of stable support. The curriculum progresses from stance
to height tracking, low jumps, variable heights and jumping in motion.
Promotion depends on success and may take longer than one experiment.

## Leg response during a jump

The simulation uses a no-load speed of 50 rad/s for hips and knees.
Wheel and hip-roll limits remain 85 and 12 rad/s. Nominal Kp stays at 12.
Kd drops from 0.4 to 0.25 during push-off and returns to 0.4 on the first
control sample with both wheels clear, or when the push ends. Per-world
gain randomization still applies. These are uncalibrated simulation values.

In `scenario.json`, `jump.weights.push` pays 1.25 per m/s of new peak
upward COM speed up to `jump.push_speed_m_s` (1.4 m/s). Half is reserved
for confirmed liftoff. Without liftoff at most 0.875 is earned before
the missed-attempt penalty of 1.0. Earlier scenarios without these settings
retain their original speed limits, damping and reward cap.

## Skill retention

The initial reset probabilities in `jump.mix.percent` follow this order.

| Stand | Crouch | Extend | Drive | Jump | Moving jump | Brake / turn | ReachPoint | FollowPoint |
|---|---|---|---|---|---|---|---|---|
| 15% | 15% | 15% | 15% | 5% | 0% | 10% | 15% | 10% |

Viser shows the current share of worlds, which varies with episode duration.
Brake and turn commands change every 3–8 seconds. ReachPoint uses a fixed
target 1.5–15 m away and allows 45 s to hold within 0.35 m for 2 s at low
speed and yaw rate. FollowPoint mixes straight travel, bursts, stops and
turns. Success requires finishing inside the radius and spending at least
70% of the episode there. Both use local XY and neutral Z on the flat floor.

A five-second trial tests stand stability,
drive tracking or one continuous second within 15 mm of the height target.
A return trial requires both a completed crouch and a successful return.
Standing, crouching and extending require a continuous second at the requested
height with filtered planar speed at most 0.10 m/s and absolute yaw rate at
most 0.25 rad/s. A surviving robot can still fail this check.

The 0.2 s filters allow small balancing corrections. With zero XY the spin
cost starts above 0.15 rad/s and drift above 0.05 m/s. During travel, turning
toward the requested bearing gets up to 1.3 rad/s additional allowance.
At zero XY and Z up to 0.5, the stand weights in `scenario.json` set spin
and drift costs to 3 each, roll to 15 and pitch to 12. Remaining posture
credit is cubed. For stationary poses, `jump.stand_tilt_deg` gives the full
and zero credit angles (2 and 5 degrees). Between them a smooth curve in
the cosine of total tilt reduces every passive bonus. A hold needs at least
half of the tilt credit and support on both wheels. Tilt penalties remain
active even when posture credit reaches zero. Viser distinguishes raw contact
from support latched across solver flicker and displays the total step reward. Driving requires progress along the command to earn balance credit. The explicit spin penalty pauses in flight.
Viser shows the filtered values and the costs per step. On the first resume
from a checkpoint without these costs the old mastery rates are discarded
because their definition of standing did not include stillness.
The controller checks 480-step windows with at least 16 resolved trials per
required skill. Promotion takes two qualifying windows. Thresholds are 90%
for standing, 80% each for crouching and extending, 85% for returning,
60% for landing and then 60% for landing within the requested height tolerance.

Drive tracking must also reach 60% before promotion. The jump share
increases from 5% to 10%, 15% and 20%. At stage five half of those jumps
include motion. A sustained decline of over ten percentage points pauses
promotion and shifts up to ten points between basic exercises. Each retains
at least 10%. The target task probabilities stay fixed.

Height accuracy combines a 9 mm peak and a wider 30 mm response. Progress
credit starts after the posture transition. Motion rewards use velocity
along the command and vector error. Ignoring a command costs points after
a one-second grace period. Reverse travel incurs an additional cost.

Edit `jump.weights` in `scenario.json` to tune rewards. Posture targets ease
over 0.6 s. The jump sequence replaces passive posture credit with bounded
preload and thrust progress, confirmed liftoff and a stable landing.
The height bonus pays only after landing and starts at 20% strength.
Missed attempts and ignored commands count against the landing rate.

## Evaluation

The trainer evaluates the initial actor before optimization and after 100,
250, 500 and 1000 updates. Checkpoints use zero-based iteration numbers,
so update 100 uses `model_99.pt`. The initial actor is `initial.pt`.
The regular 25-iteration checkpoint schedule is independent.

See `evaluations/comparison.md` in the run folder. Each of eight commands
gets 16 fixed starts and five seconds. Crouch trials continue for another
2.5 seconds to test returning to neutral. The trainer keeps `best_skills.pt`
and its score in `best_skills.json`. The score averages stationary holds,
crouch, extension, return, drive tracking, stable landing, accurate landing
and repeated accurate landing. To repeat an evaluation, pass the numbered
checkpoint to `python -m steadybot.training.mjlab_pipeline.jump_eval`.

A second set of 128 seeded starts tests ReachPoint, FollowPoint, braking
and turning (32 each). See `evaluations/tasks_model_*.json` and the last
table of `comparison.md`. These four success rates also contribute to
the selection of `best_skills.pt`.
