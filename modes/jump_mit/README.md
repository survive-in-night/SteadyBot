# Jump MIT

Jump uses the existing spatial actor, a flat floor and a separate geometry
version called `center55-140` with 140 mm thighs and shins. The two hip carriers move from −5 mm to +50 mm in
the base frame. The nominal base origin is 200 mm above the floor.
The original robot remains the default for other checkpoints.

## Train

Use an active SteadyBot training environment in PowerShell. Select the
initial Jump checkpoint explicitly to transfer both networks.

```powershell
$env:STEADYBOT_TRANSFORMER_CACHE = 'graph'
$env:STEADYBOT_PHYSICS_PROFILE = 'optimized'
$env:STEADYBOT_LIVE_PORT = '8082'
$source = Get-Item -ErrorAction Stop `
  logs/rsl_rl/steadybot_follow_point_flat_jump_mit/2026-12-16_00-57-26/initial.pt
python -m steadybot.entrypoints.train Mjlab-FollowPoint-Flat-SteadyBot `
  --experiment jump_mit --config modes/jump_mit/training.json `
  --scenario-config modes/jump_mit/scenario.json --initialize-actor $source.FullName `
  --num-envs 16384 --max-iterations 1000 --live-fps 15 --live-viewer viser
```

For the first run, supply the original 53-input Jump MIT `initial.pt`
saved before optimization. The path above identifies the local baseline.
Checkpoints are local artifacts. The migration copies the actor and critic
and inserts twelve zero-weight columns before XYZ. The critic's new
normalization entries start with zero mean and unit scale. PPO starts with
a fresh optimizer. To continue a 65-input run, replace `--initialize-actor`
with `--resume` and supply the numbered checkpoint, keeping the saved
scenario. Older runs use their own scenario snapshots.

## Continuing to 5,000 updates

The current run resumes the first 1,000 updates including the frozen teacher
and optimizer. With the environment variables above, run the following
command to reproduce the continuation from the local checkpoint.

```powershell
$source = Get-Item -ErrorAction Stop `
  logs/rsl_rl/steadybot_follow_point_flat_jump_mit/2026-12-16_07-57-19/model_999.pt
python -m steadybot.entrypoints.train Mjlab-FollowPoint-Flat-SteadyBot `
  --experiment jump_mit --config modes/jump_mit/training.json `
  --scenario-config modes/jump_mit/scenario.json --resume $source.FullName `
  --num-envs 16384 --max-iterations 4000 --live-fps 15 --live-viewer viser
```

The CLI counts additional updates on resume. For another checkpoint N use
4999 minus N. The final file is `model_4999.pt`. The ongoing imitation
schedule reaches zero motor assistance at 1,300 cumulative updates.
Long runs also evaluate every 500 updates starting at 1,500.

## Continuing with imitation

To run the 1,000 additional updates from the selected checkpoint, use the
same environment variables as above and run this from the repository root.

```powershell
$source = Get-Item -ErrorAction Stop `
  logs/rsl_rl/steadybot_follow_point_flat_jump_mit/2026-12-16_02-11-22/model_499.pt
python -m steadybot.entrypoints.train Mjlab-FollowPoint-Flat-SteadyBot `
  --experiment jump_mit --config modes/jump_mit/training.json `
  --scenario-config modes/jump_mit/scenario.json --resume $source.FullName `
  --num-envs 16384 --max-iterations 1000 --live-fps 15 --live-viewer viser
```

The first 100 additional updates use the existing skill stages. Physical
assistance then fades linearly to zero at update 800. The last 200 updates
run without motor assistance. The schedule and frozen teacher are saved
with each checkpoint. The default evaluations for this continuation run
after 100, 250, 500, 800 and 1,000 additional updates. Reports use cumulative
update counts (600 through 1,500). The final checkpoint is `model_1499.pt`.

Tune the three actor loss weights in `jump.imitation` in `scenario.json`.
These losses stay active during autonomous training. Evaluation and ONNX
inference use only the trained actor.

| Weight | Default | Supervision |
|---|---:|---|
| angles | 0.6 | Match hip and knee references for stationary poses and active jump phases. Each group is averaged separately. |
| height | 0.25 | Match a kinematic height estimate from the commanded knees, normalized by 50 mm. The simulation reward still measures actual height. |
| movement | 0.5 | Match the frozen starting actor on moving commands outside jumps to reduce forgetting. |

The teacher has its own recurrent memory. PPO retains the sampled actions
and original log probabilities. Training requires graph or eager world replay.
Scenarios without `jump.imitation` keep the previous stage-only assistance.

## Residual control

The 65-input actor and 107-input critic see six phase indicators, elapsed
phase time capped at one second, two wheel support flags, vertical COM
velocity in m/s and both hip-to-axle lengths in metres. XYZ remains last.
Studio and ONNX run autonomously. The ONNX manifest specifies the feature
order. A deployment controller must supply phase and sensor estimates.

Idle requires stable support. Crouch aims for 151 mm and must reach
160 mm within 400 ms. Thrust has 550 ms to achieve confirmed liftoff.
Flight tucks the legs. Landing absorbs the first contact. Recovery needs
300 ms of stable two-wheel support within 15 mm of neutral height, within
two seconds of touchdown.

The environment blends the reference with the sampled leg commands after
the policy output transform and before motor delay. Wheels and hip roll
remain under policy control. PPO keeps the original samples and log probabilities.
The reference/policy pairs are 100/15, 75/35, 50/60, 25/80 and 0/100 percent.
Commands are bounded and the pair is fixed for each attempt.

### Stationary posture assistance

With `jump.posture_assist` enabled, stationary crouch (Z below 0.2) and
extension (0.2 < Z <= 0.5) use the same five pairs as jumps, with separate
stage counters. The reference follows a smooth 0.6 s height transition.
Assistance fades to zero when returning to 200 mm. Movement and target
exercises receive no posture assistance. The phase controller still handles jumps.

Each posture command locks its stage and has a 25% chance of running without help.
Viser reports scheduled and solo hold rates separately. A stage advances
after two consecutive 480-step windows with at least 128 current-stage
trials each and at least 80% success. The last promotion additionally
requires at least 16 solo trials per window with 80% success. Two windows
below 45% restore one stage of help. At stage five all trials are solo.
Older residual checkpoints retain their jump stage and start both poses at
stage one when resumed with the new scenario. Use the original scenario
snapshot to reproduce the previous jump-only behaviour.

The pose reward adds up to 0.5 per second for sustained holds, penalizes
asymmetric leg angles and abrupt changes in leg commands, and pays an
extra `jump.weights.reach` once for returning after a successful pose.
Viser lists failed hold checks including tilt, motion and wheel support.

Episodes last up to 65 simulated seconds. Each robot starts with an exercise.
Ordinary exercises change at 20, 40 and 60 seconds. Both XY and Z may change.
After crouch or extension, half of the next draws explicitly request neutral.
Target episodes keep their task until success, a fall or timeout.
Drive directions stay fixed in world coordinates as the robot turns.
Drive commands turn inward beyond 23 m on the 56 m square floor. The smaller
floor restored reliable wheel support in the 128-start contact test. An active jump
finishes before the next target takes effect. Manual and evaluation commands
stay under user or evaluator control. PPO uses a fixed learning rate of 3e-6.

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
requires 0.3 seconds of stable support. The curriculum gradually removes jump assistance.
Promotion depends on success and may take longer than one experiment.

## Common preload and variable push-off

For every requested Z above 0.5 the actor sees the same jump cue
(`jump.common_preload_z`, default 0.6) except during thrust. This also covers
the wait for ground contact. The commanded crouch is 151 mm and push-off
requires both wheels supported, upright posture and height at most 160 mm.
XY is unchanged. The critic, reward and viewer retain the requested Z.
All stages sample the full jump range. Old scenarios without these keys
retain their original input and motor behavior.

During grounded thrust, the actor receives the requested Z. The hip and
knee proportional gains are multiplied by
`min_push_gain + (1 - min_push_gain) * (2 * Z - 1)`. The default minimum
is 0.65, giving 72%, 86% and 100% at Z 0.6, 0.8 and 1.0. Motor torque
limits still apply. The actual rise depends on the learned action and
contact dynamics. The upward speed reward saturates at the smaller of
the configured speed cap and the ballistic speed for the requested rise.
Studio and evaluation use the same cue. ONNX clients must apply the cue
and gain schedule described in the export manifest.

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
| 10% | 10% | 10% | 10% | 40% | 0% | 5% | 10% | 5% |

Viser shows the current share of worlds, which varies with episode duration.
Brake and turn commands change every 3–8 seconds. ReachPoint uses a fixed
target 1.5–15 m away and allows 45 s to hold within 0.35 m for 2 s at low
speed and yaw rate. FollowPoint mixes straight travel, bursts, stops and
turns. Success requires finishing inside the radius and spending at least
70% of the episode there. Both use local XY and neutral Z on the flat floor.

A five-second trial tests stand stability,
drive tracking or one continuous second within 15 mm of the height target.
A return trial requires both a completed posture and a successful return.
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
Two consecutive 480-step windows with at least 128 resolved attempts,
75% liftoff and 60% stable landings reduce assistance by one stage.
Two such windows below 35% stable landings restore one stage of help.
From stage two, ten percentage points of jumps include travel. At zero
assistance each qualifying window shifts five points from stationary jumps
to another basic exercise until total jump probability reaches 20%.

Edit `jump.weights` in `scenario.json` to tune rewards. Posture targets ease
over 0.6 s. The jump sequence replaces passive posture credit with bounded
preload and thrust progress, confirmed liftoff and a stable landing.
The height bonus pays only after landing and starts at 20% strength.
Missed attempts and ignored commands count against the landing rate.

## Evaluation

For a fresh imitation run the trainer evaluates the initial actor before
optimization and after 100, 250, 500, 800 and the final update. Checkpoints use zero-based iteration numbers,
so update 100 uses `model_99.pt`. The initial actor is `initial.pt`.
The regular 25-iteration checkpoint schedule is independent.

See `evaluations/comparison.md` in the run folder. Each of eight commands
gets 16 fixed starts and five seconds. Crouch and extension trials continue for another
2.5 seconds to test returning to neutral. The trainer keeps `best_skills.pt`
and its score in `best_skills.json`. The score averages stationary holds,
crouch, extension, return, drive tracking, stable landing, accurate landing
and repeated accurate landing. To repeat an evaluation, pass the numbered
checkpoint to `python -m steadybot.training.mjlab_pipeline.jump_eval`.

A second set of 128 seeded starts tests ReachPoint, FollowPoint, braking
and turning (32 each). See `evaluations/tasks_model_*.json` and the target
table of `comparison.md`. These four success rates also contribute to
the selection of `best_skills.pt`.


Each scheduled evaluation repeats the original 128 fixed starts with
scheduled assistance and with assistance disabled. Compare
`assisted_model_*.json` with `model_*.json` or read the last table in
`comparison.md`. Only autonomous trials count toward checkpoint selection.
The target and maneuver test set runs once since these tasks never use assistance.
