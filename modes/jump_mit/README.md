# Jump MIT

Jump uses the existing spatial actor, a flat floor and a separate geometry
version called `center55-140` with 140 mm thighs and shins. The two hip carriers move from −5 mm to +50 mm in
the base frame. The nominal base origin is 215 mm above the floor.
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
replaces pursuit with posture and jump commands. Use a Jump MIT checkpoint for
full resume. Legacy transfer preserves the first linear layer output at neutral
Z by subtracting 0.2 times its Z column from its bias. The actor has no running
observation normalizer. Its embedding uses LayerNorm.

Episodes last up to 65 simulated seconds. Starting at stage 2, each robot
draws a new Z at 20, 40 and 60 seconds without changing XY. An active jump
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
| 0.2 | Neutral stance at 215 mm |
| 0.5 | Extend to 242 mm |
| Above 0.5 through 1 | Target a 10–100 mm rise of the centre of mass |

These are training targets, not measured capabilities. The controller must
first establish support. A contact remains valid across solver jitter only
while the wheel is within 2 mm of the floor. A jump requires both wheels to
clear that gap for two control ticks and upward motion. The next attempt
requires 0.3 seconds of stable support. The curriculum progresses from stance
to height tracking, low jumps, variable heights and jumping in motion.
Promotion depends on success and may take longer than one experiment.

## Evaluation

The trainer runs 128 seeded first episodes at updates 0, 100, 250, 499 and the final update when reached.
See `evaluations/comparison.md` in the run folder. Each command gets 16 starts
and a five-second horizon. The initial evaluation follows the first PPO update.
To repeat an evaluation, pass the numbered checkpoint to
`python -m steadybot.training.mjlab_pipeline.jump_eval`.
