# Spring paws

![The MuJoCo robot standing on two paws and an enlarged paw with and without load](images/spring-paws.png)

## Hardware

The paw base is rigidly attached to the shank in place of the wheel axle. There is no ankle motor. Each paw has three independent hinge joints with torsion springs. One points forward and two point diagonally back at ±120°. Contact with the floor straightens each toe independently.

Edit [paws.json](../config/paws.json) for the hub, post, links, pads, masses, friction, hinge travel, damping and spring stiffness. Lengths are in metres, angles in degrees and masses in kilograms. The post length is calculated to keep all six pads tangent to the floor at the nominal standing height. The forward axis is +X.

| Setting | Initial value |
|---|---:|
| Hub radius | 24 mm |
| Toe hinge to pad centre | 50 mm |
| Pad length × width × thickness | 22 × 18 × 7 mm |
| Hinge height with the pad flat | 11 mm |
| Spring neutral angle | 25° below the hub |
| Hinge travel | 0° to 40° |
| Stiffness | 0.18 N·m/rad |
| Damping | 0.009 N·m·s/rad |

Each toe ends in a rigid box with a flat sole. Floor clearance uses the lowest point of the rotated box. The slip estimate follows the same material point across successive frames to avoid false motion when the lowest edge switches. The spring neutral angle is the zero-torque reference. In the illustrated fixture, gravity pulls the suspended toes slightly farther down. The load test locks the six motor joints and leaves vertical translation free. MuJoCo joint limits are compliant. Small excursions past the stops are possible.

The paw variant limits inward hip roll to 6° and knee flexion to −35° to keep the inner toes clear of each other and the chassis. [robot.json](../config/robot.json) supplies the remaining chassis, leg and drive parameters. The neutral knee target includes a 1.1 N·m preload divided by the nominal position gain. Tune this in the [training profile](../modes/universal_c/paws_training.json) when changing the mass. These values are simulation assumptions.

## Sensor and action contract

Only the body carries an accelerometer and a gyroscope. The policy receives 30 scalar inputs at 50 Hz.

| Offsets | Contents |
|---|---|
| 0–5 | Body IMU, local acceleration then angular velocity |
| 6–23 | Six triples of motor angle, angular velocity and previous normalized command, paired left then right for hip, knee and hip roll |
| 24–26 | Body-frame radar XY and confidence, all zero when unavailable |
| 27–29 | Body-frame XY velocity request and standing height |

Each of eight tokens has a separate input MLP with a 32-unit hidden layer and a 16-unit output. One token encodes the IMU, six encode the motor triples and one combines radar and the command. The recurrent Universal C blocks and velocity prediction head follow. The critic has 12 additional simulation-only channels. Neither toe angles nor contacts enter the actor.

The six actions are ordered hip, knee and roll for the left side, then for the right side. The policy samples Gaussian actions and applies tanh before the delayed MIT position targets. The simulator evaluates torque at 500 Hz with gain variation, current, speed, power, slew and torque limits. The toes move solely through spring, damping, gravity and contact forces.

For a separate eight-motor body-IMU asset use `make_spec(feet=False)` in [paw_model.py](../src/steadybot/training/mjlab_pipeline/paw_model.py). The matching `BodyIMUUniversal` accepts 36 channels. The original wheel tasks retain their 60-channel profiles for checkpoint compatibility.

## Residual PPO

The Walk controller generates a periodic reference from the first two harmonics of a gait fitted in MuJoCo. Between commands of 0.12 and 0.40 m/s, stride frequency increases from 2.308 to 2.373 Hz. Hip and knee amplitudes scale from 0.94 to 1.03 and roll from 1.15 to 1.31. Outside this interval the controller holds the nearest endpoint. Integrating frequency keeps the phase continuous during acceleration. The right leg shifts by half a cycle and mirrors the roll angle. The reference ramps in over 0.35 s and starts over at each reset.

The controller integrates the measured body pitch rate with a 1.42 s decay time and a ±0.25 rad limit. During Walk it multiplies this estimate by 0.45 and adds the result to both normalized knee references. This uses the same noisy gyro sample as the actor. The gait and pitch settings are under `residual` in the training profile.

The actuator command is `clip(a × gait + (1 − a + a × s) × tanh(policy), −1, 1)`. The reference weight is `a`. The initial correction scale `s` starts at 0.30 and increases by 0.65 per m/s above 0.105 m/s, up to 1. As the reference fades, the policy gains the full command range. At zero assistance and during Stand, the controller sends the policy command directly. PPO uses the original policy sample and its log probability. The motor delay, previous-command sensor and reward use the combined command.

The `residual.fade` schedule targets 100% reference weight through iteration 1,525, 80% at 2,025, 70.82% at 2,825 and 0% at 4,500. It interpolates linearly between milestones. The gait, steering and gyro trim fade together. At each update, the trainer checks forward speed against 55% of the requested pace and alternating landings against 2 per second, averaged over regular Walk samples. Missing either threshold pauses the fade. Below 70% of either threshold the trainer restores 0.1 percentage point per update, capped at the original weight. After a pause or a resume from an older schedule, the trainer reduces the weight one scheduled step at a time. Full independence can therefore come later than iteration 4,500.

The trainer reserves `residual.minimal_fraction` (20%, or 3,277 of 16,384 worlds) for practice with the reference capped at `minimal_weight` (10%). These worlds still draw Stand episodes. Their Walk share fluctuates around 20%. The cap follows the regular weight down to zero. Assignments are fixed across resets and distributed across PPO minibatches. Viser reports each group's actual weight, speed and step rate separately.

During Walk, the actor learns to reproduce the full gait from its existing observations. The teacher provides six normalized commands including steering and gyro trim, clipped before mixing in the policy. Each PPO pass compares `tanh(actor mean)` with the stored commands from the same world and step. The extra loss averages the six squared errors per valid Walk sample, weights minimal-assistance samples three times as strongly, then multiplies the batch average over valid Walk samples by 3 and the current regular assistance. Both factors are configurable in `residual.imitation`. Stand, terminal and invalid samples have zero weight. The extra loss fades to zero with regular assistance. It affects gradients only. No inputs, actor parameters or reward terms change.

Checkpoints store the global weight used during the rollout and the weight for the next update. `evaluate_paw_walk.py` reproduces the saved regular group's weight and speed limits. Older checkpoints retain their original uniform assistance. The report lists the effective weights under `assistance_by_speed`. An explicit `--assistance` overrides both group and speed limits for all 128 worlds. Use `--assistance 0.10` for minimal assistance or `--assistance 0` for the standalone policy. The walking count requires survival for 10 s, at least half the commanded forward speed and at least two alternating landings per second over the last nine seconds. The report also includes median progress and mean absolute speed error across survivors.

### Adaptive learning rate

The trainer multiplies the cosine learning rate by a factor between 0.12 and 1, with an absolute floor of 0.0000008. A fresh run starts at 1. Resuming a legacy Walk checkpoint starts at 0.55. Later checkpoints restore `next_lr_scale`. After each update, an incomplete set of PPO passes or mean policy KL above 0.016 reduces the factor by 15–27.75% depending on the distance from the 0.013 target. Completing all four passes below 0.009 increases it by 5%. The per-epoch KL stop remains at 0.020. Viser reports the number of completed epochs, KL stops and both current and next learning rates.

Each Walk episode starts at the origin facing along a straight line sampled uniformly over 360°. The line stays fixed until reset. Set `curriculum.random_course` to false for the original +X course. The simulated navigation controller uses the current heading and signed perpendicular offset to steer back toward the line. It rotates the request into the body frame and preserves its speed. Deployment requires an external course estimate or an equivalent body-frame command. The actor interface stays at 30 inputs.

The gait controller reads the lateral component of that same command. It divides by the requested speed with a floor of 0.1 m/s and smooths the result with an exponential average (`steer_alpha` = 0.10). With `steer_gain` = 0.25, the inside hip and knee swing shortens and the outside swing lengthens by at most 5% each. The correction resets at episode boundaries and during Stand. Viser shows the gold target line, the blue body trace, lateral offset, heading and the two stride corrections.

The reward compares a 0.25 s exponential average of velocity to the requested velocity back toward the line. Heading credit follows the same direction. A capped progress term rewards forward motion along the original line. Stand tracks instantaneous velocity.

Viser shows the original course in gold, the current steering command in green and the actual trail in blue. The `Cross-track` penalty measures instantaneous distance outside a 25 mm corridor on either side. `Line drift` applies an additional cost to persistent deviation. It averages the signed offset with a 0.30 s time constant so left and right steps tend to cancel. The cost uses the smaller of the filtered and current offsets on the same side and drops to zero on re-entry. Both penalties apply only during Walk. The metrics `walk_abs_y_m` and `walk_abs_yaw_deg` measure absolute errors relative to the episode's original line.

Two penalties address different types of oscillation.

- Command oscillation uses the squared second difference of the six combined commands at 50 Hz. It starts on the third sample of each episode.
- Body rocking uses the squared excess of the roll and pitch rate magnitude above 0.55 rad/s during Walk or 0.18 rad/s during Stand. The weight is 0.56 during Walk and 0.12 during Stand. Yaw has a separate reward.

Walk also penalizes forward speed above the request plus 0.01 m/s. The `Overspeed` term uses the same 0.25 s filtered speed along the original line as velocity tracking. For excess `e` beyond the margin, the cost per second is `1.6 × (1 − exp(−(e / 0.06)²))`. The reward multiplies both costs by the control interval. Viser displays the signed filtered speed and both costs per step. The training summary reports mean positive excess before the margin and the fraction of Walk steps above the margin.

To compare policy alone, reference alone and combined control on the same 128 initial states, supply a Walk checkpoint and run `python scripts/evaluate_paw_gait.py <checkpoint>`. The comparison uses the current JSON files and deterministic actions. Survival, displacement and step rate measure different outcomes. A stationary robot can survive the entire episode.

For paired 10 s trials, run `python scripts/evaluate_paw_walk.py <checkpoint> --trace trial.npz --output trial.json`. The native CPU solver uses 64 starts at 0.12 m/s and 64 at 0.22 m/s with deterministic actions. Repeat with `--baseline trial.npz` and a new output file. The script verifies the initial conditions, reports falls across all starts and compares motion on the intersection of survivors. Use `--stiffness` and `--damping` to test spring settings without editing the active configuration.

The paired test uses +X by default for historical comparisons. Add `--random-course` for a separate reproducible set of rotated starts. Reported X, Y and heading then refer to each robot's own course. A fixed-course trace cannot serve as the baseline for rotated starts.

### Paired Walk results before further training

These are 10 s native MuJoCo simulations with the same deterministic policy from `model_825.pt`, body IMU noise and motor variation. The baseline uses the 63 mm toes and controller from `27c6e46`. The update uses 50 mm toes, 0.18 N·m/rad springs, 0.009 N·m·s/rad damping and the course-aware controller. Both completed all 128 starts. The comparison measures the combined effect of the hardware and controller changes before PPO adapts to the new rewards.

| Requested speed | Setup | Mean speed along +X after 1 s | Mean absolute final Y | Mean absolute final heading | RMS roll/pitch rate |
|---|---|---:|---:|---:|---:|
| 0.12 m/s | Baseline | 0.123 m/s | 18.5 cm | 10.3° | 1.19 rad/s |
| 0.12 m/s | Updated | 0.117 m/s | 6.7 cm | 2.5° | 0.93 rad/s |
| 0.22 m/s | Baseline | 0.147 m/s | 23.7 cm | 14.6° | 1.34 rad/s |
| 0.22 m/s | Updated | 0.148 m/s | 13.6 cm | 9.8° | 1.04 rad/s |

These starts were used for tuning. The higher speed target remains unmet, and the faster group still shows a signed mean final offset of +10.6 cm. Test generalization on additional seeds before drawing conclusions about the trained policy.

## Inspect a training world

Viser displays 16 sampled worlds from the full training batch. Use **Prev** and **Next** to cycle through them, or **Walk** and **Stand** to select the next robot doing that task. The ID stays selected when the episode changes, even if the robot receives a different task. All connected tabs share the selection. The label above the body identifies the world, and the blue line traces its path during the current episode. During an optimizer update you can switch between robots in the last frame.

**PPO rewards · selected robot** shows the reward for the combined motion and the episode total. The step graph samples published frames. Episode totals include all control steps between frames. Expand **All reward components** for the individual terms. **Residual PPO · gait and oscillation** shows the actual correction after scaling and clipping, plus the penalties for command oscillation and body rocking. To measure how much the correction improves the gait, use the paired evaluation above.

## Run

From the repository root in the training environment, start a fresh run with the following PowerShell commands.

```powershell
$env:PYTHONPATH = "$PWD\src"
python -u -m steadybot.entrypoints.train_paws --port 8082
```

[Viser](http://localhost:8082) runs in a separate process. The selected robot shows command tracking, paw support, steps and reset reasons. Expand the folders for reward components, toe clearance, slip, requested and delivered torque, velocity prediction, policy corrections and the last 150 training updates. Under **Attention and memory**, enable **Show selected robot** for per-head diagnostics. Only that world gets an attention probe. The 10 s episode limit leaves the longest 10.24 s pooling window masked. During a PPO update the simulation pauses at its last sampled pose. The parent trainer restarts an exited viewer.

The default run starts from random weights with 16,384 robots, 96 steps per rollout, four PPO epochs subject to the KL guard, 256 minibatches, INT8 quantization-aware training and mixed BF16. The cosine learning rate runs from 0.000016 to 0.0000008 over 10,000 updates. The profile uses flat terrain throughout.

| Updates | Task |
|---|---|
| 1–150 | Stand near the start with both paws supporting the body |
| 151–3,500 | Walk forward. The speed cap rises from 0.10 to 0.80 m/s |
| 3,501–10,000 | Walk at varied speeds up to 0.80 m/s |

During Walk, each reset draws a 15% chance of Stand to retain balance. Initially, walking episodes request 50–100% of the current speed cap. From iteration 2,825, `curriculum.slow_walk` reserves 35% of walking starts for 0.12–0.30 m/s and draws the rest from 0.30 m/s to the current cap. Actual sample fractions vary with episode length. Both groups retain the 0.6 m/s² acceleration ramp.

Slow episodes use at most 10% assistance. Between 0.30 and 0.35 m/s the limit rises linearly to the global weight. The selected speed determines the limit throughout acceleration. The minimal-assistance group keeps its own 10% ceiling at every speed. Viser reports the slow subset across both groups. The rewards combine posture, velocity tracking, foot clearance, alternating landings, support, slip, effort and command smoothness.

Runs live in `logs/rsl_rl/steadybot_paws`. Each folder includes the compiled robot, settings, metrics, initial checkpoint, first update and checkpoints every 25 updates. To resume the latest paw run with its optimizer and schedule, start with fresh episodes and the same JSON settings.

```powershell
$checkpoint = Get-ChildItem logs/rsl_rl/steadybot_paws -Recurse -Filter 'model_*.pt' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -u -m steadybot.entrypoints.train_paws --port 8082 --resume $checkpoint.FullName
```

For a short local check without the viewer or GPU, run the following.

```powershell
python -m steadybot.entrypoints.train_paws --device cpu --num-envs 8 --minibatches 2 --steps 16 --iterations 2 --port 0 --output logs/paw_checks/native
python -m pytest -q tests/test_paw_model.py tests/test_body_imu_policy.py tests/test_paw_training.py
python scripts/preview_paws.py
```
