# Universal C 128

Train a new dual-roll controller from scratch in an existing MJLab environment. Run from the repository root in PowerShell.

```powershell
$env:STEADYBOT_TRANSFORMER_CACHE = 'graph'
$env:STEADYBOT_PHYSICS_PROFILE = 'optimized'
$env:STEADYBOT_LIVE_PORT = '8082'
python -m steadybot.entrypoints.train Mjlab-FollowPoint-Flat-SteadyBot `
  --experiment universal_c `
  --config modes/universal_c/training.json `
  --scenario-config modes/universal_c/scenario.json `
  --num-envs 16384 --max-iterations 10000 `
  --live-viewer viser --live-fps 15
```

The registered task hosts the scenario. The JSON files select the robot, curriculum and policy. Open [Viser](http://localhost:8082). For a restart, add `--resume <checkpoint>` and specify the remaining update count. Keep the saved training and scenario files beside each checkpoint. Seven-motor checkpoints use the original mechanics and cannot initialize this controller.

## Actor contract

Each IMU reports local specific force in m/s² followed by angular rate in rad/s. Each drive contributes position in radians, measured angular velocity in rad/s and the previous normalized command after dead-zone compensation. Wheel position wraps at ±π. Home each roll independently at the lower endstop before interpreting encoder angles. The simulation assumes an ideal reference. Use measured lower-stop offsets on hardware.

| Channels, zero based | Token |
|---|---|
| 0–5 | Body IMU |
| 6–14, 15–23 | Left and right upper IMUs with hip drives |
| 24–32, 33–41 | Left and right lower IMUs with knee drives |
| 42–47 | Left and right wheels |
| 48–53 | Left and right roll drives |
| 54–59 | Ground velocity XY, radar confidence, command XYZ |

The radar is a simulated interface. The proposed module still needs hardware validation. No GPS, target distance, contacts, phase, current or true velocity enters the actor. XY is bounded to the unit disk independently of Z. Z values 0, 0.2 and 0.5 request 151, 200 and 242 mm respectively. Above 0.5 a common crouch precedes a variable-height jump.

```mermaid
flowchart TD
    Sensors[60 channels] --> Tokens[8 projections x 16 plus token IDs]
    Tokens --> A[Block 1 spatial]
    A --> B[Block 2 local temporal]
    B --> C[Block 2 shared spatial]
    C --> D[Block 3 temporal multi-scale]
    D --> V[Velocity 128 to 64 to 32 to 3]
    D --> P[Policy 131 to 128 to 128 to 8]
    V -->|detached m/s| P
    P --> M[Six position and two speed commands]
```

Temporal heads use the current sample plus 16 recent states in block 2. Block 3 uses 8 and 16 dense lags, 16 every fourth step and 16 every eighth step. Four learned attention pools cover past steps 1–32, 33–128, 129–256 and 257–512 (10.24 seconds total). Each physical group has a trainable four-channel query shared across scales. Bounded query/key logits weight both keys and values. Incomplete intervals stay masked after reset. The training cache is circular. ONNX takes chronological memory shaped [528,1,64] and a valid length. Initialize both to zero and feed back both outputs at 50 Hz. Reset them on every episode boundary. Outputs are left hip, knee, wheel, roll followed by the same four right drives. The ONNX wrapper returns joint angles in radians and wheel commands in Nm for direct drive or rad/s for legacy velocity profiles. The local MIT loop still runs outside the graph.

### Reading attention in Viser

Select a training world and open **Attention**. Choose **Mean** or **Head 1–4**. **Freeze attention** holds the selected robot and snapshot while you compare heads. Training and the rest of the viewer continue. Older recordings only support the mean.

Spatial rows are queries and columns are sources. Blue indicates a smaller weight, pale cyan is near the uniform 12.5% baseline, and orange indicates a larger weight. Hover for names, precise percentages and row entropy. Rounded percentages may not add up to 100%. The panel averages Shannon entropy across the eight displayed rows. Zero bits means a single source, three bits means a uniform row. In Mean mode the heads are averaged before computing entropy. A diffuse mean can hide selective heads.

Temporal strips average the eight physical tokens. They start at the present and run back in time. Orange bars represent compressed history. The scale above each strip is its vertical maximum. Pass 4 keeps the heads separate because their time grids differ. Maps refresh at up to 5 Hz. Attention weights describe routing inside the network and cannot establish how much an input caused an action.

**Learned Attention Pooling** shows how individual steps form each memory slot before the temporal heads read it. Use **Pooling source** to select a physical group or the mean across all eight. Changing the query head leaves these shared weights unchanged. Each complete interval sums to 100%. The 32 bars show total weight in consecutive bins (20, 60, 80 or 160 ms per bar). Orange is at or above the uniform baseline and blue is below it. Hover for the time range and weight. Peak and entropy use individual 20 ms samples. Incomplete intervals show collection progress.

### Export and wheel tuning

```powershell
python -m steadybot.entrypoints.export_policy Mjlab-FollowPoint-Flat-SteadyBot `
  $checkpoint logs/universal.onnx --include-velocity
```

Set `$checkpoint` to a Universal C checkpoint. Export tests three CPU sequences against ONNX Runtime. This does not certify hardware precision or latency. The debug output includes the estimated body velocity in m/s.

The original Stand profile limits wheel commands to ±18 rad/s with Kp = 0. A simulated unloaded step from 0 to 18 rad/s and back with a fixed chassis gave the following indicative responses. The loop included the nominal drive lag, torque slew, sag, speed envelope and friction. The step is a diagnostic of wheel tracking and does not model ground contact.

| Kd | Peak rad/s | Speed at 0.5 s | Minimum during braking |
|---:|---:|---:|---:|
| 0.08 | 17.77 | 15.32 | −2.22 |
| 0.16 | 20.92 | 16.56 | −3.85 |
| 0.20 | 21.77 | 16.83 | −4.45 |
| 0.24 | 22.43 | 17.02 | −4.71 |
| 0.28 | 22.94 | 17.15 | −5.05 |
| 0.32 | 23.20 | 17.25 | −5.41 |
| 0.40 | 23.75 | 17.40 | −5.61 |

The original Stand profile uses Kd 0.24. In a separate 120 ms MuJoCo replay from 128 leaning states with fixed setpoints, mean absolute wheel speed error fell from 0.66 rad/s at 0.16 to 0.57 at 0.20 and 0.51 at 0.24. Higher gains improved short-term tracking but increased braking overshoot. This test does not measure learned balance. This limit applies to the command. Actual wheel speed may overshoot. Retune on the measured drive before deployment.

### Standing recovery

Tune `jump.universal.recovery` in the scenario. On stand trials, passive credit tapers from 2° to 18° while the original mastery thresholds and tilt costs stay in force. A supported catch can reduce the drift penalty by up to 80%. The controller receives no scripted wheel commands.

The signed recovery reward measures decreases in absolute pitch sine and absolute pitch rate. A quarter of positive progress requires common wheel torque toward the predicted lean and a slowing pitch rate. Deterioration counts in full. Falls, resets and task changes cannot earn a recovery bonus. Viser includes the term in Balance.

## Flat ReachPoint after balance

Use `--scenario-config modes/universal_c/reach_flat.json --config modes/universal_c/reach_flat_training.json` with the balance checkpoint. All worlds train ReachPoint on flat ground without pushes or slippery patches. The wheel velocity controller uses Kd 0.35 and PPO uses a fixed learning rate of 0.000005.

| Level | Start distance | Bearing relative to initial heading |
|---|---|---|
| 1 | 1–3 m | ±15° |
| 2 | 1–5 m | ±60° |
| 3 | 1–8 m | ±120° |
| 4 | 1.5–15 m | Full circle (±180°) |

The current profile sets `reach_course.min_level` to 4, including on resume from an earlier level. Set it to 1 for the full progression from balance. Level 4 samples the bearing uniformly across a full circle relative to the robot's initial heading. Every direction is equally likely. The distance is sampled independently and uniformly from 1.5 to 15 m. Steering and turn credit use the shortest signed angle. The speed matching weight is 3.25 and the speed bonus remains disabled within 0.7 m.

The target stays fixed until a stable two-second hold within 0.25 m at up to 0.20 m/s XY speed and 0.40 rad/s absolute yaw rate, a fall or the 45-second timeout. Every 480 control steps the trainer checks for at least 128 completed attempts at the current level. Two consecutive qualifying windows with at least 50% success advance the course for new starts. Active attempts keep their targets and do not count toward the next level.

Each new best approach earns up to three points per metre. Improving the best absolute bearing earns up to 0.8 points per radian outside 0.7 m. The speed bonus scales with the moving average of the fraction of attempts that close at least 30% of the initial gap to the zone without falling. Viser shows this average and the most recent qualifying hold rate. Checkpoints retain the level, streak and moving average.

### ReachPoint hold reward

Inside the radius, occupancy still earns 0.03 points/s even if the robot is moving. Once all timer conditions pass, the hold reward adds 2 to 4 points/s. The extra 2 points/s scale with the mean normalized margin for distance, XY speed, absolute yaw rate, vertical speed and upright alignment. Both wheels must maintain stable support for 0.3 s.

In flat and mountain ReachPoint and the ReachPoint episodes of Jump Mix,
`jump.universal.reach_hold.grace_s` allows 0.10 s of cumulative violations
per hold (five samples at 50 Hz). A brief speed, yaw, tilt or support
violation pauses both progress and hold credit. Stable contact must qualify
again after a support, vertical speed or tilt violation. That requalification
time does not consume the budget while all instantaneous checks pass.
The sixth bad sample breaks the hold. Exiting the radius or falling breaks
it immediately. Zero or omitted grace restores the original strict timer.

Breaking a running hold costs 0.10 points plus 1.5 points per second lost, once per interruption. Crossing the radius also incurs the existing exit penalty. Falls use the terminal penalty alone. A completed hold or an episode reset incurs no interruption cost. FollowPoint has no hold reward or timer penalty.

## Leg clearance and track width

The Universal C scenarios select `jump.universal.geometry = "planar_v4"`.
The visible and collision boxes both measure 220 × 180 × 180 mm.
Measured from the sagittal plane, the hip, lower link and wheel center
are at 124, 124 and 162 mm respectively. Terrain fitting uses a 324 mm track.
Select `"planar_v3"` to replay the previous 326 mm track.
Both 140 mm links share one plane. The original 38 mm wheel offset,
actuator gains and component masses are unchanged. The hip shafts
are visual connectors with no separate inertia or collision shapes.
Minimum thigh clearance at 10° inward roll is about 0.855 mm. The adjacent
thigh and shin capsules share a knee and are excluded from mutual contact.
Their overlap increases in deep flexion, so check the physical joint in CAD.

Run `python -m pytest tests/test_offset_geometry.py` to check the swept
clearances and scan the assembled robot at one-degree intervals.
The test covers self-contact within nominal joint limits, excluding the
ground. It does not model manufacturing tolerances or flex under load.
For older checkpoints use the original saved scenario without the geometry
field, or select `"legacy"` for the 264 mm track. Select `"offset_v2"` for
the 424 mm track with staggered links.

### Knee extension

The Universal C profiles set `jump.universal.knee_max_deg` to 100. The
knee command spans −62° to +100° around the 80° reference, giving an
included angle of 18° to 180°. A straight leg spans 280 mm between hip
and wheel axes. Hip travel remains −20° to +30° relative to the 50°
reference, so a straight leg still points at least 30° from vertical.
Stance heights and the crouch limit are unchanged. The endpoint is a
kinematic limit. The policy and available motor torque determine how far
the joint actually extends under load.

Old scenarios without this field retain the +26° knee limit. Use the
matching scenario and checkpoint for training or playback. Exported knee
commands are in radians and the manifest reports the limits in degrees.

## Mountain ReachPoint and mixed jumps

The terrain run starts with 150 Stand updates on the flat center, with XYZ (0, 0, 0.2) and no pushes. Remaining Stand episodes end on the first step of update 150. ReachPoint starts on the flat central plateau with forward targets at indices 150–499 and all bearings at 500–749. From index 750 new episodes use the whole map, with 25% dedicated uphill starts. The pitch guard predicts falls in either direction. Ground movement rewards bringing the center of mass back over the axle, with extra credit for corrective wheel acceleration during supported recovery. The first 3,500 updates include Stand. Jump Mix begins at index 3500.

Run `python -m steadybot.entrypoints.universal_queue` from the repository root in the training environment with `psutil` installed. Keep the parent process running for both stages. It logs to `logs/universal_queue_*/`, checks the final ReachPoint checkpoint before releasing Viser on port 8082, then resumes Jump Mix on the same port. Both stages use 16,384 robots.

Mountain ReachPoint and Jump Mix use direct wheel torque. Slots 2 and 6 request up to +/-4.8 Nm per wheel after action shaping. Wheel speed feedback control, integral control and wheel guidance are disabled. The six leg joints retain MIT position control. Wheel response time is 15 ms and torque slew is 100 Nm/s. The motor speed envelope, battery sag, current limit, friction and backlash still apply. Legacy velocity checkpoints require their matching profiles. Except during Get Up, both scenarios reset on the first detected chassis contact or corner penetration, without a dwell timer.

For the whole-map experiment start from random weights with `--scenario-config modes/universal_c/reach_terrain.json` and `--config modes/universal_c/terrain_training.json`. Omit both transfer flags. With zero-based numbering use 3,500 updates through checkpoint 3499, then resume Jump Mix for 6,500 more. Cosine decay runs from 8e-6 to 1.6e-6 over indices 0–3499 and from 5e-6 to 8e-7 over 3600–9999. The latter starts at the first update of the get-up curriculum. Earlier Jump Mix starts hold 5e-6 until that index. Later resumes keep the same cosine phase. The scenario sets the absolute start index, duration and floor. The training overlay sets the initial rate. Mountain ReachPoint uses a 0.35 m hold radius. Flat ReachPoint retains 0.25 m. Both require two seconds at up to 0.20 m/s XY speed and 0.40 rad/s absolute yaw rate.

Mountain ReachPoint and Jump Mix use a speed matching weight of 6 on level
ground. It rises linearly to 8 at a 30% uphill grade in the commanded direction.
The existing mastery multiplier still applies. Speed and climbing bonuses stop
within 0.7 m of a target. Flat ReachPoint retains 3.25.

The two terrain profiles blend 70% linear tracking quality with 30% of
the original speed curve. On a climb the acceptable speed band widens
downwards by up to 40%. Passive balance credit during travel gradually
drops by up to half as the approach success metric rises.

Between the ReachPoint radius and 0.7 m, controlled progress earns up to
1.2 points/s for new ground. Near-stationary stalls incur a penalty after
one second. Holding adds up to 1.2 points/s above the standard 2 to 4
points/s only while setting a new best continuous hold in this episode.
The evaluation uses the completed update count before resetting the
seeded worlds, switching to full-circle starts at 500 updates. Compare
only reports with matching start conditions.

The climb bonus uses new ground elevation records during supported progress.
Extending the legs does not increase ground elevation. While driving within
60 degrees of the command and turning slower than 0.6 rad/s, each supported
wheel has 0.30 s of tolerance for excess rolling speed above 0.18 m/s.
Absolute along-command speed below 0.05 m/s for over one second increases the
stall cost. Retreat at 0.05 m/s or faster on an uphill command gets an extra
cost after 0.25 s of continuous rollback. It ramps over 0.5 s to at most 4
per second, scaled by grade and reverse speed, reaching full speed weight at
0.3 m/s. The original reverse tracking term still applies. The larger of
tracking plus rollback and the traction costs wins. Rollback remains active through the ReachPoint braking ring until entry.
The speed bonus still stops at 0.7 m. New uphill progress earns up to 4.5
per metre of elevation plus up to 1.5 for delivered torque compensating
gravity on two supported wheels. The extra credit saturates at the estimated
load per wheel (half the robot weight times wheel radius times sine of
the forward slope angle, with a 0.02 Nm denominator floor). Tune these
thresholds in `jump.universal.terrain_drive`.

Run `python -m steadybot.training.mjlab_pipeline.hill_eval model.pt report.json`
with a mountain checkpoint next to its saved training and scenario files.
The four groups of 32 face targets 2 m away. Compare reports only when the
start hashes match. The current slow-motion metrics exclude rollback. Earlier
reports included reverse travel in slow-motion metrics. The slip estimate includes suspension motion.

### Wheel PI controller

The policy still sends wheel speed setpoints. Each wheel requests
`Kd * gain_scale * (desired - measured) + integral_nm` at each physics tick.
The next integral adds `Ki * (desired - measured) * dt` while the wheel has
support. The controller clears it at zero command, reversal, lost contact
and episode reset. Contact comes from the most recent control frame.
The integral freezes while crossing backlash or pushing further into
saturation, and stays within the dynamic torque limit. Missing Ki defaults
to zero. Exported wheel metadata carries the gains for the external controller.

On torque reversal the simulated wheel motor takes up slack at a minimum
of 0.5 rad/s under power, even at zero output speed. This is a simulation
assumption pending calibration. A 0.002 rad gap clears within 4 ms of
continuous drive. Non-wheel joints retain their original dynamics.

To compare Ki 0, 1, 3 and 5, run
`python -m steadybot.training.mjlab_pipeline.hill_eval model.pt report.json --ki`.
All four controllers use the corrected backlash model. Each gets the same
128 starts and the same policy. The trial verifies the initial states,
sensor observations, targets, push schedules and randomized hardware.

[Checkpoint 450 results](pi450.json) with Kd 1.1 and corrected backlash
in every group, including the proportional baseline. Counts cover 128 trials.

| Ki | Advanced 1.4 m | Held for 2 s | Falls |
|---:|---:|---:|---:|
| 0 | 28 | 8 | 63 |
| 1 | 26 | 10 | 60 |
| 3 | 27 | 6 | 61 |
| 5 | 24 | 9 | 60 |

Ki 1 achieved the most holds and tied for fewest falls. No controller
advanced 1.4 m on any of the 32 uphill starts. The subsequent run began
with Ki 5 and Kd 1.1 and changed wheel settings after checkpoint 200.

### Wheel response sweep

Run `python -m steadybot.training.mjlab_pipeline.hill_eval model_200.pt report.json --drive`
with the original checkpoint configuration. [All 27 trials](drive200.csv)
use seed 742 and identical starts within each terrain group. Rollback is the
fraction of active frames moving away at 0.05 m/s or faster. No controller
reached the zone. Prioritizing the 32 uphill starts, Kd 0.75 at 100 Nm/s and
15 ms had the least rollback (65.0% versus 72.7%) and highest mean peak
advance (5.1 versus 3.9 cm). Across all 128 starts, mean survival dropped
from 2.06 to 1.90 s. These results measure the immediate controller change.
Re-evaluate after training with the new reward.

Use `python -m steadybot.entrypoints.universal_queue --resume path/to/model_200.pt`
to retain the original total budget. Viser reports each wheel's proportional,
integral, requested and delivered torque at the last physics tick, plus
timers for stopping, uphill rollback and slip.

For a separate checkpoint-based comparison with the current gains, run
`python -m steadybot.entrypoints.hill_queue path/to/model_450.pt docs/hills_1600.json`
with the previous run's `hill_eval` report. The queue accepts mountain
checkpoints 350 through 1599. It releases the GPU and
viewer at checkpoint 1600 for a repeat trial. Matching starts produce
`logs/hills450_*/comparison.json` for this example. Training continues through checkpoint
3499, followed by Jump Mix through 9999, even if the comparison fails.

The [original checkpoint 1600 results](hills_1600.json) use 28 rad/s,
Kd 0.95 and a 3.2 Nm cap at evaluation. On uphill trials, 11/32 advanced
1.4 m and 3/32 held the target for two seconds. During slow or reversing
steps outside 0.7 m, mean absolute wheel commands were 1.12 rad/s and
mean delivered torque was 0.17 Nm. Only 0.20% of those wheel samples hit
the dynamic torque limit. The earlier resumed run switched to Kd 1.1 after
checkpoint 425 and enabled Ki 1 after checkpoint 450. The comparison reflects changes
in both rewards and wheel settings.

### Whole-map resets

The 256 m heightfield has a 1 m edge margin. ReachPoint samples 75% of
starts uniformly across this square. The other 25% use a seeded bank of
verified 2.5 m routes directly ahead. After a gentle 0.4 m approach they
rise at least 0.4 m over 1.1 m and continue climbing over both remaining
0.5 m segments. The bank is built once on the compiled heightfield.
Adjust `jump.universal.map_spawn.uphill_fraction` in the terrain profile.
A target offset pointing beyond the margin reflects on the affected axis,
preserving the 1.5–15 m distance. Moving targets bounce at the boundary.

Each wheel samples the terrain under its cylindrical tread. The reset solves
hip and knee angles independently while keeping the body level. On steep
cross-slopes the reset can change the heading to reduce lateral height
difference. The goal retains its world direction. The matched wheel benchmark
keeps the original start pools for comparisons with earlier checkpoints.

### Slope alignment

Mountain ReachPoint and Jump Mix use four height samples 0.15 m from the wheel midpoint to estimate the local ground plane. Gravity defines the horizontal reference for roll, pitch, hold checks and falls on every surface. The slope only scales the additional penalty for tilting away from horizontal. The actor receives no additional terrain inputs.

The extra penalty in the level reward has a 3° deadband and reaches full weight on slopes of 10° or more. At full weight its rate is `min(3, 24 × max(0, cos(3°) − cos(body tilt from horizontal)))` points per second. It is disabled on flat ground, during jump commands and without wheel support. Tune `jump.universal.slope_alignment` in each profile. Viser shows slope, body tilt from horizontal and the extra penalty per control step.

### Forward pitch during ground tasks

Mountain ReachPoint and Jump Mix use `jump.universal.forward_pitch` to discourage
accelerating into a fall. The extra cost starts above 3° nose-down from horizontal.
The risk estimate blends in up to 0.1 s of increasing pitch, using the derivative
of body-frame gravity. Recovering robots pay only for their current lean.
At full risk (16° or earlier during a growing lean), the extra cost reaches
5.625 points/s and the positive drive and approach terms fade to zero.
Jump commands and flight are exempt. Viser displays signed pitch, remaining
motion credit and the added cost, already included in the pitch penalty.

Both terrain profiles weight squared longitudinal tilt by 9 for standing
and 1.5 for moving commands. Mountain ReachPoint and stationary-target trials in Jump Mix award up to
3.25 points per radian of new best alignment outside 0.7 m. Turning away
beyond a 5° deadband costs up to 1 point per radian. Both signals require
matching yaw and bearing changes and cap the credited rate at 1.3 rad/s.
While yaw toward the goal exceeds 0.05 rad/s and absolute bearing improves,
the no-progress and stall costs fade linearly from full at 15° to zero at
45°. Reverse travel, circling, wheel slip and excess spin retain their costs.
Viser shows the per-step turn bonus, turn-away penalty and no-progress weight.

### Mixed stage

For the next stage, resume the mountain checkpoint with `--scenario-config modes/universal_c/jump_mix.json --config modes/universal_c/jump_mix_training.json`. FollowPoint is part of this mix. Half the starts use the flat center. The rest sample the whole map, including the center. ReachPoint uses the matching surface radius. FollowPoint retains 0.25 m on both surfaces.

| Task | Starts |
|---|---:|
| Stationary jump | 35% |
| Moving jump | 15% |
| Get Up | 8.5% |
| Crouch | 6.225% |
| ReachPoint | 7.2625% |
| FollowPoint | 7.2625% |
| Stand, extend, drive, maneuver | 5.1875% each |

With reserve_jump_worlds enabled, 5,734 of 16,384 worlds practice stationary jumps and 2,458 practice moving jumps. A fall ends the episode and clears its history, then the same world starts another jump. Command resampling preserves each jump category. With reserve_get_up_worlds enabled, another 1,392 worlds always practice Get Up. The optional `get_up.world_fraction` sets this quota independently of the jump cohort. The other 6,800 draw from the remaining seven tasks. Robots start face up or face down on flat ground with Z = 0.2 and have 10 seconds to stand. Success requires one continuous second of stable wheel support at 200 ± 15 mm. Every 100 iterations the solo jump probe also runs 128 supine and 128 prone trials without guidance. The supine and prone sections in evaluations/jump_<iteration>.json report successes and mean completion time among successes. These results control a separate Get Up schedule. With two consecutive probes at or above 77/128 successes on **each** side, the maximum residual blend and imitation weight drop by 20 percentage points from an initial 80%, down to zero. A quarter of attempts are sampled without guidance.

Get Up adds a squared directional penalty per hip to the angle imitation loss. The default Jump Mix coefficient is 2.0 (`get_up.hip_direction_loss`). It penalizes reversing or failing to initiate the sweep, then vanishes at 25% of the reference magnitude beyond the motor dead band. The ordinary angle loss still tracks the full target. Both terms use the same assistance schedule and exclude solo trials.

The four Get Up stages have separate residual and loss multipliers in `jump.universal.get_up.phases`. Each pair sets the fraction of the current gate and the weight of the stage mean. At the initial 80% gate the blends are 72%, 80%, 80% and 76%. A supine start includes a roll onto the front before the shared sweep.

| Stage | Controller reference |
|---|---|
| Lower | Position hips and knees to bring the wheels down |
| Support | Fold the knees and apply wheel torque with ground contact |
| Lift | Extend both legs toward neutral and continue driving |
| Balance | Catch the pitch with wheel feedback and damp forward velocity |

The four stage losses are averaged separately over assisted samples before combining them. The teacher controls hips, knees, rolls and wheels. The actor input is unchanged. For a controller-only test run `python -m steadybot.training.mjlab_pipeline.jump_eval PATH_TO_CHECKPOINT --get-up-teacher report.json` from the repository root. This uses the current Jump Mix scenario and the checkpoint directory's training overlay, with no neural network. It measures the first 10-second attempt for 128 starts per side. These results never update the solo gate.

Only Get Up expands hip travel to ±135°. The back reference extends the knees further to clear the knee pivot. The controller limits changes in hip and knee position targets to 200°/s and suppresses unloaded wheel torque while lying down. These limits also apply in solo probes. Starts use the lowest point of the knees, wheels and chassis with 2 mm clearance. Get Up uses an analytic plane at the same elevation and friction as the flat pad. This avoids false box penetration against heightfield triangles. All other tasks retain the heightfield. Recovery has no height or upward-speed reset. The controller rewards new progress toward lowering both wheels and getting upright.

Target episodes retain their task until reset. The assistance decay starts at the first mixed update and resumes from mixed checkpoints. Switch profiles explicitly at a checkpoint. The older `jump_follow.json` remains available for reproducing prior runs.

## Training and evaluation

The single 10,000-update budget covers both stages. During balance training, every 480 simulation steps an isolated simulator tests the current mean policy on 128 seeded flat starts (seed 742, Z = 0.2). Sensor noise stays enabled. No exploratory action samples or assistance are used. A pass requires surviving five seconds and holding the full pose for one uninterrupted second. Three consecutive checks with at least 109 passes each open the mixed curriculum. A failed evaluation process breaks the streak and leaves the training process running.

Viser separates **Stand eval** from **PPO rollout**. The rollout rate includes exploratory actions and never gates progression. After unlock, the flat check runs every 2,400 steps to detect regression below 70%. The regular nine-task evaluation uses mixed terrain and remains independent. Results for each flat check are stored in `evaluations/stand_<update>.json`.


Each update collects 96 steps per world. PPO runs up to four epochs with the existing KL guard. The actor starts with a 0.1 gain on its last linear layer and zero output bias. This limits initial changes in the action distribution when a quantized weight crosses a rounding boundary. Exploration uses the configured Gaussian noise. Rollout and replay share integer-valued forward products and FP16 keys and values on CUDA. BF16 surrogate gradients train the quantized layers.

The optimizer follows a cosine schedule from 1e-5 to 3e-6 over 10,000 updates. The independent critic receives simulator data. Velocity targets are aligned before the action. The auxiliary loss updates the encoder even though the actor uses detached predictions.

Only flat standing is sampled until three consecutive 480-step windows reach 85% success. A five-second trial must survive and hold the pose continuously for at least one second. A 200-update ramp introduces the remaining skills. Below 70% standing success the full mixture allocates 30% to standing. Kinematic guidance applies only to crouch, extension and jumps. The assistance and imitation schedule ends 2,000 updates after unlocking. Evaluation disables guidance throughout.

Use `evaluations/universal_<updates>.json` for first-trial metrics on 128 seeded starts per task. The initial evaluation runs before the first PPO update. Further evaluations run at 100, 250 and every 500 updates. Checkpoint filenames use zero-based iteration indices. Training parameters, motor gains, noise and terrain settings are experimental and require calibration before physical use.

## Optional CUDA acceleration

Set `$env:STEADYBOT_UC_FUSED = '1'` before launching training to enable Universal C Triton kernels. Leave it unset or set it to `'0'` for the reference implementation. The fast path was tested on an RTX 5070 Ti with PyTorch 2.10.0+cu130 and Triton 3.6.0. CPU execution and ONNX export use standard PyTorch operations.

The kernels gather local and multi-scale keys and values directly from history, apply relative RoPE, and combine attention gradients in FP32. The baseline Triton path keeps the original softmax and attention matrix products. RMSNorm retains the 16-channel reduction order. Only packed INT8 QKV weights are padded to 32 rows. The model still outputs 24 channels and uses the same checkpoints. BF16 linear gradients no longer need a redundant surrogate forward product.

To check a trusted checkpoint on an idle GPU, run the following from the repository root in an environment with the test dependencies.

```powershell
python tests/benchmark_universal_cuda.py path/to/model_1875.pt
```

The benchmark times CUDA graphs for actor replay with a synthetic loss and rolling inference. It checks exact actions across resets and ring wraparound and compares gradient vectors. Floating-point reduction order can change gradients slightly. Use the training log for full PPO and end-to-end timings, comparing iterations with the same optimizer step count.


### Spatial and temporal pass fusion

Set both `STEADYBOT_UC_FUSED=1` and `STEADYBOT_UC_ST=1` before constructing the actor.
The three transitions between spatial and temporal passes each combine the residual
addition, optional pass embedding and next RMSNorm in one Triton launch. The four
ordered passes and shared middle block remain intact. Spatial scores retain their
PyTorch matrix product and fuse scaling with softmax. Packed temporal queries fuse
the FP32 dot product, scaling, causal mask and softmax. Value products still use
PyTorch. Attention maps remain available to Viser.

The reductions target the FP32 behavior of the RTX 5070 Ti setup above. Check
parity after changing GPU, CUDA or PyTorch versions. Set `STEADYBOT_UC_ST=0`
to switch back to the original Triton kernels without converting checkpoints.

```powershell
python tests/benchmark_universal_cuda.py path/to/model_2100.pt --st
```

### Moving balance and wheel trials

Mountain ReachPoint and grounded Jump Mix driving use
`jump.universal.moving_recovery`. Risk combines pitch beyond the deadband
with up to 100 ms of predicted outward motion. The signed change rewards
reductions only with support from both wheels. Corrective torque earns full
credit, other improvements earn partial credit and rising risk costs the
full amount. A closed rocking cycle cannot produce a net bonus.

Ten percent of episodes schedule a forward pitch disturbance between 2 and
10 seconds. The 120 ms pulse peaks at 0.45 Nm and is suppressed during jumps,
stationary commands, target braking within 0.7 m and evaluation. Viser shows
command use relative to the speed limit, torque saturation, support,
pitch rate, predicted risk angle and the recovery reward per step.

Run the matched evaluation from the repository root with a mountain checkpoint.

```powershell
python -m steadybot.training.mjlab_pipeline.wheel_eval $checkpoint wheels.json 18 24 28
```

Seed 742 fixes 32 flat and 96 mountain starts. Each trial ends at its first
reset or 45 seconds. The report hashes poses, velocities and goals. Recovery
time measures excursions above 12 degrees forward until pitch drops below
5 degrees with both wheels supported. Rolling mismatch estimates slip from
wheel-center displacement and encoder speed. It also includes suspension and
sampling effects. ONNX outputs at indices 2 and 6 are already scaled in rad/s.
Do not multiply by the wheel command limit a second time.

To repeat a single matched comparison at a scheduled checkpoint, set
`STEADYBOT_WHEEL_CHECKPOINT` to its iteration and `STEADYBOT_WHEEL_BASELINE`
to a single-limit report for the same speed. The probe runs in a separate
process between updates and writes its results under `evaluations/`.

#### Matched sweep at model 2675

The frozen policy was evaluated before retraining with moving recovery.
All three runs used Kd 0.45, the same checkpoint and the same SHA-256 digest
of initial poses, velocities and targets
(`497f28d80c39f2115bbb40159c75bbb66e437df3fec706229eaeb2975996a356`).

| Limit (rad/s) | Falls / 128 | Holds / 128 | Mean peak pitch | Max pitch | Recovery time (count) | XY speed | Torque saturation | Rolling mismatch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 18 | 58 | 62 | 23.71° | 55.53° | 1.98 s (22) | 0.412 m/s | 0.26% | 0.023 m/s |
| 24 | 51 | 66 | 19.63° | 56.00° | 2.82 s (21) | 0.393 m/s | 0.62% | 0.030 m/s |
| 28 | 52 | 63 | 17.61° | 56.15° | 1.85 s (40) | 0.381 m/s | 1.09% | 0.038 m/s |

All falls occurred among the 96 mountain starts. The 24 rad/s limit minimized
falls while preserving the baseline hold rate within two percentage points.
The one-fall margin over 28 rad/s is small. Recovery means only cover completed
recoveries and can include multiple events per trial. These data describe the
simulated command range for this policy and do not establish a hardware rating.

### Total tilt and step rewards

Mountain ReachPoint and Jump Mix measure the tilt of the body up axis from
world vertical, independent of heading and ground slope. The piecewise linear
`jump.universal.tilt_credit` curve limits positive ground rewards to 100% up
to 3°, 80% at 5°, 40% at 8°, 15% at 10° and zero from 12°. Travel and
approach use the lower of this fraction and the predictive forward-pitch
fraction. Entry, turning, proximity, positive braking and holding bonuses also
respect total tilt. Exit, lost hold, retreat and fall costs keep their weights.

At the cutoff, a grounded step has a negative subtotal before recovery.
Positive recovery requires both wheels supported and decreasing total tilt.
Jump commands and active jump phases are exempt. Viser shows the signed
step reward, its subtotal before recovery, and the episode total separately.
The charts continue to show accumulated reward per group.

### Body height during travel

Terrain ReachPoint and Jump Mix track the 200 mm stance during ordinary
driving. With `drive_balance_floor` set to 0.5, half of the upright balance
and height signal is available on two wheels even before the policy matches
the commanded speed. Tilt gates still apply. Grounded height error incurs
a separate cost. During driving the balance weight is 2 and the height weight
is 1. The height reward and error cost taper to 20% as the largest ground
height difference between the centre and a probe 15 cm away reaches 4 cm.
Jump commands, posture exercises and flight retain their own criteria.
Flat ReachPoint keeps the posture-only setting.

### Matched MIT controller trials

Run the sweep on the original ReachPoint Terrain checkpoint with a 24 rad/s
wheel command limit. The benchmark varies wheel Kd, the hip/knee gain pair,
roll Kp and torque slew. Roll Kd stays at 0.25.

```powershell
python -m steadybot.training.mjlab_pipeline.mit_eval $checkpoint mit.json
```

[All 81 combinations on model 2700](mit_2700.csv) use seed 742 and the same
128 first episodes per controller. The first 32 starts are flat and the other
96 mountainous. Each group shares the same initial physical state, target,
hardware randomization and sensor noise sequence. The policy runs without
assistance. The outcomes column lists holds (H), falls (F) and other endings
(-) in start order. Pitch is the mean of per-episode peak forward angles in
degrees before termination. Speed is in m/s and wheel MAE in rad/s. Limit
columns measure the fraction of drive samples exceeding available torque.
Missing support counts steps with at least one wheel unsupported.

Keep controllers within two percentage points of the baseline hold rate or
better. Minimize falls, breaking ties by more holds, lower mean peak pitch,
then less wheel torque saturation. This is a simulation tuning set. Validate
on independent routes before drawing conclusions about generalization.

| Wheel Kd | Roll Kp | Slew (Nm/s) | Holds / 128 | Falls / 128 | Mean peak pitch |
|---:|---:|---:|---:|---:|---:|
| 0.45 | 8 | 20 | 64 | 48 | 18.67° |
| 0.65 | 8 | 20 | 63 | 49 | 18.25° |
| 0.45 | 12 | 30 | 67 | 44 | 17.14° |
| 0.45 | 12 | 40 | 71 | 48 | 18.00° |
| **0.65** | **12** | **40** | **70** | **44** | **18.21°** |

These rows retain hip and knee Kp 12 and Kd 0.4. The selected combination
improved mountain holds from 34 to 38 out of 96. Six previous falls were
avoided and two new falls occurred. Wheel torque saturation increased from
0.41% to 0.78%. The sweep tested ground driving only.

For the first full resume across different leg gains, set
`$env:STEADYBOT_RETUNE_MIT = "1"` in the launching PowerShell session.
Universal C still checks the saved motor constants, supply, morphology
and observation layout. Ordinary resumes keep strict gain matching.

Mountain ReachPoint and Jump Mix use an experimental effective wheel torque
constant of 0.45 Nm/A and an independent output cap of 4.8 Nm per wheel.
The effective limit is `min(Kt * current_limit_a, torque_limit_nm)`.
At 20 A the output cap binds, so reaching it requires about 10.67 A.
The simulation applies this ceiling to the MIT current model, the drive
torque envelope and MuJoCo controls. Speed, supply sag and slew limits can
reduce delivered torque. The shared robot configuration also applies to the flat profile.

For the first resume from the older wheel profile, set
`$env:STEADYBOT_RETUNE_WHEEL_KT = "1"` for that launch only. This permits
only a wheel Kt change with an unchanged effective torque limit between
uncalibrated MIT profiles. Legacy profiles use Kt times current as their cap.
New checkpoints record the updated value.

To resume the older uncalibrated 20 A mountain profile with 0.11 Nm/A
wheels on the historical 0.45 Nm/A, 3.2 Nm profile, set
`STEADYBOT_UPGRADE_TERRAIN_WHEELS=1` for the migration run. The runner
checks the leg settings, supply, geometry and actor inputs, and saves the
first updated policy for verification. Normal resumes need no override.

### Legacy velocity profile assistance

Direct torque runs bypass the wheel teacher, boost and speed-error corrections below. Leg posture guidance remains active.

The first 500 updates use pure PPO. Beginning at update 500, the wheel
reference ramps up to 60% for turns, 36% for driving and 48% for braking
at 750. It stays there through 1250 and fades linearly to zero at 2500.
Global update numbers survive checkpoint resume. Every fourth world always
runs independently. Jump Mix retains its own leg assistance schedule.

The teacher converts the actor's local XY command into left/right speeds.
Forward speed follows the squared positive X component. Yaw follows the
signed bearing and tapers to zero near the goal. The initial normalized
wheel command is reference plus (1 - assistance) times the policy deviation
from that reference. PPO scores the original sample. A separate mean squared
error trains the deterministic wheel outputs against the inverse-dead-zone
reference, weighted by 0.5 times the same per-sample assistance. Solo worlds
and invalid samples contribute zero. Evaluation and ONNX use the actor alone.

Viser displays the selected world's policy, reference and final targets in
rad/s before the PI loop, plus the previous update's weighted imitation loss
across the batch. Compare unassisted trials when measuring learned skill.

#### Closed-loop wheel boost

After blending, low measured wheel speed can trigger a common forward
correction toward 60% of the reference. Insufficient yaw in the requested
direction can trigger a differential correction toward 80% of the reference
half-difference. Both use the same delayed encoder and gyro packet as the
policy. Their combined addition is limited to 8 rad/s per wheel. The actuator
speed and torque limits still apply. The boost ramps from update 500 to 650,
holds through 1250 and reaches zero at 2500. It is disabled during braking,
in solo worlds, in evaluation and during rapid tipping or large estimated tilt.
The velocity targets for imitation remain the original teacher commands.
Viser shows the actual boost after clipping and includes it in Final L/R.

### Leg assistance during mountain ReachPoint

The same 75% of worlds that receive wheel guidance also receive leg guidance.
The controller estimates pitch and roll with a complementary filter on the
delayed torso IMU. It uses measured knee angles to retain part of the current
leg length difference and wheel speed errors to shift the hips during acceleration
and braking. The estimator resets independently for each robot. It has no access
to terrain normals or true body pose. These references are heuristic.

| Pair | Peak blend | Loss weight | Fully off at update |
| --- | ---: | ---: | ---: |
| Hip | 25% | 0.30 | 2200 |
| Knee | 30% | 0.30 | 2400 |
| Hip Roll | 20% | 0.20 | 2500 |

Each blend ramps from update 500 to 750, holds through 1250, then decreases
linearly. Each imitation loss uses the same per-sample blend as its joint pair.
Viser shows the original, reference and blended setpoints in degrees before
actuator delay. The losses are batch averages from the last PPO update.
Jump Mix uses its own posture and jump guides.

### Uphill balance and coordinated assistance

Mountain ReachPoint and ground driving in Jump Mix use an uphill term in
the level reward. Each wheel contact is approximated by projecting the local
surface normal into the wheel plane. The target is the midpoint between
these contacts with up to 4 mm of lead during acceleration or lag during
deceleration. The projected whole-robot COM receives credit for matching
this target while advancing. Error beyond 12 mm incurs a bounded penalty.
Both wheels must support the robot. Maneuver braking, the goal zone, flight, standing and turns away from the climb are excluded.

The forward pitch threshold interpolates through 3°, 4°, 6° and 8° at
forward grades of 0°, 5°, 10° and 15°. Roll, backward pitch and the 12°
total tilt cutoff retain their original protection. Viser reports the signed
grade, threshold, COM offset, target and contribution per step.

In assisted ReachPoint worlds the controller estimates sustained resistance
or rollback from encoder tracking error, the previous command and measured
velocity with radar fallback to wheel speed. This can also detect resistance
on flat ground. The IMU estimate gates a small hip adjustment, symmetric
leg shortening and temporary reduction of forward drive. The controller
restores drive as pitch recovers. Steering and PI gains are unchanged.
The adjusted references feed the existing imitation losses and fade with
their respective schedules. The actor never receives the terrain gradient
or the COM. Jump Mix retains its separate exercise guides.


### Direct torque and command oscillation

The shared simulation limit is 4.8 Nm per wheel. Signed commands retain
their [-1, 1] scale. A direct-torque checkpoint with the same MIT profile
except for the previous 3.2 Nm cap can resume without changing actor weights.
A given nonzero normalized request now asks for 50% more torque.

ReachPoint terrain and Jump Mix penalize the mean weighted square of
a[t] - 2 a[t-1] + a[t-2] on tanh policy commands before residual assistance.
The second_difference weights follow hip, knee, wheel, roll on each side.
The first two steps after reset are exempt. Large tilt or rapid pitch
reduces the multiplier to 15%, and takeoff uses 10%. Viser shows absolute
second differences for each side, the multiplier and the step cost.
These signals measure command changes, not physical vibration.

### Uphill torque assistance

Terrain ReachPoint uses a training-only common torque correction. It preserves
steering and reserves one in four worlds for unassisted trials. Peak mixing
is 0.95, wheel imitation weight 0.85. Assistance fades from update 1250 to
2500. The leg reference shortens the legs and shifts the hips during uphill
preparation. Additional torque ramps over 0.08–0.50 s of slow acceleration
or rollback, gated by forward COM transfer. Slip reduces the added torque.
The actor still controls signed torque directly at inference.

Both mountain ReachPoint and Jump Mix allow up to 7 extra degrees of
forward pitch below the hard cutoff and target up to 10 mm of COM lead
during acceleration. Viser compares signed wheel mean torque against
m g r sin(grade) / 2. This static estimate excludes losses and acceleration.

Jump Mix applies the uphill references to ground driving, maneuvers,
ReachPoint and FollowPoint. Both wheels must support the robot. Braking,
sharp turns, targets within 0.7 m and jump exercises bypass this guidance.
The separate posture and jump imitation objectives remain active.
The uphill schedule uses global updates 3500–3650 for ramp-up, peaks at
95% for wheels, 25% for hips, 30% for knees and 20% for roll, and fades
from 4250 to zero at 5500. One quarter of worlds bypass uphill guidance.
Resume a Jump Mix checkpoint with the same universal_queue --resume command.

### Full-guide launch check

Run `python -m steadybot.training.mjlab_pipeline.jump_launch_eval` from the
repository root with src on PYTHONPATH. Add `--sweep` for the paired grid.
The first attempt uses Z=0.8, a flat floor, seed 742, 128 matched starts,
full hip/knee references, no neural policy or external pushes. The fixed
wheel feedback uses simulated pitch and pitch rate only in this test.
Output columns count preparation, thrust, confirmed flight, stable recovery,
summed COM rise (m), summed flight time (s), and shallow attempts.

With the shared 16/0.4 hip and knee gains and 100 Nm/s slew, feedback
gain 0.32 produced 97 confirmed flights and 7 stable recoveries. Gain
0.26 produced 77 and 13. Zero wheel commands produced no confirmed flights.
These are simulator trials, not policy scores. Current-limited PD requests
now cap the fractional sag term at rated load. Jump Mix anticipates 75 ms
of descent before reversing thrust, with a 360 ms crouch ramp and 360 ms
thrust timeout. The knee reference uses 22% of positive travel during thrust.

### Jump Mix solo checks and teacher decay

Every numbered Jump Mix checkpoint divisible by 100 (starting at 100)
runs a separate actor-only simulator. Training waits during the check.
The probe uses seed 742 and Z = 0.8, with 128 stationary and 128 moving
starts. It observes the first episode for at most 10 seconds. Counts are
per robot, including at most one success per category. Mean peak COM rise
is conditional on confirmed liftoff. See evaluations/jump_<iteration>.json
and its companion log. Failed probes leave assistance unchanged.

Both groups must each record at least 96 liftoffs and 77 stable landings
in two consecutive checks. Each qualifying pair reduces the jump reference
by 20 percentage points from 80% to zero. Checkpoints retain the streak
and level. One quarter of commands are sampled for unassisted practice.
A solo crouch at or below 160 mm with upright support earns a one-time
preload bonus per command while the teacher is active.

The angle loss uses weight 1.5 and separately averages thrust and other
jump phases before applying the jump gain. The posture angle and height
(weight 0.5) terms keep the time-based posture decay. Uphill assistance
has its own schedule. Neither the teacher nor the gate runs on the robot.

### Jump Mix wheel stabilization

The training-only wheel teacher uses body pitch feedback for jump commands,
including the balance interval before preload. The gains in jump_wheel_gains
are 0.32 for balance, 0.30 for preload, 0.32 for thrust, 0.31 for flight,
0.27 for touchdown and 0.26 for recovery. The reference common normalized
torque is gain times (2 times projected gravity X plus 0.18 times gyro Y),
clipped to +/-0.8 and to the available torque after reserving steering.
The jump gate blends this with the sampled common torque. Solo worlds and
manual control bypass the correction. Wheel imitation includes a separate
mean squared error on assisted jump samples after the motor dead band,
weighted by jump assistance and the wheel loss coefficient. It does not
train the steering difference. The uphill fade schedule remains independent.

### MOPD after behavior cloning

The student drives all worlds. The Jump Mix and ditch teachers label the
student's observations. The ditch teacher is masked during turns and after
crossing. Get Up and ReachPoint multiply the legacy teacher term by 2 and
1.5 respectively. These weights do not change the PPO or trust terms.

Every two optimizer steps the student rehearses 20 expert sequences.
Eight come from successful crossings, four centered on push-off when
available. The other twelve cover the available legacy skills before
weighted sampling. Recovery demonstrations use separate back and belly
groups and the training seed 1742. Independent evaluations use seed 742.

Each optimizer window aggregates 32 mini-batches. The guard checks the
window's KL for each domain and replays its last mixed mini-batch after
Adam. Above 0.012, it retries with changed INT8 codes constrained to their
previous bins. If the retry fails, it restores parameters and Adam state.
Two consecutive rejected windows end the update. The post-step check is a
sample and cannot guarantee a KL bound on every trajectory.

Compare `proposal_kl` with `accepted_kl` and inspect `projected_steps`,
`rejected_steps`, `optimizer_steps` and `mopd_kl_stop`. Use the separate
solo reports to judge skill retention. The selected checkpoint is listed
in `best_mopd.json`.

To resume with existing `mix.pt` and `ditch.pt`, set the PowerShell
variables below to the two expert paths, the demonstration directory and
the numbered MOPD checkpoint in the experiment directory. Run the first
command only if recovery examples have not been collected yet.

```powershell
python -m steadybot.training.mjlab_pipeline.demonstrations recovery $mix $demos
python -m steadybot.entrypoints.ditch_queue --mix-teacher $mix --ditch-teacher $ditch --prepared $demos --resume-mopd $student
```

The queue writes a new log directory and keeps the original end of the
schedule. Resuming from `model_13099.pt` leaves 900 updates through
`model_13999.pt`.

### Joint PPO from Jump Mix

Use the original Jump Mix student (`model_10999.pt`), the ditch expert
(`model_12999.pt`) and their prepared demonstrations. The joint queue
skips the separate cloning stage. Set `$mix`, `$ditch` and `$demos` as above.

```powershell
$env:STEADYBOT_LIVE_PORT = "8082"
python -m steadybot.entrypoints.ditch_queue --joint --mix-teacher $mix --ditch-teacher $ditch --prepared $demos
```

Add `--resume <path-to-joint-checkpoint>` to continue a joint run. The
3,000 updates span iterations 11000 through 13999. Jump Mix keeps 12,288
worlds. The other 4,096 worlds include 2,458 ditches and 1,638 staircases.
The staircase share is 40% of obstacle worlds, about 10% of all robots.
All worlds train with PPO. The two frozen teachers supervise their original
domains. The stair worlds train without a ditch imitation target.
Every fourth optimizer step rehearses expert sequences.

The course starts with a straight 5 cm gap and progresses to 45 cm with
up to 180 degrees of initial heading error. Each promotion requires at
least 64 successful stops in each of two consecutive independent checks
on the same 128 starts (seed 742). The deterministic student runs without
assistance. A controlled landing earns a one-time bonus. Success also
requires a 0.5 s stop. Checks run at update 11050, then every 100 updates
from 11100. The checkpoint stores the last result and the current streak.
`course.json` measures the current level. `ditch.json` and `stop.json`
keep their fixed 45 cm benchmarks. The separate `stairs.json` report
counts arrivals and successful stops on two steps at the checkpoint's
scheduled height. Older joint checkpoints use the original 2 cm probe.

The joint profile targets 2.00 m/s on every gap from 5 to 45 cm, including
replay and preview starts. Until the jump cue, the actor receives a unit
XY vector pointing toward the far bank. Stair approaches keep their own
1.50 m/s target and 0.96 command magnitude. Both courses use the range
signal below during the cue and zero XY after crossing. The critic, speed
rewards and Viser retain physical speed in m/s.

#### Obstacle commands and stairs

The joint and stair profiles use the existing 60 inputs and radar/XYZ
projection. During an obstacle jump cue, Z stays at 1 and XY retains
the approach direction. Its length carries the distance to the first
edge, measured from the leading wheel center along the course axis.
After both wheels find support on the middle tread, the signal switches
once to the second riser. A direct flight above the tread keeps the first
reference. Each edge permits one rewarded takeoff.

```text
|XY| = 0.92 + 0.08 * clamp(distance_m / 0.90, 0, 1)
```

The policy must remember the approach speed from before the cue.
The same signal works at a gap lip and a first riser. It does not encode
the obstacle type, width or height. Normal Jump Mix commands are unchanged.
The frozen ditch teacher keeps the original magnitude throughout the cue.
At deployment a planner or forward sensor must provide this range.
The simulation supplies it from scene geometry. The downward velocity
radar alone cannot provide it.

The joint training overlay enables `compute.fine_commands`. The existing
six-channel radar/XYZ projection adds a second signed INT8 dot product for
the residual in X and Y. Both products share the same quantized weights.
The XY step is 1/2032, equivalent to about 5.54 mm along a straight
approach within the cue. This is the resolution of the input quantizer.
It does not measure sensor accuracy or the policy's timing accuracy.
Checkpoint metadata selects this mode for ONNX export. The frozen teachers
keep their original input precision.

In the joint run, worlds 2458–4095 face two physical steps with a 32 cm
tread. Both risers have the same height. A separate schedule in
`joint.json` starts at 3 cm per step on update 11750. The maximum rises
by 1 cm every 150 updates, reaching 15 cm per step at 13550. Each reset
samples the current maximum with 60% probability and a lower level
uniformly from 2 cm upward otherwise. Geometry remains fixed during
each episode. Ditch promotion and stair progression are independent.
The schedule controls exposure. Passing the scheduled height still
requires reaching the top and stopping there.

Rolling up is allowed. Flight bonuses require actual liftoff.
Wall impacts block airborne credit and cannot supply tread support.
When the body overhangs the next step, the low-base check uses the lower
wheel surface. Body, corner and leg contacts still cause immediate falls.
Both wheels must reach the top and the robot must stop there for 0.5 s.
The stair approach stays straight at 1.50 m/s with a nominal distance
of 1.65 m as the gap widens. In Viser select world 3277 in the standard
16-world sample.
The standalone profile `modes/universal_c/stairs.json` has 14 levels
from 2 to 15 cm. Each test uses the same 1.65 m nominal approach and
1.50 m/s target speed. To check the checkpoint's height on 128 straight starts without assistance,
run the following from the project root.

```powershell
python -m steadybot.training.mjlab_pipeline.demonstrations stairs $checkpoint $output --validation
```

Add `--rise-cm 15` to test the highest level directly. This writes
`stairs_15cm.json` separately from the scheduled report.

The joint reward discounts positive travel credit during the run-up.
While both wheels are grounded before push-off, forward speed more than
0.10 m/s above the level target gradually removes positive travel credit
and adds a quadratic cost. At 0.35 m/s above target, positive travel
credit is zero and the cost reaches 12 points/s. This leaves motor limits,
the push, flight and braking unchanged.

On gap trials, a supported crouch below 1.80 m/s incurs a linear penalty
up to 12 points/s at zero forward speed. A confirmed flight earns up to
6 points for new distance across the gap, limited by both the trailing
wheel and center-of-mass travel. A clean touchdown beyond the far edge
earns 8 more points once the robot stabilizes. Rolling up the lip can
still pass the stop test but earns no clean-landing bonus. Both new
bonuses fade with excessive launch speed. The requested jump height is
retained for landing accuracy after the Z command returns to standing.

The first 128 gap worlds and one in four remaining gap worlds run without
the training residual. In the other gap worlds the controller adds equal
wheel torque during a loaded crouch or push if the robot faces the gap
and falls below target speed. The wheel offset reaches 0.02 of the command
range at a deficit of 0.5 m/s, subject to steering headroom. The leg
offsets (hip −0.192, knee +0.12) apply only during push-off.
The policy sample stored by PPO stays unchanged. The residual fades
linearly from update 13000 to 13800. Stair and Jump Mix worlds receive
no gap residual. Independent evaluations always disable it.

Use the same joint checkpoint in both commands below to compare the
saved course against the current profile. Set `$output` to an existing
directory. Both reports use the first episode on 128 seeded starts.
The second command checks the start fingerprint against the first.

```powershell
python -m steadybot.training.mjlab_pipeline.ditch_compare $checkpoint "$output/before.json" --saved --sweep
python -m steadybot.training.mjlab_pipeline.ditch_compare $checkpoint "$output/after.json" --reference "$output/before.json" --sweep
```

A confirmed flight after the cue can earn a single 20-point timing bonus.
Measure the leading wheel's horizontal distance at the first physics
substep with both wheels clear by more than 2 mm and no wheel contact.
Any intervening wheel strike restarts this measurement. The 50 Hz jump
controller still checks for a confirmed flight. Full timing credit applies from 6 cm before the edge
up to the lip, tapering to zero 14 cm early. Departures beyond the edge
are ineligible. Award 25% at confirmed liftoff and the remaining 75%
only once both wheels clear the gap and the robot stabilizes on the far
bank. A fall, timeout or failed crossing forfeits the unpaid portion.
During leg extension the body slows down, so
70–100% of the requested forward speed at departure earns full speed
credit. Landing and the 0.5 s stop are scored separately. The independent
`course.json` report records the number of on-time flights, median departure
distance and median forward speed at departure for this profile. Compare
`timely_2_6cm` across versions of the timing window. `timely_landed` and
`timely_stopped` track completion after an on-time takeoff.

The joint profile reserves 10% of the 12,288 Jump Mix worlds for extra
ReachPoint practice (1,229 at the default batch size). These slots come
proportionally from stationary and moving jumps. The random pool still
selects ReachPoint as well.
`reach_world_fraction` reports its current share across all worlds.
The first 128 training worlds stay at the current gap width. Their sampled
PPO stop rate is diagnostic only. Across all ditch starts, 20% preview
the next width and 20% replay earlier levels uniformly. At the first
level the replay share goes to the current width. At 45 cm the preview
share goes to the current width. Preview and replay use their own run-up
distance, heading and target speed. Only the current-width solo report
can promote the curriculum. Previously saved PPO streaks are discarded.

ReachPoint protection uses independent 128-start checks with seed 742.
Below 76% success, the Jump Mix teacher weight for ReachPoint increases
linearly from 1.5 to 6 at 64%. Up to seven discretionary replay slots
alternate between the transition into the final two-second hold and
the end of that hold. The ordinary ReachPoint slot still samples the
whole episode. Ditch and other skill reservations remain in place.
These adjustments recede as success recovers. The latest solo rate is
saved in checkpoints.
When resuming at an evaluation boundary the matching report takes priority.

Joint checkpoint ranking combines 30% mean legacy success, 20% ReachPoint,
30% current course success scaled by `0.5 + 0.5 * width / 0.45` (metres),
10% straight crossing and 10% turn-and-stop performance at 45 cm.
Only completed stops count on the current course. The score for the
original MOPD profile remains unchanged.
