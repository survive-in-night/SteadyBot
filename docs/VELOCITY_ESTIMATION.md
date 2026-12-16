# Body velocity estimation for Jump MIT

[TRON1 PPO](https://github.com/limxdynamics/tron1-rl-isaaclab/blob/5a71c21c15b18e48d235d4cfe06d5cd7b01f9778/rsl_rl/rsl_rl/algorithm/ppo.py) supervises an encoder from observation history. SteadyBot reuses the causal Transformer and adds the regression loss to each PPO minibatch. The critic, reward, action bounds and MIT controller are unchanged.

| Profile | Actor path | Trainable actor parameters |
|---|---|---:|
| Legacy OFF | 65 → 128 → two attention blocks → 128 → 128 → 8 | 308,000 |
| A · OFF | 64 → same backbone and action MLP | 307,872 |
| B · auxiliary | A plus parallel 128 → 64 → 32 → 3 | 318,307 |
| C · auxiliary_with_actor | B plus 3 extra inputs to first action layer | 318,691 |

All include the Gaussian policy parameters. Critic is a separate normalized privileged 107 → 128 → 128 → 1 MLP with 30,465 trainable parameters. For fair comparisons A uses the same physical signals as B/C. Old configs keep the original architecture, observation layout and checkpoint loader.

## Observation contract

At 50 Hz supply one row per world in the order below. Use `velocity.Sensors` per batch, `sensor_vector` for the first 61 columns and `command_vector` for the last three. Reset step and policy memory on each episode boundary.

| Columns (inclusive) | Signal |
|---|---|
| 0–5 | IMU gyro rad/s and specific force m/s² |
| 6–8 | Gravity direction estimated from gyro and accelerometer instead of simulator orientation |
| 9–24 | Eight joint positions and velocities in observed joint order, rad and rad/s |
| 25–32 | Active joint mask |
| 33–40 | Seven signed motor currents divided by rated current, then zero. Simulation estimates these from electromagnetic torque before friction and effective Kt |
| 41 | Forward speed proxy from mean wheel angular speed × 0.075 m |
| 42–49 | Previous requested action after dead zone |
| 50–56 | Six estimated phase flags and elapsed seconds capped at one |
| 57–60 | Two binary wheel contacts and two encoder-derived leg lengths in metres |
| 61–63 | External XYZ command, unit XY disk and independent Z. Common preload Z outside estimated thrust |

The previous phase features included COM vertical speed, simulator phase and contact latches derived from ground clearance. The physical estimator uses commands, timers, switches and knee angles. No contact forces, position, slip labels or simulator orientation enter the network. Navigation must supply the external relative command. IMU drift, current calibration and contact chatter can affect estimates. Constant velocity under slip is not fully observable. Phase estimates can disagree with the jump controller.

## Timing and gradients

Let T=96, N=16,384, M=N/64=256. Each rollout stores actor [T,N,64], critic [T,N,107], actions [T,N,8], dones/valid [T,N,1]. Velocity labels and rollout predictions in B/C are [T,N,3] each. The 16-step per-layer memory [2,16,N,128] and lengths [N] pack into [32,N,129]. Each minibatch selects the same M worlds from every tensor. Both attention blocks have eight 16-wide heads, attention scores [M,8,T,16+T] and feedforward width 256. The 128-wide latent includes the current token and up to 16 previous tokens per layer. Reset masks forbid cross-episode attention, including after truncations. The pre-rollout memory is detached. World replay needs no padding. Invalid rows are excluded by the same indices as PPO.

Before action t, copy MJLab EntityData.root_link_lin_vel_b. This is inverse-rotated root-link origin velocity in body axes, already in m/s. Do not rotate twice. Each observation predicts the velocity at that instant. Positive body Z follows the tilted robot. Reset observations start a new pair. The regression head uses FP32 and SiLU hidden activations. B sends the original latent to the action MLP. C concatenates [T,M,128] and [T,M,3] once, without feeding predictions back into memory. PPO gradients pass through the latent and by default stop on the extra three columns. Setting detach_velocity_for_actor to false also trains the regression head through PPO.

The objective adds 0.1 × mean(((prediction − detached label) / scale)²) to PPO plus the existing imitation terms. Scale is the cumulative per-axis population standard deviation floored at 0.1 m/s, or one with normalize_targets disabled. The common mean cancels. Statistics are saved with the model. The actor always sees physical units. Actor LayerNorm operates per token. INT8 QAT and BF16 remain active on the backbone.

## Reproduction on Windows

Run these in the existing CUDA Python environment from the repository root. Select one letter and a unique experiment name per run. Use the same legacy residual Jump MIT checkpoint for all three.

```powershell
$env:STEADYBOT_TRANSFORMER_CACHE = 'graph'
$env:STEADYBOT_PHYSICS_PROFILE = 'optimized'
$env:STEADYBOT_LIVE_PORT = '8082'
$task = 'Mjlab-FollowPoint-Flat-SteadyBot'
$source = 'logs/rsl_rl/steadybot_follow_point_flat_jump_mit/2026-12-16_10-05-43/model_1100.pt'
foreach ($mode in 'a','b','c') {
    python -m steadybot.entrypoints.train $task --experiment "velocity_$mode" `
      --config "modes/jump_mit/velocity_$mode.json" `
      --scenario-config modes/jump_mit/scenario.json --initialize-actor $source `
      --num-envs 16384 --max-iterations 5000 --live-viewer viser
    if ($LASTEXITCODE) { break }
}
```

All three use seed 42, fixed LR 0.000003, 4 PPO epochs and 64 minibatches. In this specific transfer, --initialize-actor also copies the compatible critic and its normalization, teacher and skill curriculum. The optimizer starts fresh. The migration removes legacy column 59, zeros embedding weights for changed sensor meanings and initializes C's extra action weights at zero. New heads are initialized identically. Use --resume instead of --initialize-actor with the matching experiment and config for full restoration. The runner checks geometry, actuators, schema and mode. Outputs use separate run directories. For short runs set STEADYBOT_SKIP_JUMP_EVAL=1 to suppress scheduled Jump evaluations.

TensorBoard Loss metrics include velocity_loss (normalized rollout MSE), velocity_rmse, velocity_{mae,bias,predicted,ground_truth}_{x,y,z} in m/s, tilt_deg, falls_per_minute, zero_command_drift_m_s, tracking_mae_m_s and balance_duration_s. The last metric averages completed episode lengths, including successful terminations and time limits. It is zero when no episode finishes. Tracking is the mean planar norm of velocity error in the heading frame. Viser samples predictions and labels together before the previous action. Switching the selected robot or episode clears all three plots.

```powershell
$models = foreach ($mode in 'a','b','c') {
    (Get-ChildItem "logs/rsl_rl/steadybot_follow_point_flat_velocity_$mode/*/model_4999.pt" |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
}
python -m steadybot.training.mjlab_pipeline.velocity_eval @models --output logs/paired.json
python -m steadybot.entrypoints.export_policy $task $models[0] logs/a.onnx
python -m steadybot.entrypoints.export_policy $task $models[1] logs/b.onnx
python -m steadybot.entrypoints.export_policy $task $models[2] logs/c.onnx
python -m steadybot.entrypoints.export_policy $task $models[2] logs/c_debug.onnx --include-velocity
```

B drops the head in production. C always computes velocity. For B/C --include-velocity adds body_velocity_m_s [1,3]. Supply observation [1,64], memory [2,16,1,128] and int64 length [1]. Carry the next memory and length across calls, zero both at reset. Output [1,8] retains MIT position/wheel torque units. INT8 export checks the export-form PyTorch reference against ONNX Runtime CPU for three episodes of 103, 5 and 148 steps. Accurate reductions and activation rounding reduce quantizer boundary differences. This does not certify equivalence to GPU fused attention, actuator calibration or inference latency on a Raspberry Pi.

The paired evaluator disables guidance and uses seed 742, 128 worlds and five seconds per first episode. It measures 24 starts each for stance, 0.6 m/s travel, braking at 2.5 s and a 6 N transverse world-frame push for 0.1 s at 2 s. Another 32 use low sliding friction (0.08) to provoke slip. It changes friction only in evaluation. Metrics exclude steps after termination. Low friction is a stress condition, not a measured slip label. Use the standard jump_eval for jumping and landing.

## Validation on 2026-12-16

All three transferred the same model_1100.pt. These separate smoke runs used no viewer and skipped scheduled evaluation and redundant adaptive preflight. The 1,024-world runs each processed 491,520 samples. The 16,384-world runs each processed 1,572,864 samples. No transitions were excluded.

| Mode | Mean seconds/update over 5 updates, N=1024 | Last rollout RMSE, m/s | First update seconds, N=16384 | Peak PyTorch reserved, MiB at N=16384 |
|---|---:|---:|---:|---:|
| A | 5.55 | — | 13.87 | 3940 |
| B | 5.70 | 0.2421 | 14.05 | 4036 |
| C | 5.65 | 0.2567 | 14.98 | 4134 |

PyTorch reserved memory excludes Warp, driver and viewer allocations. First-update timings include graph capture and are not steady-state throughput estimates. The five-update models passed INT8 ONNX checks in all three production and both diagnostic variants, maximum absolute error 2.39e-7 or less. Short runs verify training mechanics only.

The focused regression suite passed 161 tests and five subtests. C resumed from model_4.pt for one additional update with Viser. Its normalization count advanced from 491,520 to 589,824 and the replay contained six finite velocity channels per robot.

The following paired results come from model_4.pt, with guidance off. Errors in m/s are means over surviving steps after the command or perturbation. Low-friction survival counts the runs still active after five seconds.

| Mode | Stand drift | Drive error | Brake speed | Post-push speed | Low-friction survival |
|---|---:|---:|---:|---:|---:|
| A | 0.179 | 0.282 | 0.369 | 0.195 | 10/32 |
| B | 0.163 | 0.255 | 0.384 | 0.182 | 14/32 |
| C | 0.244 | 0.263 | 0.369 | 0.205 | 11/32 |

During commanded travel, estimator RMSE was 0.249 m/s in B and 0.233 m/s in C. One drive trial in B and one stand trial in C ended early. These tests use one seed, very short training and small groups. Compare longer runs at equal update counts across multiple seeds before choosing a policy.

## Implementation map

- `modes/jump_mit/velocity_{a,b,c}.json` and `config_overlay.py` select the common inputs and supervision.
- In `src/steadybot/training/mjlab_pipeline/`, `velocity.py` handles sensors, supervision, statistics and migration. `transformer.py`, `transformer_cache.py` and `precision.py` handle inference and replay. `ppo_returns.py` and `runner.py` handle updates and checkpoints.
- `live_bridge.py` and `live_viewer.py` carry the selected robot's synchronized traces. `jump.py`, `jump_eval.py`, `velocity_eval.py` and `studio/engine.py` support manual control and evaluation.
- `exporter.py` and `src/steadybot/entrypoints/export_policy.py` provide diagnostic export. `tests/test_velocity.py` covers the new contracts.
