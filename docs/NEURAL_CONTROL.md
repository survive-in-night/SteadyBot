# Neural motion control

The runtime has two independent implementations of the same motion boundary:
`PidMotionHandler` and `NeuralMotionHandler`. The learned handler never imports
or calls the PID controller. Selection happens at the composition root.

## Runtime data flow

```text
trajectory / operator / behavior scenario
                |
          MotionCommand
                |
          MotionHandler
       +--------+---------+
       |                  |
 PidMotionHandler   NeuralMotionHandler
                          |
        Stand / Drive / JumpLand / GetUp ONNX
                          |
 shared low-pass, slew, clamp, watchdog
                          |
                 actuator efforts
```

The actor observation is 45 `float32` values and the action is 8 values. Two
action slots are reserved and masked for future left/right lateral hip joints.
The actor receives IMU, joint encoders, local motion command, active-joint mask,
encoder-derived velocity and the previously applied action. It does not receive
camera, lidar, contacts, world pose or simulator ground truth.

Policies run at 50 Hz while MuJoCo physics remains at 500 Hz. All sessions are
loaded before control starts. Skill changes share the physical state and the
post-safety previous action; sessions and weights are not reloaded.

## Commands

PID simulation:

```powershell
python -m steadybot.entrypoints.run_sim --handler pid
```

Neural simulation after policies have been exported:

```powershell
python -m steadybot.entrypoints.run_sim --handler neural `
  --policy-bank config/neural_policy_bank.json
```

Reference MuJoCo evaluation:

```powershell
python -m steadybot.entrypoints.evaluate_motion --handler pid --scenario stand
python -m steadybot.entrypoints.evaluate_motion --handler neural `
  --scenario jump_drive --policy-bank config/neural_policy_bank.json
```

## Native Windows MJLab training

The active backend is PyTorch/rsl_rl on MJLab 1.3 and MuJoCo-Warp. Training
runs directly on Windows 11 with Python 3.11 and NVIDIA CUDA. The setup uses the
Windows certificate store and does not change or disable the VPN, antivirus or
TLS verification. Run these commands from Command Prompt or PowerShell:

```powershell
.\scripts\setup-mjlab-windows.cmd
.\scripts\steadybot-train.cmd Mjlab-Stand-All-SteadyBot
```

The setup creates `.venv-mjlab-win`. The `.cmd` launchers do not depend on
PowerShell Execution Policy. Training fails before creating an environment if
CUDA is unavailable; there is no hidden CPU fallback.

A fixed-size smoke run first performs a complete rollout and PPO-update
preflight for exactly 64 independent worlds:

```powershell
.\scripts\steadybot-train.cmd Mjlab-Stand-Flat-SteadyBot --num-envs 64 --max-iterations 5
```

`--max-iterations 1` is only a short compatibility test and normally finishes
before the browser has been open for five seconds. A finished live page is a
persisted final frame, not an active stream. For continuous training, omit the
option (the preset supplies the real iteration count):

```powershell
.\scripts\steadybot-train.cmd Mjlab-Stand-All-SteadyBot
```

Adaptive mode probes complete task instances in isolated subprocesses, monitors
free VRAM, preserves `max(15%, 512 MiB)`, backs off safely and caches the result.
`num_envs` is always the native MuJoCo-Warp `nworld`: each row owns physics
state, contacts, RNG, randomized model fields, task objects and reset state.

Live visualization of the actual training batch is enabled by default. After
preflight and the first real rollout snapshot, the Windows `.cmd` launcher opens
a Viser page in the default browser. It shows 16 sampled training worlds in a
4x4 visual grid, cumulative episode score, completed-episode moving mean and a
breakdown of every reward term. Selecting a world and moving the camera never
changes its training state.

The bridge publishes exact selected `qpos/qvel`, body transforms, per-world
geometry/model fields, commands and reward accounting at up to 10 Hz. On a
large batch it may sample every second control tick to keep PPO throughput; the
page interpolates positions and rotations at 30 display FPS and never
interpolates across a reset. Copies use a separate CUDA stream and reusable
pinned memory. The viewer has CUDA disabled and performs neither policy
inference nor physics stepping. Its status banner explicitly changes to
`FINISHED` or `FAULT` even when no additional physics frame follows.
Body transforms for a display frame are sent as one atomic Viser update. On
Windows the viewer runs at Idle priority on the last logical CPU, leaving the
Warp launch thread isolated; the measured 4096-world live run sustains more
than 12,000 world steps/s on the target RTX 3050 Ti.

Stand/Drive use wheel-relative `support_height`, not absolute world height.
Reward reaches a plateau at `0.115 m`; persistent height below `0.090 m` for
`0.25 s` terminates the world as collapse. Hip/knee entry into the last 15% of
their hard range is penalized, while wheels and common hip-roll are excluded.
The live/evaluation metrics report support height and joint-limit occupancy.

Reconnect to a running (or recently finished) run from another terminal:

```powershell
.\scripts\steadybot-live.cmd Mjlab-Stand-All-SteadyBot --run latest
```

Training options are `--no-live-view`, `--live-viewer viser|native`,
`--live-sample-envs 1..32` and `--live-fps 1..15`. Viser is the default and
opens in the Windows browser. Native MuJoCo uses Windows GLFW. The grid is only
a rendering layout: every displayed sample is still a distinct Warp world.

`steadybot-play` remains available, but it is explicitly an **EVALUATION** viewer:
it creates a separate environment and therefore must not be used to judge the
instantaneous score/state of the live training batch.

Scenes and phase machines are data-only JSON programs in `config/scenarios`.
They can be inspected without starting PPO:

```powershell
.\scripts\steadybot-scenario.cmd list
.\scripts\steadybot-scenario.cmd validate config\scenarios\drive.json
.\scripts\steadybot-scenario.cmd preview config\scenarios\drive.json
```

Supported topology operators are `box`, `cylinder`, `capsule`, `ramp`,
`platform`, `rough_grid`, and a fixed external MJCF geom. Conditions, events,
commands, rewards, spawn and curriculum use a strict named-operator catalog;
JSON never executes Python. Train a compatible custom program with:

```powershell
.\scripts\steadybot-train.cmd Mjlab-Drive-All-SteadyBot `
  --scenario-config config\scenarios\drive.json
```

Resume restores actor, critic, optimizer, observation normalizers, iteration,
curriculum, episode counters and Python/NumPy/Torch/CUDA RNG states:

```powershell
.\scripts\steadybot-train.cmd Mjlab-Stand-Flat-SteadyBot --resume latest
```

Checkpoints created before morphology schema 2 are rejected and retained as
`legacy experimental`.

Export and benchmark:

```powershell
.\scripts\steadybot-export.cmd Mjlab-Stand-All-SteadyBot `
  logs\rsl_rl\steadybot_stand_all\<run>\model_100.pt artifacts\policies\stand.onnx
.venv-mjlab-win\Scripts\steadybot-benchmark.exe `
  artifacts\policies\stand.onnx artifacts\policies\stand.manifest.json
```

Headless evaluation of a training checkpoint (the legacy PID/neural reference
evaluator remains available as `steadybot-motion-eval`):

```powershell
.\scripts\steadybot-eval.cmd Mjlab-Stand-All-SteadyBot --checkpoint latest `
  --num-envs 64 --output artifacts/eval/stand.json
```

Copy the four ONNX files and manifests to the Raspberry Pi and run the same
benchmark there. A policy remains experimental until scenario gates and the
20 ms p99 inference gate pass.

## Configuration

Python task configs define structure. Strict overlays in `config/training/mjlab`
configure PPO, rewards, commands, actuator processing, `live_view` and adaptive limits. The
actuator values are explicitly uncalibrated; exported policies remain
`experimental` until measured robot parameters, scenario gates and Raspberry Pi
latency gates pass.

The morphology now has two observed hip-roll hinges joined by a MuJoCo equality
constraint and one physical `hip_roll_common` motor. Both leg-wheel branches
lean in the same global lateral direction about their body attachment points.
Action slot 3 drives the common motor; slot 7 is reserved and forced to zero.
The working/soft range is ±8°, the mechanical hard range is ±10°. Torque,
damping, armature and soft-limit values are configurable in the training JSON
and marked uncalibrated. `handler=neural` never invokes PID; the independent PID
handler merely holds the new common drive at zero until a dedicated PID roll
controller is designed.

## ReachPoint PPO on CUDA

ReachPoint A and B run the actor and critic on separate CUDA streams during
collection. PPO keeps one column per world. After a reset, the attention mask
blocks all tokens from earlier episodes, including the initial rollout history.
This avoids padding short episodes to the full rollout length.

Set `STEADYBOT_PPO_REPLAY` before launching training to compare execution modes.

| Value | Execution |
| --- | --- |
| `graph` (default) | Capture forward, loss, backward and gradient clipping after three warm-up mini-batches on CUDA. |
| `eager` | Keep the same world layout and parallel collection without graph capture. |
| `reference` | Use the padded trajectory generator and sequential collection. |

Look for `[PPO] CUDA graph captured` in the training log. Rollouts containing
invalid advantages use eager filtering. Adam, adaptive learning rates and KL
stopping stay outside the graph. The selected critic output follows the
scenario's pass order. This setting is independent of `STEADYBOT_TRANSFORMER_CACHE`,
which controls rollout inference. Switching modes does not require migrating
checkpoints. Replay no longer samples unused actions, so random sequences can
diverge from the reference run.

## Recurrent Transformer for standing

From the repository root, train with Viser and a 1.5-second recovery period:

```powershell
$env:STEADYBOT_TRANSFORMER_CACHE = "graph"
steadybot-train Mjlab-Stand-Flat-SteadyBot --config config/training/mjlab/stand_transformer_long.json --scenario-config config/scenarios/courses/stand_extended.json --num-envs 2048 --live-viewer viser
```

PPO checks each world's observations, sampled actions, log probabilities, value predictions, rewards and numerical physics status. Invalid transitions stop the advantage trace and reset policy memory for that world. Valid fall transitions retain their penalties. A rollout boundary keeps recurrent memory and bootstraps the critic. The training log includes excluded transition counts and the mean and median best standing duration over completed valid episodes, including zero-duration stands. The early-fall fraction uses falls within the first two simulation seconds.

The standing-time bonus rewards each new episode record for continuous supported stance (tilt at most 0.14 rad and support height at least 0.12 m). Its rate starts at one point per second and decays by a factor of e every ten seconds of record time.

The extended course gives each world 1.5 seconds before tilt can end its episode. Persistent collapse also has a 1.5-second dwell. The actor carries its history across PPO updates. The CUDA Graph backend uses an FP16 key/value cache for single-step inference. For a first installation check, use eight worlds and one iteration. Evaluate the resulting checkpoint with the same model configuration:

```powershell
steadybot-eval Mjlab-Stand-Flat-SteadyBot --config config/training/mjlab/stand_transformer_long.json --checkpoint latest --num-envs 8 --steps 256
```
