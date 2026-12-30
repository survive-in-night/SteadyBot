# SteadyBot

**Spring paws branch** · [Train the six-motor robot with one body IMU, passive toes and a Stand → Walk curriculum](docs/SPRING_PAWS.md).

## Original wheeled robot

SteadyBot is a two-wheeled robot with articulated legs. Drive a trained policy in MuJoCo, explore how a PID/LQI controller balances the robot, or train your own policy with PPO.

![SteadyBot in MuJoCo with its articulated legs and two drive wheels](docs/images/steadybot.webp)

[Watch a 12-second demo](studio/demo/film.mp4) · [Drive with WASD](#drive-with-wasd) · [Try the PID simulator](#try-the-pid-simulator) · [Train with Viser](#train-with-viser)

[Universal C training, hardware inputs and attention](docs/UNIVERSAL_C.md) · [Compare Jump MIT velocity estimation profiles](docs/VELOCITY_ESTIMATION.md)

## Drive with WASD

From the repository root, run this command in an environment with the [Studio dependencies](#install-the-dependencies).

```powershell
python -m studio --demo
```

The demo opens a top-down view of one simulated robot. It loads the bundled [torque policy 2725](checkpoints/torque/reach_point_terrain/2725) and runs independently of any training session. No training run or local checkpoint is required.

Hold **W** to drive toward the top of the screen. Add **D** to move diagonally. Release both keys to request a stop. The robot may roll a little while it regains balance.

| Control | Action |
| --- | --- |
| W / A / S / D | Drive up / left / down / right relative to the camera |
| − / + | Decrease or increase command strength |
| 1 / 2 / 3 / 4 | Side, orbit, top, or low camera |
| Right drag / mouse wheel | Rotate the view or zoom |
| Space | Pause or resume. The demo also pauses when the window loses focus. |
| Esc | Exit |

For uneven ground, run `python -m studio --demo --terrain`. To pick another checkpoint, record a run, or edit the camera, open [SteadyBot Studio](studio/README.md) with `python -m studio`.

## Install the dependencies

These commands use Windows PowerShell. Use an existing Python 3.11+ environment such as `conda activate torch` or activate a virtual environment. Run all commands from the repository root.

```powershell
git clone https://github.com/survive-in-night/SteadyBot.git
cd SteadyBot
```

For Studio and GPU training, install CUDA-enabled PyTorch and the [training dependencies](pyproject.toml). The last command adds the graphics packages for Studio, which requires OpenGL 3.3.

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[training]"
python -m pip install -r studio/requirements.txt
```

## Try the PID simulator

The classic controller only needs the base package. Run these commands in your Python environment.

```powershell
python -m pip install -e .
python -m steadybot.entrypoints.run_sim --config config/soft_pid.json
```

The arrow keys adjust persistent speed targets. Press **Space** to stop and watch the wheels and legs correct the robot's balance.

| Control | Action |
| --- | --- |
| ↑ / ↓ | Adjust forward speed |
| ← / → | Adjust yaw rate |
| Space | Stop and hold position |
| U / J and I / K | Adjust hip and knee offsets |
| C / R | Clear manual leg offsets / reset the simulation |
| L | Toggle both front lidar beams |

## Train with Viser

In **Stand**, the robot learns to balance on its wheels. MJLab simulates independent worlds on an NVIDIA GPU. PPO updates one policy using experience from all worlds. Viser displays a sample of the training worlds in your browser.

### Check the GPU

After installing the training dependencies, run the hardware check.

```powershell
python -m steadybot.entrypoints.windows_check
```

Check that `gpu` names your NVIDIA card and `independent_worlds_stepped` reports a positive count.

### Run one update with eight robots

Copy the whole block into PowerShell. Each trailing backtick continues the command on the next line.

```powershell
python -m steadybot.entrypoints.train Mjlab-Stand-Flat-SteadyBot `
  --config config/training/mjlab/stand_transformer.json `
  --num-envs 8 `
  --max-iterations 1 `
  --live-viewer viser
```

| Argument | Purpose |
| --- | --- |
| `Mjlab-Stand-Flat-SteadyBot` | Select the flat-ground balance task |
| `--config` | Load the [recurrent transformer settings](config/training/mjlab/stand_transformer.json) |
| `--num-envs 8` | Simulate eight independent robots |
| `--max-iterations 1` | Collect one rollout, update the weights, and exit |
| `--live-viewer viser` | Display the training session in a browser |

Look for the iteration time in the terminal. This short run checks the pipeline. Learning to balance takes many updates.

### Choose the actuator model

### Robot hardware

Edit [config/robot.json](config/robot.json) before starting an MJLab training process. Each process reads it once. Keep a copy with your checkpoint when changing hardware.

For planar_v4, each knee has a single spherical contact pad with the link radius. `legs.knee_pad.inset_m` recesses the adjacent capsule ends without moving the joint. The pad has higher contact priority than the floor so its friction coefficient (0.4) applies on contact. Its mass is included in the existing link inertials.

`limits.mechanical_power_w` sets per-motor MIT shaft power ceilings in watts. The controller caps absolute torque by power divided by absolute joint speed in both directions, alongside current, voltage and speed limits. Passive friction is separate. The default 40 W hip/knee, 80 W wheel and 4 W roll settings are simulation assumptions pending hardware measurements.

- `base` sets chassis dimensions (XYZ), mass and the centre of mass relative to the midpoint of the two hip mounts. The default is 5 mm forward and 20 mm up relative to the hip midpoint.
- `legs` sets the common link length, masses, hip spacing from the centreline and crouched, normal and extended heights in metres. `wheels` controls tyre dimensions, mass and friction.
- `limits`, `joint_dynamics`, `actuator` and `mit_mode` configure motor and joint physics. Scenarios select the wheel controller. Direct torque uses `wheel_torque` and velocity control uses `wheel_velocity`.

Add `--mit-mode` to an MJLab task to command five leg angles and two wheel torques. The simulated motor controllers use [shared MIT settings](config/robot.json). Start a separate experiment with fresh weights or a compatible MIT checkpoint. See [MIT examples and checkpoint compatibility](modes/stand_mit/README.md).

## Scenarios and documentation

| Goal | Guide |
| --- | --- |
| Train balance and recovery over a longer run | [Stand training and checkpoints](docs/NEURAL_CONTROL.md#recurrent-transformer-for-standing) |
| Reach a point or chase a moving target | [ReachPoint](modes/reach_point_terrain/scenario.json) · [FollowPoint](modes/follow_point_terrain/scenario.json) |
| Measure physics performance | [MuJoCo GPU profiles](docs/MUJOCO_GPU.md) |
| Evaluate a policy or export ONNX | [Neural control](docs/NEURAL_CONTROL.md#native-windows-mjlab-training) |
| Design a course | [Scenario format](docs/SCENARIO_DSL.md) · [Example courses](config/scenarios/courses) |
| Inspect joints and sensors | [MuJoCo model](docs/MUJOCO_MODEL.md) · [Camera and lidar](docs/CAMERA_AND_LIDAR.md) |
| Trace a command to wheel torque | [Architecture](docs/ARCHITECTURE.md) · [Control flow](docs/CONTROL_FLOW.md) |
