# Spring paws

![The MuJoCo robot standing on two paws and an enlarged paw with and without load](images/spring-paws.png)

## Hardware

The paw base is rigidly attached to the shank in place of the wheel axle. There is no ankle motor. Each paw has three independent hinge joints with torsion springs. One points forward and two point diagonally back at ±120°. Contact with the floor straightens each toe independently.

Edit [paws.json](../config/paws.json) for the hub, post, links, pads, masses, friction, hinge travel, damping and spring stiffness. Lengths are in metres, angles in degrees and masses in kilograms. The post length is calculated to keep all six pads tangent to the floor at the nominal standing height. The forward axis is +X.

| Setting | Initial value |
|---|---:|
| Hub radius | 24 mm |
| Toe hinge to pad centre | 63 mm |
| Pad radius | 11 mm |
| Spring neutral angle | 25° below the hub |
| Hinge travel | 0° to 40° |
| Stiffness | 0.19 N·m/rad |
| Damping | 0.006 N·m·s/rad |

The spring neutral angle is the zero-torque reference. In the illustrated fixture, gravity pulls the suspended toes slightly farther down. The load test locks the six motor joints and leaves vertical translation free. MuJoCo joint limits are compliant. Small excursions past the stops are possible.

The paw variant limits inward hip roll to 6° and knee flexion to −35° to keep the inner toes clear of each other and the chassis. [robot.json](../config/robot.json) supplies the remaining chassis, leg and drive parameters. The neutral knee target includes a 1.1 N·m preload divided by the nominal position gain. Tune this in the [training profile](../modes/universal_c/paws_training.json) when changing the mass. These values are simulation assumptions.

## Sensor and action contract

Only the body carries an accelerometer and a gyroscope. The policy receives 30 scalar inputs at 50 Hz.

| Offsets | Contents |
|---|---|
| 0–5 | Body IMU, local acceleration then angular velocity |
| 6–23 | Six triples of motor angle, angular velocity and previous normalized command, paired left then right for hip, knee and hip roll |
| 24–26 | Body-frame radar XY and confidence, all zero when unavailable |
| 27–29 | Requested forward and lateral speeds and standing height |

Each of eight tokens has a separate input MLP with a 32-unit hidden layer and a 16-unit output. One token encodes the IMU, six encode the motor triples and one combines radar and the command. The recurrent Universal C blocks and velocity prediction head follow. The critic has 12 additional simulation-only channels. Neither toe angles nor contacts enter the actor.

The six actions are ordered hip, knee and roll for the left side, then for the right side. The policy samples Gaussian actions and applies tanh before the delayed MIT position targets. The simulator evaluates torque at 500 Hz with gain variation, current, speed, power, slew and torque limits. The toes move solely through spring, damping, gravity and contact forces.

For a separate eight-motor body-IMU asset use `make_spec(feet=False)` in [paw_model.py](../src/steadybot/training/mjlab_pipeline/paw_model.py). The matching `BodyIMUUniversal` accepts 36 channels. The original wheel tasks retain their 60-channel profiles for checkpoint compatibility.

## Run

From the repository root in the training environment, start a fresh run with the following PowerShell commands.

```powershell
$env:PYTHONPATH = "$PWD\src"
python -u -m steadybot.entrypoints.train_paws --port 8082
```

[Viser](http://localhost:8082) runs in a separate process. Select a world to see toe angles and contacts, body IMU, radar, motor commands and the delayed targets. During a PPO update the simulation pauses at its last sampled pose. The parent trainer restarts an exited viewer.

The default run starts from random weights with 16,384 robots, 96 steps per rollout, four PPO epochs subject to the KL guard, 256 minibatches, INT8 quantization-aware training and mixed BF16. The cosine learning rate runs from 0.000016 to 0.0000008 over 10,000 updates. The profile uses flat terrain throughout.

| Updates | Task |
|---|---|
| 1–150 | Stand near the start with both paws supporting the body |
| 151–3,500 | Walk forward. The speed cap rises from 0.10 to 0.80 m/s |
| 3,501–10,000 | Walk at varied speeds up to 0.80 m/s |

During Walk, each reset draws a 15% chance of Stand to retain balance. Other episodes request 50–100% of the current speed cap with a command ramp of 0.6 m/s². The rewards combine posture, velocity tracking, foot clearance, alternating landings, support, slip, effort and command smoothness. The speed cap is a training target.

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
