# Active HIP/Knee balance — v16

## Why use the legs at all?

The wheels remain the fastest stabilizer:

```text
pitch error + gyro
        ↓
wheel gyro-PD
        ↓
common wheel torque
```

But the two-link legs can also move the wheel axle relative to the chassis.

For a forward fall:

```text
      COM
       \
        \ body falling forward

HIP/KNEE move wheel axle forward:
                    O  ->

```

This puts the support line closer under the center of mass and reduces how much
work must be done only by wheel acceleration.

## Virtual axle-shift PD

The leg controller does not directly say:

```text
hip = -5 degrees
knee = -2 degrees
```

First it calculates a physically meaningful virtual command:

```text
target pitch
measured pitch
gyro pitch rate
       │
       ▼
AxleShift PD
       │
       ▼
desired wheel-axle horizontal shift [meters]
```

Default:

```text
Kp = 0.095 m/rad
Ki = 0
Kd = 0.010 m/(rad/s)
max |shift| = 18 mm
```

## How axle shift becomes hip/knee motion

At neutral pose:

```text
upper link absolute angle = -50 deg
lower link absolute angle = +50 deg
```

For a two-link chain:

```text
x =
    -L1 sin(theta1)
    -L2 sin(theta2)
```

The horizontal Jacobian is:

```text
J = [ dx/dhip , dx/dknee ]
```

v16 uses a minimum-norm pseudo-inverse:

```text
dq = J^T / (J J^T) * dx
```

Therefore HIP and Knee both participate with correct signs instead of manually
guessing them.

## Limits

Hard MuJoCo joint stops:

```text
HIP  = ±20 deg
KNEE = ±26 deg
```

Software controller target limits:

```text
HIP  = ±18 deg
KNEE = ±24 deg
```

Keyboard manual limits are even narrower:

```text
HIP  = ±16 deg
KNEE = ±22 deg
```

The automatic balance correction itself is small:

```text
HIP correction  <= ±8 deg
KNEE correction <= ±4.5 deg
```

## Still real physics

The leg balance controller only changes target angles.

Those targets enter ordinary hip/knee joint PD controllers:

```text
target angle
    ↓
joint PD
    ↓
motor torque
    ↓
data.ctrl
    ↓
mujoco.mj_step()
```

No body qpos is edited.
