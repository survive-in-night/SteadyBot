# Support-first coordination — v24

For an upright wheel-legged robot the wheel should not apply a large
longitudinal force before the articulated support geometry needed for that
acceleration exists.

v24 uses:

```text
velocity error
    |
    v
desired acceleration
    |
    +------------------------------+
    |                              |
    v                              v
required support shift         wait/gate
    |                              |
    v                              |
HIP/Knee target                    |
    |                              |
measured support geometry ---------+
                                   |
                                   v
                         supported wheel acceleration
                                   |
                                   v
                              wheel torque
```

The physical quasi-static support target is:

```text
x_support = -h * a / g
```

with a small bounded model scale around 1.0.

## Residual attitude trim

If the body still needs a persistent attitude wheel torque which opposes
longitudinal motion, v24 does not simply increase the competing wheel torque.

Instead it slowly adjusts support geometry:

```text
support trim += Ktrim * attitude wheel torque
```

This is real-robot transferable because it uses only:
- IMU-derived attitude feedback,
- the controller's own wheel torque,
- joint encoder geometry.

No MuJoCo-only contact force or body teleport is used.

## Why this is more responsive

The command trajectory is faster than the tuned v23 profile:

```text
max acceleration = 0.85 m/s²
max deceleration = 1.25 m/s²
max jerk         = 8.0 m/s³
```

But wheel force is applied only as fast as the HIP/Knee geometry can support it.
So responsiveness no longer has to be purchased by accepting large body tilt.
