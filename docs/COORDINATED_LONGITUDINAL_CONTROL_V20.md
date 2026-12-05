# Coordinated longitudinal control — v20

## Why v19 could move but still fail to stop

v19 used roughly:

```text
speed error -> HIP/Knee axle shift
pitch error -> wheel torque
```

Those are two independent controllers acting on strongly coupled dynamics.
Moving the axle makes the body/wheels react, while the wheel pitch loop can
immediately counteract that reaction. The legs therefore did not have a clean
way to create a sustained braking ground force.

## v20 uses one acceleration task

```text
user speed
   -> jerk-limited reference
   -> Position P
   -> Velocity P
   -> desired longitudinal acceleration
```

The desired acceleration is allocated simultaneously:

```text
                         desired acceleration
                            /          \
                           /            \
                          v              v
                    wheel force       ZMP shift
                    feed-forward      feed-forward
                          |              |
                          v              v
                    wheel torque      HIP/Knee IK
```

### Wheel force

For total mass `m`, wheel radius `r` and desired acceleration `a`:

```text
F_x ~= m a
wheel torque per wheel ~= F_x r / 2
```

This is the actual longitudinal force used to accelerate or brake.

### Leg compensation

To avoid using body pitch as the acceleration command, the support/axle line is
shifted relative to the body approximately as:

```text
x_axle ~= - h a / g
```

where `h` is total COM height above the wheel axle.

For this MJCF:

```text
mass ~= 1.590 kg
COM height above axle ~= 107.8 mm
```

The values are measured from MJCF at startup, not trusted from a stale JSON.

Example:

```text
forward acceleration a > 0
  -> wheel torque forward
  -> axle shifts backward relative to body

forward braking a < 0
  -> wheel torque backward
  -> axle shifts forward relative to body
```

This is the missing coordination from v19.

## Stop reference is a trajectory, not an impossible step

When Space changes requested velocity to zero, v20 does not demand an
instantaneous zero speed.

It generates an S-like bounded trajectory using:

```text
max acceleration
max deceleration
max jerk
```

`x_ref` is integrated while `v_ref` decelerates, therefore the chosen stop
position is physically reachable. Once `v_ref` reaches zero, `x_ref` becomes
the hold position.

## Priority

Wheel pitch PD has first claim on wheel torque.

Motion torque receives only the remaining common-torque headroom.
Yaw receives only the remaining differential-torque headroom after that.

So aggressive drive/turn commands cannot silently steal the torque needed to
keep the body upright.
