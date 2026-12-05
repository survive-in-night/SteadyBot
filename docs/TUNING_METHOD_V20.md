# Tuning method — v20

The tuner is intentionally staged by physical meaning.

## 1. Wheel attitude PD

Automatic leg shifts, motion force feed-forward and yaw are disabled.
Search only:

```text
wheel pitch Kp
wheel pitch Kd
wheel sign
```

## 2. Leg attitude assistance

Search only:

```text
pitch -> axle Kp
pitch -> axle Kd
leg sign
```

## 3. Re-bootstrap wheel attitude

The leg feedback changed the closed-loop plant, so wheel PD is checked again.

## 4. Physical allocation calibration

Search:

```text
wheel_force_feedforward_scale
zmp_feedforward_scale
```

These are centered around 1.0 because the first estimate comes from actual
model mass, wheel radius and COM height.

## 5. Motion servo

Search:

```text
Position P: x error -> velocity correction
Velocity P: v error -> acceleration correction
```

I and D remain exactly zero.

## 6. Agility envelope

Instead of making PID gains huge to get a faster robot, tune a separate motion
profile:

```text
max acceleration
max deceleration
max jerk
```

This makes "flexibility" and "aggressiveness" explicit and understandable.

## 7. Stop-specific cost

Tuning scenarios contain long zero-speed windows. After a 0.35 s grace period,
residual speed is heavily penalized; after 0.9 s it is penalized even more.
Final validation rejects a stop scenario if the final speed remains above
about 0.055 m/s.

So `steadybot-tune --full` can no longer select a controller that looks stable but
simply keeps rolling forever.


## Explicit actuation-sign calibration

The longitudinal allocation stage searches both physical directions before it
refines gains:

```text
wheel-force sign = +1 / -1
ZMP axle-shift sign = +1 / -1
```

The scale magnitudes are then refined around the model-based value 1.0. This is
important in simulation because a correct analytic formula can still have the
opposite sign after a particular MJCF joint-axis convention is chosen.

The first wheel bootstrap is isolated. After the leg-attitude loop is tuned, a
second wheel bootstrap leaves that loop active, so the selected wheel gains are
checked on the cooperating whole-body controller rather than on an unrelated
wheel-only plant.
