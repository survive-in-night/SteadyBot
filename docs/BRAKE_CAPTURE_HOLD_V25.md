# DRIVE -> BRAKE -> HOLD

This is the v25 longitudinal state machine.

## DRIVE

```text
user velocity
      |
      v
jerk-limited v_ref
      |
      v
velocity acceleration PI
      |
      v
support-first wheel + HIP/Knee coordination
```

No position feedback acts.

## BRAKE

Triggered when the user command changes from nonzero speed to zero.

Immediately:

```text
v_ref = measured physical velocity
a_ref = 0
position feedback = OFF
```

Then jerk-limited deceleration drives `v_ref` to zero.

The robot is judged stopped only when:

```text
|measured speed| <= capture threshold
AND
|v_ref| <= reference threshold
```

for a short dwell time.

## HOLD

At that moment:

```text
hold_position = CURRENT measured odometry
```

The target is then frozen.

Position feedback is used only to remove later drift or external disturbance.

This matches the practical meaning of a Stop command better than requiring the
robot to reverse after braking just because the physical stopping distance was
longer than a theoretical prediction.
