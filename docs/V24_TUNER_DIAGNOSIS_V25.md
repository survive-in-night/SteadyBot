# What the v24 commissioning output proved

The supplied output exposed three tuner bugs.

## 1. Best failed candidate selection was wrong

Stage 2 printed:

```text
115015.89 FAIL
110016.19 FAIL
110016.29 FAIL
...
selected = 115015.89
```

Stage 3 had the same pattern.

The old `SmallSearch` only replaced a failed candidate if `best is None`, so
the first FAIL remained selected even when later candidates had lower scores.

v25 orders candidates correctly:

```text
PASS always beats FAIL
within PASS: lowest score wins
within FAIL: lowest score wins
```

## 2. Stage dependency was wrong

v24 tried to tune HIP/Knee joint PD using the complete drive+stop evaluator.

But velocity/traction had not been commissioned yet.

Therefore a perfectly reasonable joint controller could FAIL because:
- speed response was poor,
- stop was poor,
- hold was poor.

v25 uses an explicit joint-only scenario while the already tuned wheel attitude
controller dynamically stabilizes the body.

## 3. HOLD was validated on a different problem than final validation

The selected v24 hold candidate passed one short hold scenario, yet final
validation reported:

```text
final speed = 0.043 m/s
hold error  = 0.309 m
```

This means braking itself had almost succeeded.  The stale position target was
the remaining major problem.

v25 does not predict a theoretical fixed stop position.

It uses:

```text
DRIVE -> BRAKE -> HOLD
```

During BRAKE:
- position feedback = 0,
- velocity reference is jerk-limited to zero.

After actual speed and reference speed are both small for a dwell time:
- current odometry is captured,
- that exact physical point becomes the fixed HOLD target.

The robot therefore does not stop and then drive backwards trying to recover
an obsolete theoretical stopping point.
