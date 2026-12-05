# v23 control intended for hardware transfer

## No simulator-only base velocity in feedback

The control loop no longer uses MuJoCo frame linear velocity.  Forward speed is
estimated from wheel/hip/knee encoders, IMU pitch rate and leg geometry using
the rolling constraint.  MuJoCo base velocity is logged only as a validation
channel.

A real robot should eventually replace this transparent estimator with a
Kalman/EKF state estimator, without changing the controller interface.

## Physical longitudinal command

```text
jerk-limited speed trajectory
       -> a_ref
velocity error
       -> acceleration PI correction
       -> a_cmd

wheel torque per side = m * a_cmd * r / 2
support shift          = -h * a_cmd / g
```

The two branches cannot silently disagree about desired acceleration.

## Joint load compensation

Each leg receives:

```text
PD tracking correction
+
-J(q)^T [Fx, Fz]
+
segment gravity torque
```

with approximately:

```text
Fx = m*a_cmd/2
Fz = m*g/2
```

This is a model-based feed-forward which uses quantities available on hardware.
No MuJoCo contact force is read.

## Contact model

The model uses Newton + elliptic friction cones and a modest `impratio=2`.
The `noslip` post-solver is deliberately NOT enabled because it would suppress
slip artificially and make simulation-to-hardware transfer less honest.
