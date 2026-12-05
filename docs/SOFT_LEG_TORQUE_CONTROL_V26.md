# Soft leg torque control — revision 26

## Why not add a fake torque PID in MuJoCo?

The MJCF uses `motor` actuators in torque mode.  In the ideal simulator the
value written to the actuator is already the applied actuator torque.

A second outer "measured torque PID" without a motor-current/elasticity model
would create artificial dynamics that do not correspond to the planned real
robot.

v26 therefore implements the real transferable hierarchy:

```text
target joint angle
      |
      v
soft impedance PD
      +
model load/gravity feed-forward
      |
      v
requested torque
      |
      v
normal torque limit
      |
      v
torque slew-rate limit
      |
      v
hard max-possible torque
      |
      v
MuJoCo motor / real motor current loop
```

## Two different torque limits

HIP seed:

```text
normal operating limit = 1.35 Nm
max possible           = 4.00 Nm
slew rate              = 12 Nm/s
```

Knee seed:

```text
normal operating limit = 1.65 Nm
max possible           = 4.00 Nm
slew rate              = 14 Nm/s
```

The 4 Nm value matches the MJCF actuator `ctrlrange`.

The controller normally stays inside the smaller limit.  This makes the leg
compliant instead of using the entire motor capability to enforce joint angle.

## Softer impedance

The seed uses approximately:

```text
HIP  Kp=4.2 Kd=0.30
KNEE Kp=4.4 Kd=0.30
```

Static robot weight is still carried mainly by analytic feed-forward, so lower
Kp does not mean the knee must sag several degrees just to generate gravity
torque.

## Real robot mapping

On hardware:

```text
requested torque
    -> torque envelope
    -> motor torque command
    -> motor driver's inner current/FOC loop
```

If a real torque sensor or series elastic actuator is later added, a real
measured-torque loop belongs in the hardware adapter / drive firmware, not in
the MuJoCo rigid-body position controller.
