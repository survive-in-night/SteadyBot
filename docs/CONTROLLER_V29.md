# SteadyBot controller v29

## Why the v28 loops were replaced

The old ground controller independently generated wheel torque from pitch PID,
velocity PI and support-readiness gating. In STOP log windows the pitch and
longitudinal terms had opposite signs for 79–100% of samples. The gate could
reduce braking authority to 8%, while autotune mostly rewarded instantaneous
velocity error. That combination produced slow stops and biased tuning toward
large gains.

V29 uses one physical wheeled-inverted-pendulum LQI law for sagittal ground
dynamics. This follows the experimentally demonstrated structure used by
[Ascento](https://arxiv.org/abs/2005.11435) and its later
[LQR-assisted whole-body controller](https://www.research-collection.ethz.ch/items/d6968a77-3e79-498e-9c14-b3bef62c9cdf).
[Upkie](https://github.com/upkie/upkie) provides another real/simulation system
using model-based state feedback with IMU and encoder estimation.

## Ground feedback

State, in SI units:

`x = [pitch rad, pitch_rate rad/s, velocity_error m/s, integral_error m]`

The reduced model is built from pendulum mass, COM height, pitch inertia,
individual wheel mass/axial inertia and wheel radius. A discrete algebraic
Riccati equation is solved at controller construction. Configuration values are
normalization scales for Q/R, not direct PID gains.

The pitch reference is always zero. A speed command only changes a jerk-limited
velocity reference. DRIVE, BRAKE and HOLD are retained above the LQI:

- BRAKE has no position feedback and follows a bounded deceleration profile;
- HOLD is entered only after measured speed and reference speed are both small;
- the actual encoder-odometry stop point is captured, then position feedback is
  allowed to make a bounded velocity correction;
- the constant-disturbance integral is retained across DRIVE/BRAKE/HOLD so a
  grade estimate is not discarded when the robot starts moving.

Telemetry decomposes the single state law into attitude (pitch and pitch rate),
longitudinal (velocity, disturbance integral and acceleration feed-forward),
requested common torque and saturated common torque. Opposite signs between
linear terms are possible in a non-minimum-phase pendulum; unlike v28, they are
not separately tuned controllers fighting for the actuator.

## Compliant legs and slope equilibrium

HIP and Knee remain torque motors. The task-space controller uses `J^T F`,
vertical load/gravity compensation, joint damping and soft stops. The corrected
pitch-assist sign moves the axle to oppose body pitch. Requested acceleration
uses the ZMP approximation `shift = -h*a/g`. A persistent wheel disturbance
also creates a coordinated support shift with units m/Nm. For a 10 degree
grade, v29 converges near 0.102 Nm per wheel and 18 mm axle shift.

The model hard limit is 4.0 Nm. Normal envelopes are 1.35 Nm HIP and 1.65 Nm
Knee. FALLEN mode limits either leg motor to 0.25 Nm and commands zero wheel
torque.

## Safety and data boundary

ACTIVE latches to FALLEN after pitch exceeds 35 degrees or roll exceeds 45
degrees for 0.10 s. It never automatically returns to ACTIVE. A reset is
required.

The interactive application passes `RuntimeRobotState` to the controller. It
contains only IMU/orientation and HIP/Knee/wheel encoder position/velocity.
MuJoCo base position and velocity remain in the simulation sample used by CSV
telemetry and offline validation.

Run deterministic validation with:

```text
steadybot-validate --suite all
```

The incline model is changed before simulation time zero. Rollouts do not edit
qpos/qvel after start, apply hidden forces, use contact truth in feedback or
enable noslip constraints.
