# v22 diagnosis and control changes

## Why v21 could not stop reliably

The supplied v21 log contains states where:

```text
velocity error < 0       -> velocity loop asks for braking torque
attitude torque > 0      -> pitch loop asks the wheels to accelerate forward
position torque > 0      -> predicted stop point also asks forward
```

The three terms could therefore partially cancel.

v22 removes direct position-to-torque feedback. Position is only an outer
position-to-velocity loop and is disabled while speed is high.

## One acceleration request for wheels and legs

v21 computed the leg ZMP acceleration from a separate expression. Its sign could
therefore disagree with wheel braking.

v22:

```text
velocity error
    -> wheel translation torque
    -> equivalent longitudinal acceleration
       |                     |
       |                     +-> support/ZMP axle shift -> HIP/Knee
       +-> common wheel torque
```

## Knee participation

Exact constant-height IK made Knee almost static. v22 uses horizontal motion as
the primary task and axle height only as a soft secondary task. Both HIP and
Knee participate.

## Staged tuning

1. Wheel attitude, automatic legs disabled.
2. HIP joint steps with wheel attitude physically stabilizing the torso.
3. Knee joint steps with wheel attitude physically stabilizing the torso.
4. Leg pitch assist.
5. Wheel re-bootstrap.
6. Gentle velocity sign/gain.
7. Coordinated support sign/scale.
8. Low-speed position hold.
9. Coupled refinement + yaw.

The torso is never pinned by direct qpos edits during these stages.
