# v19: fixed-upright whole-body control

The body pitch reference is always `0 rad`.

There is no `speed -> target pitch` path.

```
body pitch + gyro -> wheel pitch PD -> wheel torque
body pitch + gyro -> leg pitch PD   -> auxiliary axle shift

position error -> position P -> desired speed
speed error    -> speed P    -> translation axle shift

(attitude shift + translation shift)
        -> exact 2-link IK at constant axle Z
        -> HIP/Knee targets
        -> HIP/Knee PD
        -> physical torques
```

Translation/yaw are lower-priority tasks. If body pitch grows, their authority
is smoothly reduced while pitch loops remain active.
