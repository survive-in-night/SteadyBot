# Why the validated v23 profile still did not drive

The uploaded tuned v23 profile contained:

```text
support_shift_scale = 0
pitch-to-axle Kp     = 0
```

So the optimizer had effectively removed HIP/Knee from steady longitudinal
support.

The interactive CSV then showed the consequence.

During a long positive-speed command:

```text
motion wheel torque   ≈ +0.036 Nm
attitude wheel torque ≈ -0.030 Nm
common torque         ≈ +0.0066 Nm
```

The pitch controller cancelled most of the drive torque.

During the long reverse command while the robot was still moving forward:

```text
motion wheel torque   ≈ -0.052 Nm
attitude wheel torque ≈ +0.077 Nm
common torque         ≈ +0.025 Nm
```

So the final wheel command was still FORWARD although the requested velocity
was negative.

This is why no amount of extra velocity PI gain can fix that configuration.

## Why the tuner considered it good

v23 treated stopping quality as a first-class metric but did not impose a hard
minimum drive-response requirement.

A controller which hardly accelerated could therefore obtain a good stop score.

v24 fixes both conditions:

1. automatic support cannot be disabled;
2. a candidate must demonstrate real positive and negative speed tracking
   before its stopping result is considered valid.
