# Why v22 still did not stop

The supplied v22 log exposes a very specific static-load problem.

At about 5 seconds, while commanded speed is zero, v22 has approximately:

```text
position hold asks for +0.0435 m/s
velocity torque        +0.03045 Nm
attitude torque        -0.03045 Nm
common wheel torque     ~0
pitch                   -0.116 deg
```

So a tiny body-angle bias cancels the translation controller.

More importantly, the requested and measured knee are separated by about
0.0671 rad = 3.85 deg while the knee PD outputs about +0.470 Nm.

With Kp=7 Nm/rad:

```text
7 * 0.0671 = 0.470 Nm
```

That is not a tracking transient.  The P error is being used as a static spring
to carry the robot weight.

For the actual v22 geometry and masses, the v23 rigid-body statics predict at
neutral pose:

```text
HIP  feed-forward ≈ +0.045 Nm
Knee feed-forward ≈ +0.462 Nm
```

which almost exactly matches the persistent v22 PD torques.  v23 therefore
moves these torques into an explicit model-based feed-forward and lets PD
correct only residual angle error.

A second v22 mismatch was dimensional.  A 0.9 m/s stop with Kv=0.7 Nm/(m/s)
could request ~0.63 Nm per wheel.  Interpreted as traction on a 1.59 kg robot
with 75 mm wheels, that corresponds to more than 10 m/s^2, while leg support
compensation was clipped around 2 m/s^2.  The attitude controller necessarily
fought the wheel command.

v23 instead plans acceleration first and derives BOTH wheel torque and support
shift from that one acceleration.
