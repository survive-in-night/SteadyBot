# What actually failed in the 2026-08-20 v26 run

The new CSV changes the diagnosis.

## The ramp is not the primary failure

In the longest clean episode the commanded speed reaches about 1 m/s and the
MuJoCo diagnostic ground-truth distance passes through the ramp region while
the chassis remains stable.

Approximate integrated forward distance in that episode:

```text
t≈9.8 s   x≈2.26 m
t≈10.0 s  x≈2.46 m
t≈10.5 s  x≈2.97 m
t≈11.0 s  x≈3.48 m
t≈11.3 s  x≈3.79 m
```

The ramp spans roughly x=2.3..3.4 m.

The catastrophic transient starts later, when the user command is reduced:

```text
1.0 -> 0.9 -> 0.8 -> 0.7 -> 0.6 m/s
```

So v27 treats acceleration/deceleration reversal as a first-class commissioning
scenario instead of over-tuning to the ramp.

## First broken state: support geometry

Just before failure the v26 log shows a healthy braking support shift around
+14..16 mm.

Then, while the requested support changes sign/magnitude, the old angle-IK
servo overshoots:

```text
target support   ≈ +17.6 mm
measured support ≈  -1.8 mm

50 ms later:

target support   ≈ +16.2 mm
measured support ≈ +44.6 mm
```

At the same time the HIP moves to the opposite side of its requested angle.

This happens before the huge speed-estimator spike.

## Second failure: rolling estimator amplification

Once the leg geometry and wheel contact become violent, the rolling-assumption
encoder estimator is no longer a chassis-speed sensor.

The estimate later jumps to several m/s while MuJoCo ground-truth chassis
velocity is near zero.

v27 therefore:
- controls the leg in Cartesian task space with damping;
- limits the support target in metres;
- treats rolling velocity as a confidence-weighted measurement;
- acceleration-bounds encoder corrections.

## v26 support-readiness bug

v26 contained:

```python
if abs(target_shift) < 0.5 mm:
    readiness = 1
```

That is wrong if the target has just crossed zero while the physical support is
still centimetres away.

v27 evaluates the measured support error even when the target is zero.
