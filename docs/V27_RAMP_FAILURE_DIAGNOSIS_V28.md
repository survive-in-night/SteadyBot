# v27 ramp failure — diagnosis from sim_20260820_132408.csv

The important result is that the robot did **not** fail while climbing the
8-degree ramp.

The MJCF ramp is one tilted box:

```text
center X = 2.85 m
half length = 0.55 m
angle = 8 deg
```

Its top surface therefore begins at approximately:

```text
X = 2.30285 m
Z = 0.00001 m
```

and ends at:

```text
X = 3.39214 m
Z = 0.15310 m
```

So the object is a real jump ramp with a 153 mm high cliff at its far edge.

Integrating the simulation ground-truth longitudinal velocity from the
uploaded CSV gives the following first-pass locations:

```text
ramp low edge   t ~= 7.17 s
ramp center     t ~= 7.81 s
ramp high edge  t ~= 8.59 s
```

At the high edge v27 is still healthy:

```text
v_ground_truth ~= 0.605 m/s
v_estimated    ~= 0.629 m/s
pitch          ~= 0.41 deg
leg X error    ~= 1.18 mm
leg Z error    ~= -0.88 mm
encoder conf   = 1.0
```

Immediately after the high edge the leg first unloads/extends:

```text
t ~= 8.66 s: Z error  +4.6 mm
t ~= 8.71 s: Z error  +9.3 mm
t ~= 8.76 s: Z error +12.3 mm
```

Then the landing/compression event starts:

```text
t ~= 8.81 s: Z error   +4.9 mm
t ~= 8.83 s: Z error  -26.5 mm
t ~= 8.84 s: Z error  -40.6 mm
```

Only after that does rolling wheel velocity become a poor chassis-velocity
measurement.

A simple ballistic sanity check agrees with the CSV.  At the high edge:

```text
v ~= 0.605 m/s
vertical component ~= 0.084 m/s
height ~= 0.153 m
```

Ideal ballistic flight to the floor is roughly:

```text
time       ~= 0.185 s
horizontal ~= 0.111 m
landing X  ~= 3.503 m
```

The CSV first reaches X ~= 3.50 m around t ~= 8.76 s, exactly in the interval
where extension grows and shortly before the large landing compression.

## Structural v27 errors exposed by the jump

### 1. Ground dynamics were assumed continuously

The v27 wheel controller had no explicit contact phase.  It continued to
interpret longitudinal commands using ground-traction logic through the
free-flight/landing transition.

### 2. Load feed-forward assumed a supported base

The leg feed-forward always included the modeled wheel-ground reaction and
fixed-base gravity compensation.  Those assumptions are invalid during
ballistic free flight.

### 3. Velocity prediction used commanded wheel acceleration

v27 predicted:

```text
v[k+1] = v[k] + a_commanded_wheel * dt
```

In flight wheel torque mostly changes wheel angular momentum; it does not
produce the same chassis translation as on the ground.

### 4. The tuner could claim VALIDATED after Stage 1 entirely failed

The uploaded commissioning output showed every wheel-attitude candidate as
FAIL, but tuning continued.  Final validation did not include that stage.

v28 changes all four points rather than increasing the old gains.
