# Cartesian wheel-leg suspension — v27

Automatic HIP/Knee control is no longer:

```text
support X
 -> inverse kinematics
 -> HIP angle target
 -> Knee angle target
 -> joint position PD
```

That structure can be soft in stiffness but still under-damped in the task
that matters: wheel-support position.

v27 uses a virtual Cartesian suspension:

```text
desired support X ----+
                      |
current X, Xdot -------+--> Fx = Kx*ex - Dx*xdot
                      |
neutral axle Z -------+
                      |
current Z, Zdot -------+--> Fz = Kz*ez - Dz*zdot
                              |
                              v
                           J^T F
                              +
                    load/gravity feed-forward
                              +
                    direct joint-rate damping
                              +
                      software soft stops
                              |
                              v
                        torque envelope
```

The vertical task is deliberately compliant.  On a ramp or edge, Knee can
absorb vertical motion instead of being forced to reproduce an exact IK angle.

Seed values:

```text
Kx = 240 N/m
Dx = 18 N*s/m

Kz = 340 N/m
Dz = 24 N*s/m
```

Software soft stops begin before the MJCF hard limits:

```text
HIP  ±16 deg    (MJCF hard range ±20 deg)
KNEE ±22 deg    (MJCF hard range ±26 deg)
```

The existing normal/hard torque envelope remains:

```text
HIP  normal 1.35 Nm, hard max 4.0 Nm
KNEE normal 1.65 Nm, hard max 4.0 Nm
```
