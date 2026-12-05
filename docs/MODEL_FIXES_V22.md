# Model fixes in v22

## Knee reversed

Nominal chain changed from:

```text
upper -50 deg
knee relative +100 deg
```

to:

```text
upper +50 deg
knee relative -100 deg
```

so the knee points rearward.

## COM re-trimmed after knee reversal

Reversing both 60 g upper/lower links mirrors their X mass moment. Keeping the
old base inertial offset would move total COM roughly 11.6 mm behind the wheel
axle. Therefore the base inertial X offset is mirrored from -8.75 mm to +8.75
mm. Static geometry tests require total COM projection to remain within 1 mm of
the axle.

## Initial contact

The base start height is lowered from 0.212 m to 0.20856 m so the neutral wheel
radius starts approximately on the ground instead of dropping several
millimeters before the first control transient.

## Joint dynamics

v21 used one default damping/armature value for wheel, hip and knee joints.
v22 gives the direct-drive wheels lower passive damping/armature than leg
joints. This avoids treating physically different actuator families as the same
passive joint.
