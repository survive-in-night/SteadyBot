# Clear ramp lane — revision 26

The previous scene placed two box obstacles at X positions before the ramp.
Their Y extents could overlap the wheel path.

v26 makes the direct forward lane intentionally clear:

```text
spawn
  |
  |   EMPTY CENTER LANE
  |
  v
jump ramp at X = 2.85 m
  |
  v
test boxes only AFTER the ramp
```

The boxes are now around:

```text
low box:  X=4.55 m, Y=+0.50 m
tall box: X=5.15 m, Y=-0.50 m
```

so they are both after the jump and outside the central driving corridor.

The ramp remains a real static collision box with an 8 degree incline.  No
scripted lift, teleport, or hidden force is used.
