# Hip/knee geometry moved closer to chassis

Old mechanism anchor:

```text
left  hip Y = +0.112 m
right hip Y = -0.112 m
```

v16:

```text
left  hip Y = +0.086 m
right hip Y = -0.086 m
```

The visual chassis half-width is about:

```text
0.090 m
```

so the hip pivot is now slightly embedded into / flush with the side shell
instead of floating far outside it.

## Wheel spacing is NOT reduced

The previous absolute wheel centers were:

```text
±0.132 m
```

They remain:

```text
left:
    +0.086 + 0.046 = +0.132 m

right:
    -0.086 - 0.046 = -0.132 m
```

Therefore track width remains:

```text
0.264 m
```

Only the axle spacer became longer.
