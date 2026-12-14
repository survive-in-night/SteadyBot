"""One heading. Ramp the strength up and down."""

DURATION = 14
MAX_LENGTH = 1.9
KEYS = [
    (0, 0.30),
    (3, 0.30),
    (5, 1.0),
    (7, 1.0),
    (8.5, MAX_LENGTH),
    (11, MAX_LENGTH),
    (13, 0.30),
    (DURATION, 0.30),
]


def command(t):
    for (a, v), (b, w) in zip(KEYS, KEYS[1:]):
        if t < b:
            return v + (w - v) * (t - a) / (b - a), 0.0
    return KEYS[-1][1], 0.0


def camera(t):
    return -1.5708, 0.63, 1.53
