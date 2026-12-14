"""Four equal commands; the real path reveals the controller's inertia."""

DURATION = 22


def command(t):
    sides = [(0.8, 0), (0, 0.8), (-0.8, 0), (0, -0.8)]
    return sides[int(t / 4.8)] if t < 19.2 else (0, 0)


def camera(t):
    return -1.571, 1.54, min(12, 2 + t * 0.6)
