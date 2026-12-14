"""One turn, a reversal and a stop. Times are simulation seconds."""

DURATION = 12


def command(t):
    if t < 3:
        return 0.85, 0
    if t < 6:
        return 0, 0.85
    if t < 10:
        return 0, -0.85
    return 0, 0


def camera(t):
    # Azimuth, elevation (radians), camera distance (metres).
    return -1.57 + 0.24 * min(t / 3, 1), 0.48 + 0.80 * min(t / 3, 1), 1.65
