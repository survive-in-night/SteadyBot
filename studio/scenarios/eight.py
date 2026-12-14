from math import cos, sin, tau

DURATION = 20


def command(t):
    if t >= 18:
        return 0, 0
    angle = tau * min(t, 18 - t) / 9
    return 0.8 * cos(angle), 0.8 * sin(angle)


def camera(t):
    return -1.57, 1.48, min(8, 2 + t)
