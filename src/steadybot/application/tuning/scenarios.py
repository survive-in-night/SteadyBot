"""Short commissioning scenarios for revision 28."""

from steadybot.domain.model import UserCommand


def zero_command(_):
    return UserCommand()


def support_reversal_command(t):
    """Acceleration reversals which exposed the v26/v27 support problem."""
    if t < 0.6:
        speed=0.0
    elif t < 2.4:
        speed=+0.55
    elif t < 3.2:
        speed=+0.30
    elif t < 4.0:
        speed=+0.12
    elif t < 5.1:
        speed=0.0
    elif t < 6.4:
        speed=-0.25
    else:
        speed=0.0
    return UserCommand(forward_speed_m_s=speed)


def drive_tracking_command(t):
    if t < 0.6:
        speed=0.0
    elif t < 2.4:
        speed=+0.45
    elif t < 2.9:
        speed=0.0
    elif t < 4.5:
        speed=-0.35
    else:
        speed=0.0
    return UserCommand(forward_speed_m_s=speed)


def brake_hold_command(t):
    if t < 0.6:
        speed=0.0
    elif t < 2.4:
        speed=+0.48
    elif t < 4.5:
        speed=0.0
    elif t < 6.2:
        speed=-0.36
    else:
        speed=0.0
    return UserCommand(forward_speed_m_s=speed)


def ramp_command(t):
    # Moderate-speed physical jump validation.
    speed=0.0 if t < 0.8 else 0.60
    return UserCommand(forward_speed_m_s=speed)


def ramp_fast_command(t):
    # The uploaded interactive v27 run approached the ramp near the 1 m/s
    # operating envelope. Full validation therefore includes 0.90 m/s.
    speed=0.0 if t < 0.8 else 0.90
    return UserCommand(forward_speed_m_s=speed)
