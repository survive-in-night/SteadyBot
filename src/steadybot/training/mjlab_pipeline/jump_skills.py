"""Jump MIT curriculum. Rates count resolved trials, including falls and skipped jumps."""

TASKS = (
    "Stand",
    "Crouch",
    "Extend",
    "Drive",
    "Jump",
    "Moving jump",
    "Brake / turn",
    "ReachPoint",
    "FollowPoint",
    "Get up",
)
EXTRA = ("maneuver", "reach", "follow")

SKILLS = ("stand", "crouch", "extend", "drive", "return", "landing", "accuracy")
THRESHOLDS = (0.90, 0.80, 0.80, 0.0, 0.85, 0.60, 0.60)
# Stand, crouch, extend, drive, stationary and moving jumps.
MIX = (
    (80, 0, 0, 20, 0, 0),
    (30, 30, 20, 20, 0, 0),
    (25, 20, 15, 10, 30, 0),
    (20, 15, 10, 10, 45, 0),
    (20, 15, 10, 10, 25, 20),
)


class Skills:
    def __init__(self):
        self.level = 1
        self.rates = [-1.0] * len(SKILLS)
        self.best = [0.0] * 5
        self.previous = [-1.0] * 5
        self.boost = [0.0] * 5
        self.streak = 0

    def restore(self, state, heights_changed):
        # Keep unrelated history and the current stage across a posture recalibration.
        self.level = state["level"]
        self.streak = 0 if heights_changed else state["streak"]
        for key in ("rates", "best", "previous", "boost"):
            values = getattr(self, key)
            for i, value in enumerate(state[key]):
                if not heights_changed or SKILLS[i] in ("drive", "landing", "accuracy"):
                    values[i] = value

    def mix(self):
        weights = list(MIX[self.level - 1])
        available = max(0, sum(weights[4:]) - 10)
        for i in sorted(range(5), key=lambda k: self.rates[k] - self.best[k]):
            extra = min(available, self.boost[i])
            if not extra:
                continue
            weights[0 if i == 4 else i] += extra
            available -= extra
            for k in (4, 5):
                take = min(weights[k], extra)
                weights[k] -= take
                extra -= take
        return weights

    def observe(self, hits, trials):
        # Sparse return trials may be absent from an entire 9.6 s window.
        # Missing measurements neither certify a new stage nor imply failure.
        for i, n in enumerate(trials):
            if n < 16:
                continue
            rate = self.rates[i] = hits[i] / n
            if i >= 5:
                continue
            prev = self.previous[i]
            self.best[i] = max(self.best[i], min(prev, rate))
            floor = self.best[i] - 0.10
            if prev >= 0 and max(prev, rate) < floor:
                self.boost[i] = 10
            elif rate >= floor:
                self.boost[i] = max(0, self.boost[i] - 2)
            self.previous[i] = rate
        required = {1: (0,), 2: (0, 1, 2, 4), 3: (0, 1, 2, 4, 5), 4: (0, 1, 2, 4, 5, 6)}
        if self.level == 5:
            return
        keys = required[self.level]
        if any(self.boost) or any(self.rates[i] < THRESHOLDS[i] for i in keys):
            self.streak = 0
        elif all(trials[i] >= 16 for i in keys):
            self.streak += 1
            if self.streak >= 2:
                self.level += 1
                self.streak = 0


WEIGHTS = {
    "height": 3,
    "level": 1.5,
    "support": 0.5,
    "travel": 1,
    "reach": 0.5,
    "wobble": 1,
    "preload": 0.5,
    "push": 0.75,
    "launch": 1.5,
    "apex": 2,
    "jump_height": 0.0,
    "shortfall": 0.0,
    "soft": 1.5,
    "landing": 3,
    "miss": 1,
    "idle": 1.5,
    "fall": 8,
    # Defaults reproduce the rewards in older saved scenarios.
    "stand_spin": 1.5,
    "stand_drift": 1.0,
    "stand_roll": 6.0,
    "stand_pitch": 2.0,
    "moving_pitch": 2.0,
    "stand_credit_power": 1.0,
    "spin": 1.5,
    "drift": 1.0,
}

WEIGHTS.update(
    {
        "height_fine_m": 0.009,
        "height_wide_m": 0.03,
        "height_progress": 4.0,
        "height_error": 1.0,
        "drive_height": 1.0,
        "drive_balance": 1.0,
        "speed_match": 2.5,
        "direction": 1.5,
        "ignore": 2.0,
        "reverse": 2.0,
        "entry": 0.4,
        "exit": 0.4,
        "approach": 1.0,
        "zone": 0.03,
        "stall": 0.8,
        "follow_near": 1.0,
    }
)
