"""Adapt the spring-paw cosine learning rate between PPO updates."""

import math


def cosine_lr(cfg, iteration):
    progress = (iteration - 1) / max(1, cfg["iterations"] - 1)
    return cfg["lr_end"] + (cfg["lr"] - cfg["lr_end"]) * .5 * (1 + math.cos(math.pi * progress))


def _bounded(scale, settings):
    if not math.isfinite(scale):
        return settings["min_scale"]
    return max(settings["min_scale"], min(settings["max_scale"], scale))


def initial_scale(cfg, saved):
    """Restore the decision for the next update, including on a mid-Walk resume."""
    settings = cfg.get("adaptive_lr")
    if not settings:
        return 1.
    if not (0 < settings["low_kl"] < settings["target_kl"] < settings["high_kl"] < math.inf
            and 0 < settings["min_scale"] <= settings["bootstrap_scale"] <= settings["max_scale"] <= 1
            and 0 < settings["decay"] < 1 < settings["growth"] < math.inf):
        raise ValueError("Invalid adaptive learning rate settings")
    if not saved:
        return 1.
    if saved.get("next_lr_scale") is not None:
        return _bounded(saved["next_lr_scale"], settings)
    if saved["iter"] >= cfg["curriculum"]["stand_iterations"]:
        return settings["bootstrap_scale"]
    return 1.


def next_scale(cfg, current, policy_kl, optimizer_steps):
    """Use the host metrics already accumulated by PPO, once per rollout."""
    settings = cfg.get("adaptive_lr")
    if not settings:
        return 1.
    current = _bounded(current, settings)
    if not math.isfinite(policy_kl) or policy_kl < 0:
        return settings["min_scale"]
    # Early stopping can occur even if earlier epochs kept the mean KL low.
    incomplete = optimizer_steps < cfg["epochs"] * cfg["minibatches"]
    if incomplete or policy_kl > settings["high_kl"]:
        factor = settings["decay"]
        if policy_kl > settings["high_kl"]:
            # Locally KL scales approximately with the square of the step.
            # Limit a single spike to two decay steps.
            ratio = math.sqrt(settings["target_kl"] / policy_kl)
            factor = max(factor * factor, min(factor, ratio))
        current *= factor
    elif policy_kl < settings["low_kl"]:
        current *= settings["growth"]
    return _bounded(current, settings)
