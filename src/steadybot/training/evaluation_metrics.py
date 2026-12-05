"""Episode-safe streaming metrics shared by headless evaluation tools."""

from __future__ import annotations


def consecutive_stable_steps(previous, stable, terminated):
    """Count consecutive valid samples, never joining two reset episodes.

    Inputs are equally shaped integer/boolean arrays or tensors. Multiplication
    keeps this helper independent of the simulation and tensor backend.
    """
    return (previous + 1) * (stable & ~terminated)
