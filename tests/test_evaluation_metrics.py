import numpy as np

from steadybot.training.evaluation_metrics import consecutive_stable_steps


def test_stable_time_cannot_bridge_a_reset_into_an_upright_spawn():
    counts = np.array([1249, 1249, 10])
    result = consecutive_stable_steps(
        counts, np.array([True, True, False]), np.array([True, False, False])
    )
    np.testing.assert_array_equal(result, [0, 1250, 0])
    result = consecutive_stable_steps(
        result, np.ones(3, dtype=bool), np.zeros(3, dtype=bool)
    )
    np.testing.assert_array_equal(result, [1, 1251, 1])
