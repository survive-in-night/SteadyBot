import math

import pytest

from steadybot.training.mjlab_pipeline.paw_lr import cosine_lr, initial_scale, next_scale


@pytest.fixture
def cfg():
    return dict(lr=1.6e-5, lr_end=8e-7, iterations=101, epochs=4, minibatches=256,
                curriculum=dict(stand_iterations=15),
                adaptive_lr=dict(target_kl=.013, low_kl=.009, high_kl=.016, bootstrap_scale=.55,
                                 min_scale=.12, max_scale=1., growth=1.05, decay=.85))


def test_cosine_and_legacy_profile(cfg):
    assert cosine_lr(cfg, 1) == cfg["lr"]
    assert cosine_lr(cfg, 51) == pytest.approx((cfg["lr"] + cfg["lr_end"]) / 2)
    assert cosine_lr(cfg, 101) == cfg["lr_end"]
    del cfg["adaptive_lr"]
    assert initial_scale(cfg, {"iter": 20, "next_lr_scale": .35}) == 1.
    assert next_scale(cfg, .35, .03, 256) == 1.


def test_first_walk_resume_and_checkpoint_round_trip(cfg):
    assert initial_scale(cfg, None) == 1.
    assert initial_scale(cfg, {"iter": 14}) == 1.
    assert initial_scale(cfg, {"iter": 15}) == .55
    scale = next_scale(cfg, .55, .024, 256)
    assert .12 < scale < .55
    assert initial_scale(cfg, {"iter": 16, "next_lr_scale": scale}) == scale
    assert initial_scale(cfg, {"iter": 16, "next_lr_scale": 8.}) == 1.


def test_incomplete_passes_override_even_a_low_mean_kl(cfg):
    for steps in (0, 256, 512, 768, 1023):
        assert next_scale(cfg, .5, .006, steps) == pytest.approx(.5 * .85)
    assert next_scale(cfg, .5, .006, 1024) == pytest.approx(.5 * 1.05)
    assert next_scale(cfg, 1., 0., 1024) == 1.
    for kl in (.009, .013, .016):
        assert next_scale(cfg, .5, kl, 1024) == .5
    assert next_scale(cfg, 1., .02, 1024) == pytest.approx(math.sqrt(.013 / .02))
    assert next_scale(cfg, 1., 100., 1024) == pytest.approx(.85 ** 2)
    assert next_scale(cfg, .12, .03, 256) == .12


def test_nonfinite_and_bad_config(cfg):
    for invalid in (math.inf, -math.inf, math.nan, -.1):
        assert next_scale(cfg, .5, invalid, 1024) == .12
    assert initial_scale(cfg, {"iter": 16, "next_lr_scale": math.nan}) == .12
    cfg["adaptive_lr"]["high_kl"] = .001
    with pytest.raises(ValueError):
        initial_scale(cfg, None)
