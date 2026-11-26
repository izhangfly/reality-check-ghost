import numpy as np

from rc.policy.geoaac import (geoaac_horizon, geometric_profile, horizon_from_profile, motion_lower_bound,
                              stage_weights)


def test_stage_weights_mean_one_and_emphasise_middle():
    w = stage_weights(10)
    assert len(w) == 9 and abs(w.mean() - 1) < 1e-9
    assert w[2] > w[-1]                              # late transitions suppressed most


def test_profile_grows_where_trajectory_is_unstable():
    rng = np.random.default_rng(0)
    T, H, D = 10, 16, 7
    v = np.ones((T, H, D))
    v[:, 8:] += rng.normal(0, 2.0, (T, 8, D))      # second half of the chunk changes a lot across denoising
    U = geometric_profile(v)
    assert U[12] > U[4]
    k50, F = horizon_from_profile(U)
    assert 8 <= k50 <= 12                            # boundary where instability starts
    assert F[0] == 0 and abs(F[-1] - 1) < 1e-9


def test_no_growth_means_full_horizon():
    U = np.linspace(1.0, 0.5, 16)                    # decreasing: no evidence for early truncation
    assert horizon_from_profile(U)[0] == 16


def test_motion_bound_and_combination():
    still = np.zeros((16, 7))
    moving = np.cumsum(np.full((16, 7), 0.05), axis=0)
    assert motion_lower_bound(still, 16, k_min=2) == 16          # tiny motion keeps the full chunk
    assert motion_lower_bound(moving, 16, k_min=2) == 2
    rng = np.random.default_rng(1)
    v = np.ones((10, 16, 7)); v[:, 5:] += rng.normal(0, 3.0, (10, 11, 7))
    out = geoaac_horizon(v, moving, k_min=2)
    assert out["k"] == max(out["k50"], out["k_motion"]) and 1 <= out["k"] <= 16
