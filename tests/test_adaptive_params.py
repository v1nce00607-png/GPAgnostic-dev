import math, numpy as np
from grasp_planner.adaptive_params import *

def test_robust_sigma_ignores_outliers():
    r = np.random.default_rng(0).normal(0, .003, 20000); r[:200] += .5
    assert abs(robust_sigma(r) - .003) < 2e-4

def test_ransac_trials_known_values():
    assert ransac_trials(.5)[0] == 52 and ransac_trials(.3)[0] == 253

def test_radius_threshold_false_flag_rate():
    lam = 30.; n, _ = radius_min_neighbors(lam, .01)
    assert poisson_cdf(n - 1, lam) <= .01 < poisson_cdf(n, lam)

def test_env_min_voxels_monotone_and_alpha():
    n1 = env_min_voxels(.5)[0]; n2 = env_min_voxels(3.)[0]
    assert n2 > n1 and 1 - poisson_cdf(n2 - 1, 3.) <= .01

def test_min_views():
    assert min_views(.2, .01)[0] == 3 and min_views(.5, .01)[0] == 7

def test_budget_random_part_averages_systematic_does_not():
    a = error_budget(.003, 1, 0., .003)[0]; b = error_budget(.003, 100, 0., .003)[0]; c = error_budget(.003, 100, .002, .003)[0]
    assert b < a and c > b

def test_voxel_bounds_and_depth_jump():
    (lo, hi), _ = voxel_bounds(4, .5, 640., .012); assert abs(lo - .003125) < 1e-9 and hi == .003
    assert depth_jump(.003, .5, 640., 70)[0] > 2 * math.sqrt(2) * .003
