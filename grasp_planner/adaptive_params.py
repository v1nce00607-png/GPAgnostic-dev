"""Derived (not hand-picked) filter parameters. Each function returns (value, record); the record
(name, formula, inputs, assumptions) is what the run log stores.
Filter TYPES are unchanged; only how their thresholds are obtained."""
import math
import numpy as np

def _rec(name, value, formula, inputs, assumptions=''):
    return dict(name=name, value=value, formula=formula, inputs=inputs, assumptions=assumptions)

def robust_sigma(residuals):
    """sigma from MAD (insensitive to outliers): 1.4826*median(|r-median(r)|)."""
    r = np.asarray(residuals, float)
    return float(1.4826 * np.median(np.abs(r - np.median(r))))

def error_budget(sigma_z, n_eff, sigma_sys, voxel):
    """Std of a fused voxel centre along one axis. Random depth noise averages over n_eff
    independent views; systematic pose/hand-eye error does not; voxel quantisation adds h^2/12."""
    s = math.sqrt(sigma_z**2 / max(n_eff, 1) + sigma_sys**2 + voxel**2 / 12.)
    return s, _rec('sigma_total_m', s, 'sqrt(sz^2/n + ssys^2 + h^2/12)',
                   dict(sigma_z=sigma_z, n_eff=n_eff, sigma_sys=sigma_sys, voxel=voxel),
                   'views independent (optimistic); ssys from CAD-depth alignment / hand-eye calibration')

def inflation(sigma_total, confidence_sigmas):
    """Collision inflation = k*sigma_total. k is a stated false-negative level (3 -> 0.13 % one-sided)."""
    v = confidence_sigmas * sigma_total
    return v, _rec('inflation_m', v, 'k*sigma_total', dict(k=confidence_sigmas, sigma_total=sigma_total))

def ransac_trials(inlier_ratio, sample_size=3, success_prob=0.999):
    n = math.ceil(math.log(1 - success_prob) / math.log(1 - inlier_ratio**sample_size))
    return n, _rec('ransac_trials', n, 'ln(1-p)/ln(1-w^s)', dict(w=inlier_ratio, s=sample_size, p=success_prob))

def ransac_threshold(sigma, coverage_sigmas=1.96):
    v = coverage_sigmas * sigma
    return v, _rec('ransac_threshold_m', v, 'z*sigma (1-D residual, 95 % -> 1.96)', dict(sigma=sigma))

def poisson_cdf(k, lam):
    return float(sum(math.exp(-lam) * lam**i / math.factorial(i) for i in range(0, int(k) + 1)))

def radius_min_neighbors(lam, alpha=0.01):
    """Largest N with P(Poisson(lam) < N) <= alpha: a genuine surface point (expected lam neighbours
    inside the radius) is falsely flagged with probability <= alpha."""
    n = 0
    while n + 1 <= 10 * max(lam, 1) and poisson_cdf(n, lam) <= alpha:   # P(X<=n)=P(X<n+1)
        n += 1
    return n, _rec('radius_min_neighbors', n, 'max N: P(Pois(lam)<N)<=alpha', dict(lam=lam, alpha=alpha),
                   'local density lam = pi r^2 * rho measured on the support plane')

def expected_neighbors(rho_per_m2, radius):
    return rho_per_m2 * math.pi * radius**2

def env_min_voxels(lam_spurious, alpha=0.01, cap=500):
    """Smallest N with P(Pois(lam_s) >= N) <= alpha: noise alone triggers a collision with prob <= alpha.
    lam_s = spurious occupied voxels per link volume, measured in empty space of the same scan."""
    n = 1
    while n < cap and 1 - poisson_cdf(n - 1, lam_spurious) > alpha:
        n += 1
    return n, _rec('environment_min_occupied_voxels', n, 'min N: P(Pois(lam_s)>=N)<=alpha',
                   dict(lam_spurious=lam_spurious, alpha=alpha),
                   'UPPER bound also needed: N must stay below the voxel count of the thinnest obstacle that matters')

def min_views(p_spurious_per_view, alpha=0.01):
    """Smallest k with p^k <= alpha: a spurious point persists in k views with probability <= alpha."""
    k = max(1, math.ceil(math.log(alpha) / math.log(p_spurious_per_view)))
    return k, _rec('min_views', k, 'ceil(ln a/ln p)', dict(p=p_spurious_per_view, alpha=alpha),
                   'views treated as independent; correlated neighbouring frames make this optimistic')

def voxel_bounds(stride_px, z_m, fx_px, min_feature_m, features_per_min=4):
    """Lower: sample spacing stride*z/fx (smaller voxels leave holes). Upper: min feature / n."""
    lo = stride_px * z_m / fx_px; hi = min_feature_m / features_per_min
    return (lo, hi), _rec('voxel_bounds_m', (lo, hi), '[stride*z/fx, feature/n]',
                          dict(stride=stride_px, z=z_m, fx=fx_px, feature=min_feature_m, n=features_per_min),
                          'feasible only if lo<=hi; otherwise lower pixel_stride')

def depth_jump(sigma_z, z_m, fx_px, max_slope_deg, window_px=2, k=3.0):
    """Largest depth step between window pixels on a legitimate surface: slope term + k*sqrt2*sigma."""
    p = z_m / fx_px
    v = window_px * p * math.tan(math.radians(max_slope_deg)) + k * math.sqrt(2) * sigma_z
    return v, _rec('depth_jump_m', v, 'w*(z/f)*tan(theta)+k*sqrt2*sigma_z',
                   dict(sigma_z=sigma_z, z=z_m, fx=fx_px, theta=max_slope_deg, w=window_px, k=k))

def friction_angle_deg(mu_min):
    v = math.degrees(math.atan(mu_min))
    return v, _rec('max_contact_angle_deg', v, 'atan(mu_min)', dict(mu_min=mu_min), 'mu measured, lower bound')

class ParamLog:
    def __init__(self): self.items = []
    def add(self, rec): self.items.append(rec); return rec['value']
