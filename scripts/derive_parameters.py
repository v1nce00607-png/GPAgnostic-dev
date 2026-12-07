"""Derive filter parameters from a finished run (reconstruction.npz + filter_evidence.npz).
Read-only. Usage: PYTHONPATH=. python scripts_derive_parameters.py RUN_DIR [--voxel 0.003] [--sigma-sys 0.002]
(place as scripts/derive_parameters.py in the repo)"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from grasp_planner.adaptive_params import robust_sigma, error_budget, ParamLog, ransac_threshold

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run', type=Path)
    ap.add_argument('--voxel', type=float, default=.003); ap.add_argument('--sigma-sys', type=float, default=.002)
    ap.add_argument('--k', type=float, default=3.); ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args(); log = ParamLog()
    r = np.load(a.run / 'reconstruction.npz'); P, L, C, pl = r['points'], r['labels'], r['counts'], r['plane']
    h = P @ pl[:3] + pl[3]; T = (L == 0) & (np.abs(h) < .015) & (C >= 3)
    res = h[T]; s_all = robust_sigma(res)
    # sigma^2(n) = sv^2/n + ssys^2, weighted LSQ on count bins of the table residuals
    edges = [3, 5, 8, 12, 18, 30, 50, 80]; xs, ys, ws = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = T & (C >= lo) & (C < hi)
        if s.sum() > 500: xs.append(1 / np.mean(C[s])); ys.append(robust_sigma(h[s])**2); ws.append(math.sqrt(s.sum()))
    A = np.c_[xs, np.ones(len(xs))]; w = np.array(ws)
    sv2, ss2 = np.linalg.lstsq(A * w[:, None], np.array(ys) * w, rcond=None)[0]
    sv = math.sqrt(max(sv2, 0)); ssys_fit = math.sqrt(max(ss2, 0))
    sig_sys = max(a.sigma_sys, ssys_fit)
    n_eff = float(np.median(C[T]))
    st, rec = error_budget(sv, n_eff, sig_sys, a.voxel); log.add(rec)
    infl_med = a.k * st
    per_n = {int(n): round(a.k * error_budget(sv, n, sig_sys, a.voxel)[0] * 1e3, 2) for n in (3, 5, 10, 20, 50, 100)}
    # neighbour statistics (surface density) and isolated / small-component statistics of kept background
    tp = P[T]; tr = cKDTree(tp); idx = np.random.default_rng(0).choice(len(tp), min(20000, len(tp)), replace=False)
    nb = tr.query_ball_point(tp[idx], .009, return_length=True) - 1
    obj = P[L > 0]; to = cKDTree(obj); io = np.random.default_rng(1).choice(len(obj), min(8000, len(obj)), replace=False)
    nbo = to.query_ball_point(obj[io], .009, return_length=True) - 1
    bg = P[(L == 0) & (h > .012)]
    comp = {}
    if len(bg):
        pairs = cKDTree(bg).query_pairs(2 * a.voxel, output_type='ndarray')
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(bg),) * 2)
        nc, lab = connected_components(g, directed=False); sz = np.bincount(lab)
        comp = {f'components_with_<={k}_points': int((sz <= k).sum()) for k in (1, 2, 3, 5, 10, 50)}
        comp['components'] = int(nc); comp['points'] = int(len(bg))
    out = dict(table_points=int(T.sum()), sigma_plane_fused_m=s_all, sigma_single_view_m=sv, sigma_sys_fit_m=ssys_fit,
        sigma_sys_used_m=sig_sys, n_eff_median=n_eff, sigma_total_median_m=st, inflation_k=a.k, inflation_median_m=infl_med,
        inflation_mm_by_views=per_n, ransac_threshold_m=ransac_threshold(s_all)[0],
        fixed_current=dict(sensor_uncertainty_m=.004, voxel_half_diag_m=math.sqrt(3) * a.voxel / 2, clearance_m=.0015),
        neighbours_9mm_table=dict(mean=float(nb.mean()), p1=float(np.percentile(nb, 1)), p01=float(np.percentile(nb, .1))),
        neighbours_9mm_objects=dict(mean=float(nbo.mean()), p1=float(np.percentile(nbo, 1)), p01=float(np.percentile(nbo, .1)),
                                    frac_lt5=float((nbo < 5).mean())),
        table_slab_thickness_in_voxels=float(4 * s_all / a.voxel), bg_components=comp, log=log.items)
    (a.out or a.run / 'derived_parameters.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != 'log'}, indent=1, default=float))
if __name__ == '__main__': main()
