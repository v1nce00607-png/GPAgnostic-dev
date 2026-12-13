"""EVALUATION ONLY: are geometry-PASS grasps physically sensible against the CAD reference (Label Factory pose)?
For every PASS candidate of the given runs, with the gripper posed at the planned hold joint:
  rim            - an unlabelled observed point within eps of the target lies inside a gripper part
                   (the grasp relies on pose_attached_points; eps from the candidate's own record)
  pen_target_mm  - deepest gripper surface sample inside the target CAD solid
  pen_other_mm   - deepest gripper surface sample inside any OTHER CAD object (real collision if > pose error)
  rays_hit       - closing simulated on the CAD: CAD surface samples inside the pad-face rectangles and between the
                   OPEN pads (jaw closing axis = mount X); 2 = the closing jaws meet the real object, 0 = they close past it
  angle_deg      - (both hit) max angle between the CAD normal at the hit and the closing axis
                   (0 = flat face square to the jaw; large = rounded edge / slope -> squeeze-out risk), at the first sample each pad meets
  gap_mm         - (both hit) max distance planned contact -> real first-touch sample along the closing axis
CAD caveat: LF poses are SAM-6D + RANSAC (several mm) and one STL per class; open STLs are voxel-filled (1 mm).

Usage: PYTHONPATH=. python scripts/analysis/rim_grasps_vs_cad.py <out.json> <run_glob> [...]   (globs relative to ../runs)
"""
import json, sys, collections
from pathlib import Path
import numpy as np, trimesh, yaml
from scipy.spatial import cKDTree
from grasp_planner.models import Capture
from grasp_planner.cad_repair import _volume_fill
from grasp_planner.ur_hardware import CADGripper, HardwareSpec

SRC = Path(__file__).resolve().parents[2]; RUNS = SRC.parent / 'runs'
G = {}
for f in (SRC / 'configs/grippers').glob('*.yaml'):
    s = HardwareSpec.model_validate(yaml.safe_load(f.read_text())); G[s.name] = CADGripper(s)


class Solid:
    """Inside test + depth for a posed CAD mesh (watertight: exact; open STL: 1 mm voxel fill)."""
    def __init__(self, m):
        self.m = m; self.lo, self.hi = m.bounds; self.samples = m.sample(40000, return_index=True, seed=0)
        if m.is_watertight:
            self.tree = None
        else:
            sol, vg = _volume_fill(m, 1e-3); self.tree = cKDTree(vg.indices_to_points(np.argwhere(sol)))

    def depth(self, X):
        X = X[np.all((X >= self.lo) & (X <= self.hi), 1)]
        if not len(X):
            return 0.
        ins = self.m.contains(X) if self.tree is None else np.isfinite(self.tree.query(X, distance_upper_bound=.87e-3)[0])
        if not ins.any():
            return 0.
        return float(trimesh.proximity.closest_point(self.m, X[ins])[1].max())


def run(d):
    sc = d.name.split('_')[1]; ds = SRC.parent / ('data_labware/' + sc[2:] if sc.startswith('lw') else 'data/' + sc)
    cap = Capture(ds); cad = {o.name: Solid(o.mesh) for o in cap.objects}
    nm = {k: v.get('dominant') or k for k, v in json.loads((d / 'object_init_evaluation.json').read_text())['segments'].items()}
    z = np.load(d / 'reconstruction.npz'); P, L = z['points'], z['labels']; trees = {}
    out = []
    for r in json.loads((d / 'all_candidates.json').read_text()):
        if r['status'] != 'PASS':
            continue
        name = nm.get(r['object_instance']); tid = int(r['object_instance'][-2:])
        if name not in cad:
            continue
        if tid not in trees:
            T = P[L == tid]; eps = (r['checks']['environment'].get('attached_points_as_contact') or {}).get('eps_m', 0.)
            U = P[L == 0]; near = U[np.isfinite(cKDTree(T).query(U, distance_upper_bound=eps)[0])] if eps else U[:0]
            trees[tid] = near
        parts = G[r['hardware']].parts(np.asarray(r['world_from_mount']), r['joint'])
        rim = any(len(trees[tid]) and p.mesh().contains(trees[tid]).any() for p in parts)
        S = np.vstack([p.collision_mesh().sample(400, seed=0) for p in parts])
        c = np.asarray(r['contacts_world_m']); a = np.asarray(r['world_from_mount'])[:3, 0]; a = a * np.sign(a @ (c[1] - c[0]))   # jaw closing axis (OEM X)
        # closing simulated on the CAD: jaws open (open_joint), CAD surface samples inside a pad-face rectangle and
        # between the open pad faces are what the closing pads sweep; each pad first meets the extreme sample on its side.
        po = [p for p in G[r['hardware']].parts(np.asarray(r['world_from_mount']), r['open_joint']) if p.pad and p.footprint]
        X, F = cad[name].samples; x = X @ a; inr = np.zeros(len(X), bool)
        for p in po:
            f = p.footprint; Lc = (X - p.T[:3, 3]) @ p.T[:3, :3]
            inr |= (np.abs(Lc @ f['ey'] - f['u0']) <= f['hy']) & (np.abs(Lc @ f['ez'] - f['v0']) <= f['hz'])
        px = [float((p.mesh().vertices @ a).mean()) for p in po]
        sel = np.flatnonzero(inr & (x > min(px)) & (x < max(px))) if len(po) == 2 else np.array([], int)
        hit = 2 if len(sel) else 0; ang, dist = [], []
        for k, cc in ((sel[np.argmin(x[sel])] if hit else None, c[0]), (sel[np.argmax(x[sel])] if hit else None, c[1])):
            if k is None:
                continue
            ang.append(np.degrees(np.arccos(np.clip(abs(cad[name].m.face_normals[F[k]] @ a), 0, 1)))); dist.append(float((X[k] - cc) @ a))
        ang = np.array(ang or [np.nan]); dist = np.array(dist or [np.nan])
        out.append(dict(run=d.name, scene=sc, hardware=r['hardware'].replace('OnRobot_', ''), object=name, id=r['id'], rim=bool(rim),
                        pen_target_mm=1e3 * cad[name].depth(S),
                        pen_other_mm=1e3 * max([s.depth(S) for n, s in cad.items() if n != name] or [0.]),
                        rays_hit=hit, angle_deg=float(ang.max()), gap_mm=float(1e3 * np.abs(dist).max())))
    return out


def summary(rows, label):
    def q(v):
        return f"{np.median(v):5.1f} / {np.quantile(v, .9):5.1f}" if len(v) else '  –'
    print(f"\n== {label}: {len(rows)} PASS")
    print("group            n  (jaw ray misses CAD)  pen_other>2mm  angle>30deg  | med/p90: pen_target  pen_other  angle  gap")
    for g, rr in (('rim', [r for r in rows if r['rim']]), ('non-rim', [r for r in rows if not r['rim']])):
        rr2 = [r for r in rr if r['rays_hit'] == 2]
        v = {k: np.array([r[k] for r in rr]) for k in ('pen_target_mm', 'pen_other_mm')}
        v.update({k: np.array([r[k] for r in rr2]) for k in ('angle_deg', 'gap_mm')})
        n = len(rr)
        print(f"{g:12s} {n:5d}  miss {n - len(rr2):4d}  {(v['pen_other_mm'] > 2).sum() if n else 0:5d}         {(v['angle_deg'] > 30).sum() if n else 0:5d}       | "
              f"{q(v['pen_target_mm'])}  {q(v['pen_other_mm'])}  {q(v['angle_deg'])}  {q(v['gap_mm'])}")


if __name__ == '__main__':
    rows = collections.defaultdict(list)
    for g in sys.argv[2:]:
        for d in sorted(RUNS.glob(g)):
            if (d / 'summary.json').exists():
                rows[g] += run(d); print(d.name, len(rows[g]), flush=True)
    for g, rr in rows.items():
        summary(rr, g)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))
