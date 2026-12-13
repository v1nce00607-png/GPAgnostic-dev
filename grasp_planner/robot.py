"""Robot-agnostic kinematic feasibility, separate from grasp generation (requirement: robot agnosticism).

A serial chain is read from ANY URDF (base link -> tip link): revolute, continuous, prismatic and fixed joints,
any number of DOF, no vendor assumptions. Provides FK, the geometric Jacobian, damped-least-squares IK from
deterministic seeds, joint-limit checks and a singularity measure (smallest singular value of the Jacobian).

Arm-vs-environment clearance: if the URDF links carry <collision><mesh> elements (mesh_dir given), arm_clearance()
checks every link mesh along a joint path against observed points and the support plane.
What it does NOT establish: camera-to-robot calibration (must be given as world_from_base from a calibration
report), arm SELF-collision, dynamics. Results are labelled accordingly.
"""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .ur_hardware import origin


class SerialChain:
    def __init__(self, urdf_text, base_link, tip_link, mesh_dir=None):
        """mesh_dir: folder the URDF's collision mesh filenames are relative to (None: no collision meshes)."""
        root = ET.fromstring(urdf_text)
        by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
        chain, link = [], tip_link
        while link != base_link:
            if link not in by_child:
                raise ValueError(f'no joint chain from {base_link} to {tip_link} (stuck at {link})')
            j = by_child[link]; chain.append(j); link = j.find('parent').get('link')
        self.joints = []
        for j in reversed(chain):
            kind = j.get('type'); ax = j.find('axis')
            axis = np.fromstring(ax.get('xyz'), sep=' ') if ax is not None else np.array([1., 0, 0])
            lim = j.find('limit')
            if kind == 'continuous' or lim is None:
                lo, hi = -np.inf, np.inf
            else:
                lo, hi = float(lim.get('lower', '-inf')), float(lim.get('upper', 'inf'))
            if kind not in ('revolute', 'continuous', 'prismatic', 'fixed'):
                raise ValueError(f'unsupported joint type {kind}')
            self.joints.append(dict(name=j.get('name'), type=kind, T=origin(j.find('origin')), child=j.find('child').get('link'),
                                    axis=axis / np.linalg.norm(axis), lo=lo, hi=hi))
        self.movable = [j for j in self.joints if j['type'] != 'fixed']
        self.dof = len(self.movable)
        self.lower = np.array([j['lo'] for j in self.movable]); self.upper = np.array([j['hi'] for j in self.movable])
        self.meshes = {}   # link -> trimesh in the link frame (chain links only)
        if mesh_dir is not None:
            import trimesh
            chain_links = {j['child'] for j in self.joints}
            for l in root.findall('link'):
                c = l.find('collision')
                if l.get('name') in chain_links and c is not None and c.find('geometry/mesh') is not None:
                    m = trimesh.load(Path(mesh_dir) / c.find('geometry/mesh').get('filename'), force='mesh'); m.apply_transform(origin(c.find('origin')))
                    self.meshes[l.get('name')] = m

    def link_frames(self, q):
        """Pose (in the base frame) of every link of the chain, after its joint's motion."""
        T = np.eye(4); out = {}; k = 0
        for j in self.joints:
            T = T @ j['T']
            if j['type'] != 'fixed':
                M = np.eye(4)
                if j['type'] == 'prismatic':M[:3, 3] = j['axis'] * q[k]
                else:M[:3, :3] = Rotation.from_rotvec(j['axis'] * q[k]).as_matrix()
                T = T @ M; k += 1
            out[j['child']] = T.copy()
        return out

    def fk(self, q, frames=False):
        T = np.eye(4); out = []; k = 0
        for j in self.joints:
            T = T @ j['T']
            if j['type'] != 'fixed':
                out.append((T[:3, 3].copy(), T[:3, :3] @ j['axis'], j['type']))
                M = np.eye(4)
                if j['type'] == 'prismatic':M[:3, 3] = j['axis'] * q[k]
                else:M[:3, :3] = Rotation.from_rotvec(j['axis'] * q[k]).as_matrix()
                T = T @ M; k += 1
        return (T, out) if frames else T

    def jacobian(self, q):
        T, fr = self.fk(q, frames=True); pe = T[:3, 3]; J = np.zeros((6, self.dof))
        for i, (p, z, kind) in enumerate(fr):
            J[:, i] = np.r_[z, 0, 0, 0] if kind == 'prismatic' else np.r_[np.cross(z, pe - p), z]
        return J

    def within_limits(self, q, tol=1e-9):
        return bool(np.all(q >= self.lower - tol) and np.all(q <= self.upper + tol))

    def ik(self, target, seeds=8, iters=300, pos_tol=1e-4, rot_tol=1e-3, damping=1e-2, rng_seed=0, seed=None):
        """Damped least squares from deterministic seeds (`seed` first if given, e.g. the previous waypoint's solution so
        a path stays on one arm branch; then zero + uniform within finite limits). seeds=0 with a seed: ONLY that seed
        (path continuation: no jump to another branch).
        Returns (q, pos_err, rot_err) of the best solution; q is None if no seed converged within tolerances."""
        rng = np.random.default_rng(rng_seed)
        lo = np.where(np.isfinite(self.lower), self.lower, -np.pi); hi = np.where(np.isfinite(self.upper), self.upper, np.pi)
        starts = ([np.clip(np.asarray(seed, float), self.lower, self.upper)] if seed is not None else []) + \
                 (([np.clip(np.zeros(self.dof), lo, hi)] + [rng.uniform(lo, hi) for _ in range(seeds - 1)]) if seeds > 0 else [])
        best = (None, np.inf, np.inf)
        for q in starts:
            q = q.copy()
            for _ in range(iters):
                T = self.fk(q); ep = target[:3, 3] - T[:3, 3]
                er = Rotation.from_matrix(target[:3, :3] @ T[:3, :3].T).as_rotvec()
                if np.linalg.norm(ep) <= pos_tol and np.linalg.norm(er) <= rot_tol:
                    break
                J = self.jacobian(q); e = np.r_[ep, er]
                q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e), self.lower, self.upper)
            pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if pe <= pos_tol and re <= rot_tol:
                return q, pe, re
            if pe + re < best[1] + best[2]:
                best = (None, pe, re)
        return best

    def wrap(self, q):
        """Revolute joints moved by 2*pi into (-pi, pi] where the limits allow it: the same pose, away from the +-2*pi
        limit edges (a damped-least-squares path started at a limit edge gets clipped and stalls)."""
        q = np.asarray(q, float).copy()
        for i, j in enumerate(self.movable):
            if j['type'] != 'prismatic':
                w = (q[i] + np.pi) % (2 * np.pi) - np.pi
                if j['lo'] - 1e-9 <= w <= j['hi'] + 1e-9:
                    q[i] = w
        return q

    def sigma_min(self, q):
        return float(np.linalg.svd(self.jacobian(q), compute_uv=False)[-1])


def feasibility(chain, world_from_base, flange_from_mount, world_from_mount, pos_tol=1e-4, rot_tol=1e-3, seed=None):
    """Kinematic feasibility of one gripper mount pose. world_from_base must come from a calibration report.
    Report: IK solution, joint limits, sigma_min of the Jacobian (singularity measure, no threshold applied)."""
    target = np.linalg.inv(world_from_base) @ np.asarray(world_from_mount) @ np.linalg.inv(flange_from_mount)
    q, pe, re = chain.ik(target, pos_tol=pos_tol, rot_tol=rot_tol, seed=seed)
    if q is None:
        return dict(status='UNREACHABLE', residual_position_m=pe, residual_rotation_rad=re,
                    scope='kinematic only; arm collision, dynamics and calibration uncertainty not evaluated')
    return dict(status='REACHABLE', joints=q.tolist(), within_limits=chain.within_limits(q), sigma_min=chain.sigma_min(q),
                residual_position_m=pe, residual_rotation_rad=re,
                scope='kinematic only; arm collision, dynamics and calibration uncertainty not evaluated')


def ik_branches(chain, target, n_seeds=16, pos_tol=1e-4, rot_tol=1e-3, min_sep=1e-2):
    """Distinct IK solutions (wrapped into (-pi, pi]) of one pose, one DLS run per deterministic seed, in seed order."""
    out, rng = [], np.random.default_rng(0)
    lo = np.where(np.isfinite(chain.lower), chain.lower, -np.pi); hi = np.where(np.isfinite(chain.upper), chain.upper, np.pi)
    for i in range(n_seeds):   # same seed set as SerialChain.ik: zero, then uniform within finite limits
        start = np.clip(np.zeros(chain.dof), lo, hi) if i == 0 else rng.uniform(lo, hi)
        q = chain.ik(target, seeds=0, seed=start, pos_tol=pos_tol, rot_tol=rot_tol)[0]
        if q is not None:
            q = chain.wrap(q)
            if chain.within_limits(q) and all(np.abs(q - p).max() > min_sep for p in out):
                out.append(q)
    return out


def arm_clearance(chain, qs, points, plane=None, margin=0.):
    """Clearance of the arm's collision meshes along a joint path (base frame).
    points: observed scene points (N,3); signed distance to every link mesh (+ outside; watertight meshes give the sign).
    plane: (n, d) of the support plane in the base frame (n.x + d = height); its lowest vertex height is checked for every
    link that moves with more than the first joint (links up to the first joint stand on the base/table).
    PASS if both minima >= margin. Returns the worst values with link and sample index."""
    import trimesh
    from scipy.spatial import cKDTree
    pts = np.asarray(points, float); tree = cKDTree(pts) if len(pts) else None
    first_moving = next(i for i, j in enumerate(chain.joints) if j['type'] != 'fixed')
    proximal = {j['child'] for j in chain.joints[:first_moving + 1]}
    w = dict(point_m=np.inf, point_link=None, point_sample=None, table_m=np.inf, table_link=None, table_sample=None)
    for i, q in enumerate(qs):
        F = chain.link_frames(q)
        for ln, m in chain.meshes.items():
            T = F[ln]
            if tree is not None:
                c = T[:3, :3] @ m.bounding_sphere.primitive.center + T[:3, 3]
                idx = tree.query_ball_point(c, m.bounding_sphere.primitive.radius + margin)
                if idx:
                    loc = (pts[idx] - T[:3, 3]) @ T[:3, :3]
                    d = float(-trimesh.proximity.signed_distance(m, loc).max()) if m.is_watertight else float(trimesh.proximity.closest_point(m, loc)[1].min())
                    if d < w['point_m']:
                        w.update(point_m=d, point_link=ln, point_sample=i)
            if plane is not None and ln not in proximal:
                h = float(((m.vertices @ T[:3, :3].T + T[:3, 3]) @ plane[0] + plane[1]).min())
                if h < w['table_m']:
                    w.update(table_m=h, table_link=ln, table_sample=i)
    w['status'] = 'PASS' if min(w['point_m'], w['table_m']) >= margin else 'COLLISION'
    w['margin_m'] = margin
    return w


def path_feasibility(chain, world_from_base, flange_from_mount, world_from_mounts, step_m=.005, pos_tol=1e-4, rot_tol=1e-3,
                     clearance=None, n_branches=16):
    """Waypoint 0 (free-space target, e.g. pregrasp): every distinct IK branch (ik_branches), wrapped into (-pi, pi].
    For each branch, every straight segment is sampled every step_m (the Cartesian step of the MoveIt check,
    ros2/check_plans.py --max-step) with position lerp + orientation slerp, and each sample's IK starts ONLY from the
    previous sample: success = the whole straight line is followable on one arm branch, within joint limits, and (if
    clearance(joint_path) is given) with clearance status PASS. The first such branch is returned with its dense
    joint_path; otherwise the arm-collision failure if a followable branch collided, else the last failure
    (reasons per branch in branch_reasons). Returns per-waypoint reports + max joint change per sample."""
    from scipy.spatial.transform import Slerp
    BW = np.linalg.inv(world_from_base); Fi = np.linalg.inv(flange_from_mount)
    T = [BW @ np.asarray(M) @ Fi for M in world_from_mounts]
    branches = ik_branches(chain, T[0], n_branches, pos_tol, rot_tol)
    if not branches:
        return dict(status='UNREACHABLE', reason='first waypoint: no IK within limits', waypoints=[], branches_tried=0)
    fail, fail_col, reasons = None, None, []
    for b, q in enumerate(branches):
        first = dict(status='REACHABLE', joints=q.tolist(), within_limits=True, sigma_min=chain.sigma_min(q))
        wps, dmax, smin, n, path, dist = [first], 0., first['sigma_min'], 0, [q], [0.]
        for i, (A, B) in enumerate(zip(T[:-1], T[1:])):
            L = float(np.linalg.norm(B[:3, 3] - A[:3, 3])); k = max(1, int(np.ceil(L / step_m)))
            sl = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))
            for s in np.linspace(0, 1, k + 1)[1:]:
                G = np.eye(4); G[:3, :3] = sl(s).as_matrix(); G[:3, 3] = A[:3, 3] + s * (B[:3, 3] - A[:3, 3])
                q2, pe, re = chain.ik(G, seeds=0, seed=q, pos_tol=pos_tol, rot_tol=rot_tol); n += 1
                if q2 is None:
                    fail = dict(status='UNREACHABLE', reason=f'straight segment {i}->{i + 1} not followable on one branch at s={s:.3f}',
                                waypoints=wps, samples=n, max_joint_step_deg=float(np.degrees(dmax)))
                    break
                dmax = max(dmax, float(np.abs(q2 - q).max())); q = q2; smin = min(smin, chain.sigma_min(q)); path.append(q); dist.append(dist[-1] + L / k)
            else:
                wps.append(dict(status='REACHABLE', joints=q.tolist(), within_limits=chain.within_limits(q), sigma_min=chain.sigma_min(q),
                                residual_position_m=pe, residual_rotation_rad=re))
                continue
            break
        else:
            res = dict(waypoints=wps, samples=n, step_m=step_m, max_joint_step_deg=float(np.degrees(dmax)), sigma_min_along_path=float(smin),
                       joint_names=[j['name'] for j in chain.movable], joint_path=[p.tolist() for p in path],
                       joint_path_distance_m=dist, branch=b, branches_tried=b + 1, branches_found=len(branches))
            if not all(w['within_limits'] for w in wps):
                fail = dict(res, status='UNREACHABLE', reason='joint limit along the path'); reasons.append(fail['reason']); continue
            if clearance is not None:
                res['arm_clearance'] = clearance(path)
                if res['arm_clearance']['status'] != 'PASS':
                    fail = fail_col = dict(res, status='UNREACHABLE', reason='arm collision on every followable branch'); reasons.append('arm collision'); continue
            return dict(res, status='REACHABLE', branch_reasons=reasons)
        reasons.append(fail['reason'])
    return dict(fail_col or fail, branches_tried=len(branches), branches_found=len(branches), branch_reasons=reasons)
