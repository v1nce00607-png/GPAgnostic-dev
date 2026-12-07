"""Robot-agnostic kinematic feasibility, separate from grasp generation (requirement: robot agnosticism).

A serial chain is read from ANY URDF (base link -> tip link): revolute, continuous, prismatic and fixed joints,
any number of DOF, no vendor assumptions. Provides FK, the geometric Jacobian, damped-least-squares IK from
deterministic seeds, joint-limit checks and a singularity measure (smallest singular value of the Jacobian).

What it does NOT establish: camera-to-robot calibration (must be given as world_from_base from a calibration
report), self/environment collision of the ARM, dynamics. Results are labelled accordingly.
"""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .ur_hardware import origin


class SerialChain:
    def __init__(self, urdf_text, base_link, tip_link):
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
            self.joints.append(dict(name=j.get('name'), type=kind, T=origin(j.find('origin')),
                                    axis=axis / np.linalg.norm(axis), lo=lo, hi=hi))
        self.movable = [j for j in self.joints if j['type'] != 'fixed']
        self.dof = len(self.movable)
        self.lower = np.array([j['lo'] for j in self.movable]); self.upper = np.array([j['hi'] for j in self.movable])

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

    def ik(self, target, seeds=8, iters=300, pos_tol=1e-4, rot_tol=1e-3, damping=1e-2, rng_seed=0):
        """Damped least squares from deterministic seeds (zero + uniform within finite limits).
        Returns (q, pos_err, rot_err) of the best solution; q is None if no seed converged within tolerances."""
        rng = np.random.default_rng(rng_seed)
        lo = np.where(np.isfinite(self.lower), self.lower, -np.pi); hi = np.where(np.isfinite(self.upper), self.upper, np.pi)
        starts = [np.clip(np.zeros(self.dof), lo, hi)] + [rng.uniform(lo, hi) for _ in range(seeds - 1)]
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

    def sigma_min(self, q):
        return float(np.linalg.svd(self.jacobian(q), compute_uv=False)[-1])


def feasibility(chain, world_from_base, flange_from_mount, world_from_mount, pos_tol=1e-4, rot_tol=1e-3):
    """Kinematic feasibility of one gripper mount pose. world_from_base must come from a calibration report.
    Report: IK solution, joint limits, sigma_min of the Jacobian (singularity measure, no threshold applied)."""
    target = np.linalg.inv(world_from_base) @ np.asarray(world_from_mount) @ np.linalg.inv(flange_from_mount)
    q, pe, re = chain.ik(target, pos_tol=pos_tol, rot_tol=rot_tol)
    if q is None:
        return dict(status='UNREACHABLE', residual_position_m=pe, residual_rotation_rad=re,
                    scope='kinematic only; arm collision, dynamics and calibration uncertainty not evaluated')
    return dict(status='REACHABLE', joints=q.tolist(), within_limits=chain.within_limits(q), sigma_min=chain.sigma_min(q),
                residual_position_m=pe, residual_rotation_rad=re,
                scope='kinematic only; arm collision, dynamics and calibration uncertainty not evaluated')
