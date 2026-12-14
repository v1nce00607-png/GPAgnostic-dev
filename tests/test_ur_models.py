"""Every generated UR kinematic URDF against the analytic UR DH model (independent source: UR's published DH tables)."""
from pathlib import Path
import numpy as np
import pytest
from grasp_planner.robot import SerialChain

ROOT = Path(__file__).resolve().parents[1] / 'configs/robots'
DH = {  # d1, a2, a3, d4, d5, d6 [m]
    'ur3e': (.15185, -.24355, -.2132, .13105, .08535, .0921),
    'ur5e': (.1625, -.425, -.3922, .1333, .0997, .0996),
    'ur10e': (.1807, -.6127, -.57155, .17415, .11985, .11655),
    'ur16e': (.1807, -.4784, -.36, .17415, .11985, .11655),
    'ur20': (.2363, -.862, -.7287, .201, .1593, .1543),
    'ur30': (.2363, -.637, -.5037, .201, .1593, .1543)}


@pytest.mark.parametrize('t', DH)
def test_fk_matches_dh_and_ik_round_trips(t):
    d1, a2, a3, d4, d5, d6 = DH[t]; c = SerialChain((ROOT / t / f'{t}_kinematic.urdf').read_text(), 'base', 'tool0'); assert c.dof == 6
    assert np.allclose(c.fk(np.zeros(6))[:3, 3], [a2 + a3, -(d4 + d6), d1 - d5], atol=1e-6)
    assert np.allclose(c.fk(np.array([0, -np.pi / 2, 0, -np.pi / 2, 0, 0]))[:3, 3], [0, -(d4 + d6), d1 - a2 - a3 + d5], atol=1e-6)
    rng = np.random.default_rng(1); ok = 0
    for _ in range(10):
        q = rng.uniform(-np.pi, np.pi, 6); q[2] = rng.uniform(-2.5, 2.5); T = c.fk(q); r = c.ik(T)
        qs = r[0] if isinstance(r, tuple) else r
        ok += qs is not None and np.allclose(c.fk(np.asarray(qs))[:3, 3], T[:3, 3], atol=1e-3)
    assert ok >= 8, (t, ok)


@pytest.mark.parametrize('t', DH)
def test_collision_meshes_sit_on_their_links(t):
    import trimesh
    d = ROOT / t; c = SerialChain((d / f'{t}_kinematic.urdf').read_text(), 'base', 'tool0', mesh_dir=d); assert len(c.meshes) == 7
    for ln in ('shoulder_link', 'wrist_1_link', 'wrist_2_link'):   # the joint axis origin lies inside its housing (+ = inside)
        assert trimesh.proximity.signed_distance(c.meshes[ln], [[0, 0, 0]])[0] > .02, ln
    F = c.link_frames(np.array([0, -np.pi / 2, 0, -np.pi / 2, 0, 0])); w3 = c.meshes['wrist_3_link'].copy(); w3.apply_transform(F['wrist_3_link'])
    assert abs(trimesh.proximity.signed_distance(w3, [F['tool0'][:3, 3]])[0]) < .002   # tool0 = flange face
