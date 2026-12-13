"""UR16e kinematic URDF (generated from the official ROS 2 description parameters) against the analytic UR DH model."""
from pathlib import Path
import numpy as np
from grasp_planner.robot import SerialChain

URDF = Path(__file__).resolve().parents[1] / 'configs/robots/ur16e/ur16e_kinematic.urdf'
d1, a2, a3, d4, d5, d6 = .1807, -.4784, -.36, .17415, .11985, .11655   # UR16e DH (UR documentation)


def test_zero_pose_matches_dh_and_limits():
    c = SerialChain(URDF.read_text(), 'base', 'tool0'); assert c.dof == 6
    assert np.allclose(c.fk(np.zeros(6))[:3, 3], [a2 + a3, -(d4 + d6), d1 - d5], atol=1e-6)
    assert np.allclose(c.lower, np.radians([-360, -360, -180, -360, -360, -360]))
    # base_link is the controller base rotated by pi about z
    b = SerialChain(URDF.read_text(), 'base_link', 'tool0'); assert np.allclose(b.fk(np.zeros(6))[:3, 3], [-(a2 + a3), d4 + d6, d1 - d5], atol=1e-6)


def test_upright_pose():
    c = SerialChain(URDF.read_text(), 'base', 'tool0')
    T = c.fk(np.array([0, -np.pi / 2, 0, -np.pi / 2, 0, 0]))
    assert np.allclose(T[:3, 3], [0, -(d4 + d6), d1 - a2 - a3 + d5], atol=1e-6)


def test_ik_recovers_reachable_poses():
    c = SerialChain(URDF.read_text(), 'base', 'tool0'); rng = np.random.default_rng(1); ok = 0
    for _ in range(10):
        q = rng.uniform(-np.pi, np.pi, 6); q[2] = rng.uniform(-2.5, 2.5)
        T = c.fk(q); r = c.ik(T)
        qs = r[0] if isinstance(r, tuple) else r
        if qs is not None:
            ok += np.allclose(c.fk(np.asarray(qs))[:3, 3], T[:3, 3], atol=1e-3)
    assert ok >= 8, ok


def test_seeded_ik_stays_on_branch_along_a_line():
    c = SerialChain(URDF.read_text(), 'base', 'tool0'); q = np.array([.3, -1.2, 1.5, -1.9, -1.57, .2]); T = c.fk(q); prev = q
    for k in range(1, 6):   # 1 cm steps straight down
        G = T.copy(); G[2, 3] -= .01 * k; qk = c.ik(G, seed=prev)[0]; assert qk is not None
        assert np.degrees(np.abs(qk - prev).max()) < 5; prev = qk


def test_path_feasibility_follows_a_line_on_one_branch():
    from grasp_planner.robot import path_feasibility
    c = SerialChain(URDF.read_text(), 'base', 'tool0')
    T0 = c.fk(np.radians([151, 356 - 360, -117, -329 + 360, -90, 119]))   # the reported failure pose, as a target
    T1 = T0.copy(); T1[:3, 3] -= .096 * T0[:3, 2]; T2 = T1.copy(); T2[:3, 3] -= .004 * T0[:3, 2]   # 96 mm + 4 mm along the tool axis
    r = path_feasibility(c, np.eye(4), np.eye(4), [T0, T1, T2])
    assert r['status'] == 'REACHABLE' and r['samples'] == 21, r.get('reason')
    assert r['max_joint_step_deg'] < 5, r['max_joint_step_deg']
    assert all(-np.pi - 1e-9 <= x <= np.pi + 1e-9 for x in r['waypoints'][0]['joints'][:2])
