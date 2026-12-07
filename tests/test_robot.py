import numpy as np
from grasp_planner.robot import SerialChain, feasibility

# A generic 6R arm written as URDF (UR5-like public DH geometry); the module itself makes no vendor assumption.
J = [('base_link', 'l1', '0 0 0.089159', '0 0 0', '0 0 1'), ('l1', 'l2', '0 0.13585 0', '0 1.5708 0', '0 1 0'),
     ('l2', 'l3', '0 -0.1197 0.425', '0 0 0', '0 1 0'), ('l3', 'l4', '0 0 0.39225', '0 1.5708 0', '0 1 0'),
     ('l4', 'l5', '0 0.093 0', '0 0 0', '0 0 1'), ('l5', 'l6', '0 0 0.09465', '0 0 0', '0 1 0')]
URDF = '<robot name="arm">' + ''.join(f'<link name="{n}"/>' for n in ['base_link', 'l1', 'l2', 'l3', 'l4', 'l5', 'l6', 'flange']) + ''.join(
    f'<joint name="j{i}" type="revolute"><parent link="{p}"/><child link="{c}"/><origin xyz="{x}" rpy="{r}"/><axis xyz="{a}"/>'
    f'<limit lower="-6.28" upper="6.28" effort="1" velocity="1"/></joint>' for i, (p, c, x, r, a) in enumerate(J)) + \
    '<joint name="tool" type="fixed"><parent link="l6"/><child link="flange"/><origin xyz="0 0.0823 0" rpy="-1.5708 0 0"/></joint></robot>'


def test_chain_parses_any_dof_and_fk_ik_roundtrip():
    ch = SerialChain(URDF, 'base_link', 'flange')
    assert ch.dof == 6
    q0 = np.array([.3, -1.2, 1.4, -.8, 1.1, .4]); T = ch.fk(q0)
    q, pe, re = ch.ik(T)
    assert q is not None and pe < 1e-4 and re < 1e-3
    assert np.allclose(ch.fk(q)[:3, 3], T[:3, 3], atol=1e-4)


def test_jacobian_matches_finite_differences():
    ch = SerialChain(URDF, 'base_link', 'flange'); q = np.array([.2, -.9, 1.1, -.5, .7, .3]); J = ch.jacobian(q); h = 1e-6
    for i in range(6):
        dq = np.zeros(6); dq[i] = h
        assert np.allclose((ch.fk(q + dq)[:3, 3] - ch.fk(q - dq)[:3, 3]) / (2 * h), J[:3, i], atol=1e-6)


def test_feasibility_reports_unreachable_and_singularity():
    ch = SerialChain(URDF, 'base_link', 'flange'); I = np.eye(4)
    far = np.eye(4); far[:3, 3] = [3., 0, 0]
    assert feasibility(ch, I, I, far)['status'] == 'UNREACHABLE'
    ok = feasibility(ch, I, I, ch.fk(np.array([.3, -1.2, 1.4, -.8, 1.1, .4])))
    assert ok['status'] == 'REACHABLE' and ok['within_limits'] and ok['sigma_min'] > 0
    # wrist singularity (joint 5 = 0 aligns joints 4 and 6): sigma_min collapses
    assert ch.sigma_min(np.array([.3, -1.2, 1.4, -.8, 0., .4])) < 1e-6 < ch.sigma_min(np.array([.3, -1.2, 1.4, -.8, 1.1, .4]))


def test_prismatic_joint_and_missing_chain():
    u = ('<robot name="p"><link name="a"/><link name="b"/><joint name="s" type="prismatic"><parent link="a"/><child link="b"/>'
         '<axis xyz="0 0 1"/><limit lower="0" upper="0.5" effort="1" velocity="1"/></joint></robot>')
    ch = SerialChain(u, 'a', 'b'); assert ch.dof == 1 and abs(ch.fk(np.array([.2]))[2, 3] - .2) < 1e-12
    assert not ch.within_limits(np.array([.7]))
    try:
        SerialChain(u, 'b', 'a'); raise AssertionError('expected ValueError')
    except ValueError:
        pass
