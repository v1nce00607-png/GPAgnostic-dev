"""Physics pick & place sanity: a clean box grasped from above with the 2FG7 must be carried and placed."""
import numpy as np, pytest
from types import SimpleNamespace

pytest.importorskip('mujoco')
from grasp_planner import physics_sim as ps
from grasp_planner.pick_place_sim import _grippers


def test_box_is_held_carried_and_placed():
    g = _grippers()['OnRobot_2FG7']; cell = .003
    # 21 x 24 x 60 mm box on the table z = 0 (voxel centres), jaw axis = world x
    xs, ys, zs = (np.arange(n) * cell - (n - 1) * cell / 2 for n in (7, 8, 20)); zs = zs - zs.min() + cell / 2
    V = np.array(np.meshgrid(xs, ys, zs, indexing='ij')).reshape(3, -1).T
    tab = np.array(np.meshgrid(np.linspace(-.3, .3, 120), np.linspace(-.3, .3, 120), [0.])).reshape(3, -1).T
    qo = g.joint(.032); qc = g.joint(.021)
    _, tcp, _ = g.contact_geometry(qc)
    W = np.eye(4); W[:3, :3] = np.diag([1., -1, -1]); W[:3, 3] = [0, 0, .03]       # TCP at mid height, approach down
    M = W @ np.linalg.inv(tcp)
    mv = lambda T, d: np.r_[np.c_[T[:3, :3], T[:3, 3] + d], [[0, 0, 0, 1]]]
    path = dict(M=M, M1=mv(M, [0, 0, .05]), M2=mv(M, [.1, 0, .05]), M3=mv(M, [.1, 0, 0]))
    cfg = SimpleNamespace(environment_ignore_table_band_m=.002, sensor_uncertainty_m=.004)
    cand = dict(open_joint=qo)
    xml, H, meta = ps.build(g, cand, tab, np.zeros(len(tab), int), 1, np.zeros(len(tab), bool), V, [0, 0, 1., 0], cfg,
                            .3, .3, .0015, 140., path, cell)
    res, frames = ps.run_case(xml, H, meta, path, g, cand, 140., .1, 1.2, g.spec.closing_speed_m_s)
    assert res['squeezed_both_pads'] and res['held_at_top'] and not res['dropped'], res
    assert res['carry_slip_max_mm'] < 2 and res['carry_twist_max_deg'] < 2, res
    assert res['place_error_mm'] < 5, res


def test_probe_lift_measures_the_box_weight_through_the_pads():
    """Probe lift (5 mm, hold 1 s): the pads' force on the tool must carry its weight (mass estimate = simulated mass)."""
    g = _grippers()['OnRobot_2FG7']; cell = .003
    xs, ys, zs = (np.arange(n) * cell - (n - 1) * cell / 2 for n in (7, 8, 20)); zs = zs - zs.min() + cell / 2
    V = np.array(np.meshgrid(xs, ys, zs, indexing='ij')).reshape(3, -1).T
    tab = np.array(np.meshgrid(np.linspace(-.3, .3, 120), np.linspace(-.3, .3, 120), [0.])).reshape(3, -1).T
    qo = g.joint(.032); qc = g.joint(.021); _, tcp, _ = g.contact_geometry(qc)
    W = np.eye(4); W[:3, :3] = np.diag([1., -1, -1]); W[:3, 3] = [0, 0, .03]; M = W @ np.linalg.inv(tcp)
    mv = lambda T, d: np.r_[np.c_[T[:3, :3], T[:3, 3] + d], [[0, 0, 0, 1]]]
    path = dict(M=M, M1=mv(M, [0, 0, .005]), M2=mv(M, [0, 0, .005]), M3=M)
    cfg = SimpleNamespace(environment_ignore_table_band_m=.002, sensor_uncertainty_m=.004); cand = dict(open_joint=qo)
    xml, H, meta = ps.build(g, cand, tab, np.zeros(len(tab), int), 1, np.zeros(len(tab), bool), V, [0, 0, 1., 0], cfg,
                            .3, .3, .0015, 140., path, cell)
    res, _ = ps.run_case(xml, H, meta, path, g, cand, 140., .005, 1.2, g.spec.closing_speed_m_s, hold_s=1.)
    p = res['probe']
    assert p['env_contacts'] == 0 and abs(p['mass_estimate_kg'] - .3) < .03, p
    assert p['slip_during_hold_mm'] < .5 and p['lever_estimate_m'] < .01, p   # COM on the jaw axis: no lever
    # non-uniform density: COM moved 10 mm sideways (perpendicular to the jaw axis, horizontal) -> the pads carry that lever
    a = M[:3, 0]; n = np.cross(a, [0, 0, 1.]); n /= np.linalg.norm(n)
    xml, H, meta = ps.build(g, cand, tab, np.zeros(len(tab), int), 1, np.zeros(len(tab), bool), V, [0, 0, 1., 0], cfg,
                            .3, .3, .0015, 140., path, cell, com_shift=.01 * n)
    p = ps.run_case(xml, H, meta, path, g, cand, 140., .005, 1.2, g.spec.closing_speed_m_s, hold_s=1.)[0]['probe']
    assert abs(p['mass_estimate_kg'] - .3) < .03 and abs(p['lever_estimate_m'] - .01) < .003, p


def test_worst_com_shift_is_horizontal_perpendicular_to_the_jaw_axis_and_away_from_it():
    cand = dict(contacts_world_m=[[-.01, 0, .02], [.01, 0, .02]],
                original_mesh_audit=dict(properties=dict(center_of_mass_world_m=dict(value=[0, .004, .02], radius_m=.008))))
    V = np.array([[0, .004, .02], [0, .006, .02]])
    s = ps.worst_com_shift(cand, V, np.array([0, 0, 1.]))
    assert np.allclose(s, [0, .008, 0])
