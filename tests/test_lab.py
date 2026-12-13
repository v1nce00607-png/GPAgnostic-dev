from pathlib import Path
import numpy as np, pytest, yaml
from grasp_planner.robot import SerialChain, arm_clearance, ik_branches, path_feasibility
from grasp_planner import lab

ROOT = Path(__file__).resolve().parents[1]; URDF = ROOT / 'configs/robots/ur16e/ur16e_kinematic.urdf'
Q = np.array([.3, -1.2, 1.5, -1.9, -1.57, .2])


def chain():
    return SerialChain(URDF.read_text(), 'base_link', 'tool0', mesh_dir=URDF.parent)


def test_collision_meshes_loaded_and_follow_the_links():
    c = chain(); assert set(c.meshes) == {'base_link_inertia', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link'}
    F = c.link_frames(Q); assert np.allclose(F['tool0'], c.fk(Q))
    T = F['forearm_link']; m = c.meshes['forearm_link']; assert m.contains([m.center_mass])[0]
    inside = T[:3, :3] @ m.center_mass + T[:3, 3]   # a point inside the forearm mesh, in the base frame
    plane = (np.array([0, 0, 1.]), 1.)   # table 1 m below the base: far
    hit = arm_clearance(c, [Q], inside[None], plane, .004); assert hit['status'] == 'COLLISION' and hit['point_link'] == 'forearm_link'
    far = arm_clearance(c, [Q], np.array([[5., 5., 5.]]), plane, .004); assert far['status'] == 'PASS' and np.isinf(far['point_m'])


def test_table_check_skips_the_links_standing_on_it():
    c = chain(); plane = (np.array([0, 0, 1.]), 0.)   # table through the base origin: base/shoulder stand on it
    up = arm_clearance(c, [np.array([0, -np.pi / 2, 0, -np.pi / 2, 0, 0])], np.zeros((0, 3)), plane, .004)
    assert up['status'] == 'PASS' and up['table_link'] not in ('base_link_inertia', 'shoulder_link')


def test_path_feasibility_takes_the_next_branch_when_the_first_collides():
    c = chain(); T0 = c.fk(Q); T1 = T0.copy(); T1[:3, 3] -= .05 * T0[:3, 2]
    br = ik_branches(c, T0); assert len(br) >= 2
    first = br[0]
    reject_first = lambda qs: dict(status='COLLISION' if np.allclose(qs[0], first) else 'PASS')
    r = path_feasibility(c, np.eye(4), np.eye(4), [T0, T1], clearance=reject_first)
    assert r['status'] == 'REACHABLE' and r['branch'] >= 1 and not np.allclose(r['joint_path'][0], first)
    assert len(r['joint_path']) == len(r['joint_path_distance_m']) == r['samples'] + 1 and abs(r['joint_path_distance_m'][-1] - .05) < 1e-9
    assert np.allclose(c.fk(np.asarray(r['joint_path'][-1]))[:3, 3], T1[:3, 3], atol=1e-4)
    none = path_feasibility(c, np.eye(4), np.eye(4), [T0, T1], clearance=lambda qs: dict(status='COLLISION'))
    assert none['status'] == 'UNREACHABLE' and none['reason'].startswith('arm collision')


def test_lab_config_refuses_unfilled_fields_and_builds_the_mounting(tmp_path):
    t = yaml.safe_load((ROOT / 'configs/lab/ur16e_rg6.yaml').read_text()); p = tmp_path / 'lab.yaml'; p.write_text(yaml.safe_dump(t))
    with pytest.raises(SystemExit, match='quick_changer_thickness_m'):
        lab.load(p)
    t['robot']['model_confirmed'] = t['gripper']['model_confirmed'] = True
    t['gripper'].update(quick_changer_thickness_m=.0135, mount_yaw_deg=90, mount_source='test')
    t['calibration'].update(mode='lf_world_is_robot_base', flange_camera_source='test'); p.write_text(yaml.safe_dump(t))
    F = lab.flange_from_mount(lab.load(p))
    assert np.allclose(F[:3, 3], [0, 0, .0135]) and np.allclose(F[:3, 0], [0, 1, 0]) and np.allclose(F[:3, 2], [0, 0, 1])
    t['calibration']['mode'] = 'touch_points'; p.write_text(yaml.safe_dump(t))
    with pytest.raises(SystemExit, match='touch_points_csv'):
        lab.load(p)
