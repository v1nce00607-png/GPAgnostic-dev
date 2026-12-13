import json
import numpy as np
from scipy.spatial.transform import Rotation
from grasp_planner.robot_export import calibrate, kabsch


def test_calibrate_recovers_transform_and_reports_loo():
    rng = np.random.default_rng(0)
    R = Rotation.from_euler('xyz', [10, -20, 95], degrees=True).as_matrix(); t = np.array([.4, -.2, .1])
    W = rng.uniform(-.3, .3, (5, 3)); B = W @ R.T + t + rng.normal(0, .001, (5, 3))   # 1 mm touch noise
    c = calibrate(W, B); BW = np.linalg.inv(np.asarray(c['world_from_base']))
    assert np.allclose(BW[:3, :3], R, atol=.02) and np.allclose(BW[:3, 3], t, atol=.003)
    assert 0 < c['rms_mm'] < 3 and len(c['leave_one_out_mm']) == 5 and max(c['leave_one_out_mm']) >= c['max_mm'] * .5


def test_calibrate_rejects_degenerate_points():
    import pytest
    with pytest.raises(ValueError):
        calibrate([[0, 0, 0], [.1, 0, 0], [.2, 0, 0]], [[0, 0, 0], [.1, 0, 0], [.2, 0, 0]])   # collinear
    with pytest.raises(ValueError):
        calibrate([[0, 0, 0], [.1, 0, 0]], [[0, 0, 0], [.1, 0, 0]])


def test_kabsch_exact():
    R = Rotation.from_euler('z', 30, degrees=True).as_matrix(); P = np.eye(3) * .1
    R2, t2 = kabsch(P, P @ R.T + [1, 2, 3]); assert np.allclose(R2, R) and np.allclose(t2, [1, 2, 3])


def test_mechanics_twist_squeeze_and_allowed_acceleration():
    from grasp_planner.weightline import mechanics, G0
    props = dict(center_of_mass_world_m=dict(value=[0., .05, 0.], radius_m=0.), mass_kg=dict(interval=[.1, .2]),
                 friction_coefficient=dict(interval=[.2, .5]))
    c = [[.01, 0, 0], [-.01, 0, 0]]   # jaw axis X, COM 50 mm away along Y: twist lever 50 mm
    m = mechanics(c, [0, 0, -1], props, grip_force_n=(3., 40.), normals=[[1, 0, 0], [-1, .3, 0]], jaw_axis=[1, 0, 0],
                  patch_radius_m=[.004, .002])
    cap = 2 * .2 * 40.
    assert m['slip_status'] == 'PASS' and abs(m['twist_capacity_nm'] - cap * .002) < 1e-12
    assert m['twist_status'] == 'FAIL'                                       # 0.016 Nm < 0.2*9.81*0.05 = 0.098 Nm
    assert abs(m['accel_allowed_m_s2'] - (cap * .002 / (.2 * .05) - G0)) < 1e-9 and m['accel_allowed_basis'] == 'twist'
    assert m['squeeze_status'] == 'UNVERIFIED'                               # 16.7 deg: between atan(0.2)=11.3 and atan(0.5)=26.6
