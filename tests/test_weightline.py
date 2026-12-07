import numpy as np
from grasp_planner.weightline import pivot_offset
UP = np.array([0, 0, 1.]); G = -UP

def test_zero_when_axis_passes_through_com():
    r = pivot_offset([[.01, 0, 0], [-.01, 0, 0]], [0, 0, .05], G)
    assert r['d_m'] < 1e-12

def test_offset_along_handle_equals_distance():
    # closing axis = x (horizontal); handle along y; COM 60 mm away along y
    r = pivot_offset([[.01, 0, 0], [-.01, 0, 0]], [0, .06, .02], G)
    assert abs(r['d_m'] - .06) < 1e-12

def test_offset_along_closing_axis_costs_no_twist_but_pitch_outside_the_span():
    r = pivot_offset([[.01, 0, 0], [-.01, 0, 0]], [.05, 0, .02], G)
    assert r['d_m'] < 1e-12 and abs(r['lx_m'] - .05) < 1e-12 and abs(r['x_excess_m'] - .04) < 1e-12
    assert abs(r['lever_m'] - .05) < 1e-12
    assert pivot_offset([[.01, 0, 0], [-.01, 0, 0]], [.005, 0, .02], G)['x_excess_m'] == 0.

def test_vertical_closing_axis_is_degenerate_and_interval_adds():
    assert pivot_offset([[0, 0, .01], [0, 0, -.01]], [0, .05, 0], G)['degenerate']
    assert abs(pivot_offset([[.01, 0, 0], [-.01, 0, 0]], [0, .06, 0], G, .005)['d_worst_m'] - .065) < 1e-12

def test_mechanics_slip_force_and_status():
    from grasp_planner.weightline import mechanics, G0, mechanical_rank_key
    props = dict(center_of_mass_world_m=dict(value=[0, .03, .01], radius_m=.005, source='estimated'),
                 mass_kg=dict(interval=[.1, .3], source='assumed'), friction_coefficient=dict(interval=[.2, .5], source='assumed'))
    m = mechanics([[.01, 0, .01], [-.01, 0, .01]], G, props, grip_force_n=(3., 40.), payload_max_kg=2., accel_max_m_s2=1.2)
    F = .3 * (G0 + 1.2) / (2 * .2)
    assert abs(m['slip_force_required_n'] - F) < 1e-9 and m['slip_status'] == 'PASS' and m['report_only']
    assert abs(m['d_worst_m'] - .035) < 1e-12 and m['twist_status'].startswith('UNVERIFIED')
    heavy = dict(props, mass_kg=dict(interval=[1., 3.], source='assumed'))
    assert mechanics([[.01, 0, 0], [-.01, 0, 0]], G, heavy, grip_force_n=(3., 40.), payload_max_kg=2.)['slip_status'] == 'FAIL'
    assert mechanics([[.01, 0, 0], [-.01, 0, 0]], G, props)['slip_status'] == 'UNVERIFIED'
    near = dict(mechanics=mechanics([[.01, 0, 0], [-.01, 0, 0]], G, dict(props, center_of_mass_world_m=dict(value=[0, .001, 0])), (3., 40.)), score=0.)
    assert mechanical_rank_key(near) > mechanical_rank_key(dict(mechanics=m, score=1.))
