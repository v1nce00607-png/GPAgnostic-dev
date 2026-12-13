"""ROS-free part of execute_plan.py: what the executor sends, computed from plans.json + lab.yaml (testable without ROS)."""
import numpy as np


def check_executable(plan):
    R = plan.get('reachability') or {}
    if R.get('status') != 'REACHABLE' or 'joint_path' not in R or plan['status']['arm_collision'] != 'PASS':
        raise SystemExit('plan has no checked joint path (reachability / arm collision not PASS): not executable')
    if plan['status'].get('physics_sim') != 'PASS':
        raise SystemExit(f"physics_sim is {plan['status'].get('physics_sim', 'not run')}: run `python -m grasp_planner.cli lab-export` (it runs the physics check); only PASS plans are executed")
    return R


def approach(plan, lab, stop_at):
    """Joint samples of the approach up to the stop point, their path distances, speeds and times (s).
    stop_at: 'pregrasp' (nothing after the free move), 'hover' (motion.hover_m before the grasp), 'grasp' (all)."""
    R = check_executable(plan); m = lab['motion']
    Q, dist = np.asarray(R['joint_path']), np.asarray(R['joint_path_distance_m'])
    zone = next(s for s in plan['steps'] if s['step'] == 'move_linear' and s.get('target') == 'approach')['contact_zone']
    v = np.where(dist > dist[-1] - zone['length_m'], min(m['approach_speed_m_s'], zone['max_speed_m_s']), m['approach_speed_m_s'])
    keep = {'pregrasp': 1, 'grasp': len(Q)}.get(stop_at) or int(np.searchsorted(dist, dist[-1] - m['hover_m'], side='right'))
    Q, dist, v = Q[:keep], dist[:keep], v[:keep]
    t = np.r_[0., np.cumsum(np.maximum(np.abs(np.diff(dist)) / v[1:], 1e-3))] if keep > 1 else np.zeros(1)
    return dict(names=R['joint_names'], Q=Q, dist=dist, speed=v, t=t)


def retreat(a):
    """The approach reversed (same samples and segment durations)."""
    t = np.r_[0., np.cumsum(np.diff(a['t'])[::-1])]
    return dict(names=a['names'], Q=a['Q'][::-1], dist=a['dist'][::-1], speed=a['speed'][::-1], t=t)


def width_command(width_m, max_tenth_mm=1600):
    """onrobot-ros2 SetCommand width: integer 1/10 mm, clipped to the driver's maximum (RG6: 1600)."""
    return str(min(int(round(width_m * 1e4)), max_tenth_mm))


def gripper_widths(plan):
    close = next(s for s in plan['steps'] if s['step'] == 'gripper_close'); op = next(s for s in plan['steps'] if s['step'] == 'gripper_open')
    return dict(open_m=op['width_m'], hold_m=close['width_m'], force_n=close['force_n'])
