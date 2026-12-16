"""Real-robot preparation, robot-agnostic. Nothing here moves a robot: it writes files for a human operator.

calibrate(): Label Factory world -> robot base from >= 3 touched points. Each point is given as a pixel (u, v) in
  one LF frame (back-projected with that frame's measured depth and metric camera pose) and as the robot-base
  position of the TCP touching it. Rigid Kabsch fit; residuals and leave-one-out errors in mm are reported (source:
  measured). No accuracy threshold is applied here: the operator accepts or rejects the calibration.
export(): per (gripper, object) the first k geometry-PASS grasps in the pre-registered order (mechanics ranking if
  present: slip PASS, smaller worst-case COM lever, score; else score), as poses in the robot base frame for
  ROS 2 / MoveIt (frame_id = base link): pregrasp -> straight approach -> close -> open -> straight retreat.
  Optional (URDF given): IK reachability along the dense straight approach on one arm branch (grasp_planner.robot),
  trying every IK branch of the pregrasp; if the URDF has collision meshes, the arm along that joint path must clear
  the observed scene points and the support plane by sensor_uncertainty_m (else the next branch, else the next
  grasp). The checked joint path is exported (ros2/execute_plan.py executes exactly it). Every plan stays
  executable=false; execution needs human authorization, reduced speed and an operator at the E-stop.
"""
import csv, json
from pathlib import Path
import numpy as np, yaml
from scipy.spatial.transform import Rotation
from .models import save

SRC = Path(__file__).resolve().parents[1]


def kabsch(P, Q):
    """R, t minimizing |R P + t - Q| (rows are points)."""
    pc, qc = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def touched_world_points(cap, rows, window=2):
    """rows: dicts frame_id, u, v. World point = back-projection of the median valid depth in a (2w+1)^2 window."""
    out = []
    for r in rows:
        fid, u, v = int(r['frame_id']), float(r['u']), float(r['v']); _, d, _ = cap.frame(fid)
        iu, iv = int(round(u)), int(round(v)); win = d[max(iv - window, 0):iv + window + 1, max(iu - window, 0):iu + window + 1]
        z = float(np.median(win[win > 0])) if (win > 0).any() else np.nan
        if not np.isfinite(z):
            raise ValueError(f'no valid depth at frame {fid} pixel ({u}, {v})')
        K = cap.K; pc = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, 1.])
        out.append((np.linalg.inv(np.asarray(cap.by_id[fid]['camera_from_world'])) @ pc)[:3])
    return np.array(out)


def calibrate(W, B):
    """W: world points (LF), B: the same points in the robot base frame (TCP touch). Returns the calibration dict."""
    W, B = np.asarray(W, float), np.asarray(B, float)
    if len(W) < 3 or np.linalg.svd(W - W.mean(0), compute_uv=False)[1] < 1e-3:
        raise ValueError('need >= 3 non-collinear points (spread > 1 mm)')
    R, t = kabsch(W, B); res = np.linalg.norm(W @ R.T + t - B, axis=1)
    loo = []
    for i in range(len(W)) if len(W) >= 4 else []:   # leave-one-out: error at a point NOT used in the fit
        k = np.arange(len(W)) != i; Ri, ti = kabsch(W[k], B[k]); loo.append(float(np.linalg.norm(Ri @ W[i] + ti - B[i])))
    base_from_world = np.eye(4); base_from_world[:3, :3] = R; base_from_world[:3, 3] = t
    return dict(world_from_base=np.linalg.inv(base_from_world).tolist(), points=len(W),
                residual_mm=(1e3 * res).tolist(), rms_mm=float(1e3 * np.sqrt((res ** 2).mean())), max_mm=float(1e3 * res.max()),
                leave_one_out_mm=[1e3 * x for x in loo] or None,
                source='measured: LF back-projected touch points (depth + metric camera pose) vs robot TCP positions; rigid Kabsch fit',
                note='no threshold applied; the operator accepts or rejects. Expect at least the LF depth error (1.8-7 mm in the datasets).')


def workspace_bounds(world_from_base, corners_base, side_m=.05, up_m=.3):
    """workspace_bounds_m (LF world AABB) from >= 2 table corners touched in the robot base frame: their base-frame box,
    widened by side_m in x/y and raised by up_m along base z, mapped to LF world. The LF world (SfM) axes are arbitrary, so
    the world AABB of the 8 box corners can be larger than the box (never smaller)."""
    C = np.asarray(corners_base, float); lo, hi = C.min(0) - [side_m, side_m, 0], C.max(0) + [side_m, side_m, up_m]
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    T = np.asarray(world_from_base, float); W = box @ T[:3, :3].T + T[:3, 3]
    return [W.min(0).round(4).tolist(), W.max(0).round(4).tolist()]

def calibrate_csv(dataset, csv_path, out):
    """CSV columns: frame_id,u,v,x_base,y_base,z_base (base coordinates in metres)."""
    from .models import Capture
    rows = list(csv.DictReader(open(csv_path, newline='')))
    cap = Capture(Path(dataset), load_objects=False)
    W = touched_world_points(cap, rows); B = np.array([[float(r[k]) for k in ('x_base', 'y_base', 'z_base')] for r in rows])
    cal = dict(calibrate(W, B), dataset=str(dataset), world_points_m=W.tolist(), base_points_m=B.tolist())
    save(Path(out), cal); return cal


def _pose(T, frame):
    q = Rotation.from_matrix(np.asarray(T)[:3, :3]).as_quat()
    return dict(frame_id=frame, position=np.asarray(T)[:3, 3].tolist(), orientation_xyzw=q.tolist())


def _grippers():
    from .ur_hardware import CADGripper, HardwareSpec
    out = {}
    for f in (SRC / 'configs/grippers').glob('*.yaml'):
        s = HardwareSpec.model_validate(yaml.safe_load(f.read_text())); out[s.name] = (s, CADGripper(s))
    return out


def ordered_pass(run_dir, rows):
    """Pre-registered selection order per (hardware, object); returns {(hw, obj): [row, ...]}."""
    by_id = {r['id']: r for r in rows if r['status'] == 'PASS'}; out = {}
    mf = Path(run_dir) / 'mechanics_ranking.json'
    if mf.exists():
        for hw, objs in json.loads(mf.read_text())['ranking'].items():
            for obj, lst in objs.items():
                out[(hw, obj)] = [(by_id[x['id']], x) for x in lst if x['id'] in by_id]
    for r in sorted(by_id.values(), key=lambda r: -r['score']):
        k = (r['hardware'], r['object_instance'])
        if k not in out:
            out[k] = []
        if all(r is not x for x, _ in out[k]):
            out[k].append((r, None))
    return out


def export(run_dir, calibration, out_dir, k=None, urdf=None, base_link='base_link', tip_link='tool0', flange_from_mount=None, hold_s=2.0,
           require_mechanics_pass=False):
    """require_mechanics_pass: only grasps with slip PASS, twist PASS and squeeze not FAIL (conservative mass/friction
    intervals) are exported: a grasp the mechanics predicts to be dropped never reaches the robot."""
    run_dir, out_dir = Path(run_dir), Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cal = json.loads(Path(calibration).read_text()); BW = np.linalg.inv(np.asarray(cal['world_from_base'], float))
    F = np.asarray(flange_from_mount, float) if flange_from_mount is not None else None
    G = _grippers(); rows = json.loads((run_dir / 'all_candidates.json').read_text())
    ecfg = json.loads((run_dir / 'effective_config.json').read_text()); zone = float(ecfg['sensor_uncertainty_m'])
    pl = np.load(run_dir / 'reconstruction.npz')['plane']; up_w = pl[:3] / np.linalg.norm(pl[:3]); up_b = BW[:3, :3] @ up_w
    plane_b = (up_b, float(-up_b @ (BW[:3, :3] @ (-pl[3] / np.linalg.norm(pl[:3]) * up_w) + BW[:3, 3])))   # n.x + d = height (base frame)
    import trimesh
    sc = trimesh.load(run_dir / 'scene_filtered_world.ply'); scene_b = np.asarray(sc.vertices) @ BW[:3, :3].T + BW[:3, 3]
    chain, clearance, skipped = None, None, {}
    if urdf:
        from .robot import SerialChain, path_feasibility, arm_clearance
        chain = SerialChain(Path(urdf).read_text(), base_link, tip_link, mesh_dir=Path(urdf).parent)
        if chain.meshes:   # points within the sensor uncertainty of the plane are the table itself (checked as the plane)
            above = scene_b[scene_b @ plane_b[0] + plane_b[1] > zone]
            clearance = lambda qs: arm_clearance(chain, qs, above, plane_b, zone)
    a_robot = float(ecfg.get('transport_acceleration_max_m_s2', 1.2))
    names = {}
    ev = run_dir / 'object_init_evaluation.json'
    if ev.exists():   # evaluation-only label, for the operator's convenience
        names = {k: v.get('dominant') for k, v in json.loads(ev.read_text())['segments'].items()}
    plans = []
    for (hw, obj), lst in sorted(ordered_pass(run_dir, rows).items()):
        spec, g = G[hw]; n = 0; taken = []
        for rank, (r, mech) in enumerate(lst, 1):
            if k is not None and n >= k:
                break
            mm = r.get('mechanics') or {}
            if require_mechanics_pass and not (mm.get('slip_status') == 'PASS' and mm.get('twist_status') == 'PASS' and mm.get('squeeze_status') != 'FAIL'):
                why = 'mechanics not PASS (slip %s, twist %s, squeeze %s)' % (mm.get('slip_status'), mm.get('twist_status'), mm.get('squeeze_status'))
                skipped[why] = skipped.get(why, 0) + 1; continue
            # approach = pure translation at the goal orientation: waypoint i = goal pose shifted by (p_i - p_goal)
            M = np.asarray(r['world_from_mount']); P = np.asarray(r['trajectory']['waypoints_world_m']); Tt = np.asarray(r['world_from_tcp'])
            shift = lambda T, d: np.r_[np.c_[T[:3, :3], T[:3, 3] + d], [[0, 0, 0, 1]]]
            # slow contact zone: the last `zone` m before the goal (object position uncertainty = sensor_uncertainty_m),
            # where a pad may touch the tool earlier than planned; split the final edge there
            seg = P[-1] - P[-2] if len(P) > 1 else np.zeros(3); L = float(np.linalg.norm(seg))
            if L > zone:
                P = np.vstack([P[:-1], P[-1] - seg / L * zone, P[-1:]])
            mount_world = [shift(M, p - P[-1]) for p in P]; tcp_world = [shift(Tt, p - P[-1]) for p in P]
            # backups must be different grasps: skip a pose equal to an already selected one, also up to the
            # 180 deg turn about the approach axis (symmetric parallel jaws give the same grasp twice)
            Rf = M[:3, :3] @ np.diag([-1, -1, 1])
            if any(np.linalg.norm(M[:3, 3] - S[:3, 3]) < 1e-4 and min(np.abs(M[:3, :3] - S[:3, :3]).max(), np.abs(Rf - S[:3, :3]).max()) < 1e-4 for S in taken):
                continue
            reach = None
            if chain is not None:
                Fm = F if F is not None else np.eye(4)
                # the straight approach must be followable on ONE arm branch (dense continuation IK); the retreat is
                # the same line reversed, so it is covered too
                pf = path_feasibility(chain, np.linalg.inv(BW), Fm, mount_world, clearance=clearance)
                reach = dict(status=pf['status'], **{k2: v for k2, v in pf.items() if k2 not in ('status', 'waypoints')},
                             waypoints=[{k2: v for k2, v in f.items() if k2 != 'scope'} for f in pf['waypoints']],
                             flange_from_mount_source='given' if F is not None else 'ASSUMED identity (mount = tip link)',
                             scope='IK on one branch along the straight approach, joint limits, sigma_min' +
                                   ('; arm collision meshes vs observed points and support plane' if clearance else '; arm collision NOT checked (no collision meshes)'))
                if reach['status'] != 'REACHABLE':
                    skipped[reach.get('reason', 'unreachable')] = skipped.get(reach.get('reason', 'unreachable'), 0) + 1
                    continue
            fr = [v for v in ((r.get('mechanics') or {}).get(k) for k in ('slip_force_required_n', 'twist_force_required_n')) if v is not None]
            fmin = max(fr) if fr else None   # slip and (when estimated) twist both need at least this grip force
            fmax = float(spec.grip_force_n[1])
            mfull = r.get('mechanics') or {}; lift = (r['checks'].get('lift') or {})
            a_allow = mfull.get('accel_allowed_m_s2')
            can_lift = (lift.get('status') == 'PASS' and mfull.get('slip_status') == 'PASS' and mfull.get('twist_status') != 'FAIL'
                        and a_allow is not None and a_allow > 0)
            h = float(lift.get('lift_height_m') or 0.); up_d = h * up_b
            lift_steps = ([dict(step='move_linear', target='lift', offset_base_m=up_d.tolist(), max_acceleration_m_s2=min(a_allow, a_robot),
                                note='straight up along the support normal with the tool; acceleration = min(mechanics a_allow, robot limit)'),
                           dict(step='wait', duration_s=hold_s, note='hold: physical pick success = tool stays in the jaws'),
                           dict(step='move_linear', target='lower', offset_base_m=(-up_d).tolist(), max_acceleration_m_s2=min(a_allow, a_robot),
                                note='back down the same line; put the tool back where it was')] if can_lift else [])
            plan = dict(plan_id=f'{hw}__{obj}__rank{rank}', candidate_id=r['id'], selection_rank=rank, hardware=hw, object=obj,
                        object_label_evaluation_only=names.get(obj),
                        frame_id=base_link,
                        steps=[
                            dict(step='move_free', target='pregrasp', note='MoveIt plan with arm collision, reduced speed'),
                            dict(step='move_linear', target='approach', note='straight TCP line, fixed orientation (checked in the planner)',
                                 contact_zone=dict(last_waypoints=1, length_m=zone, max_speed_m_s=float(spec.closing_speed_m_s),
                                                   basis='object position uncertainty (sensor_uncertainty_m); speed = the gripper jaw closing speed (datasheet), i.e. contact no faster than the jaws themselves make it')),
                            dict(step='gripper_close', width_m=float(r['aperture_m']),
                                 force_n=dict(min_required=fmin, max_gripper=fmax, source='mechanics report (ASSUMED mass/mu)' if fmin else 'gripper spec only'),
                                 note='close to the planned hold width under force control'),
                            *lift_steps,
                            dict(step='gripper_open', width_m=float(g.width(r['open_joint']))),
                            dict(step='move_linear', target='retreat', note='approach reversed, jaws open')],
                        tcp_poses=dict(pregrasp=_pose(BW @ tcp_world[0], base_link), approach=[_pose(BW @ T, base_link) for T in tcp_world],
                                       retreat=[_pose(BW @ T, base_link) for T in tcp_world[::-1]]),
                        mount_poses=dict(approach=[_pose(BW @ T, base_link) for T in mount_world]),
                        flange_poses=([_pose(BW @ T @ np.linalg.inv(F), base_link) for T in mount_world] if F is not None else None),
                        status=dict(geometry=r['status'], mechanics_slip=mech.get('slip_status') if mech else 'NOT_EVALUATED',
                                    lift=lift.get('status', 'NOT_EVALUATED'), lift_included=can_lift, mechanics_twist=mfull.get('twist_status'),
                                    mechanics_squeeze=mfull.get('squeeze_status'), accel_allowed_m_s2=a_allow,
                                    worst_case_com_lever_m=mech.get('lever_worst_m') if mech else None,
                                    reachability=reach['status'] if reach else 'UNVERIFIED (no URDF given)',
                                    calibration_rms_mm=cal.get('rms_mm'), calibration_loo_max_mm=max(cal['leave_one_out_mm']) if cal.get('leave_one_out_mm') else None,
                                    arm_collision=(reach['arm_clearance']['status'] if reach and 'arm_clearance' in reach else
                                                   'UNVERIFIED (no collision meshes / no URDF; MoveIt with exported scene)'), executable=False,
                                    requires='human authorization; reduced speed; operator at the E-stop; dry run above the table first'),
                        reachability=reach)
            plans.append(plan); n += 1; taken.append(M)
    # planning scene for MoveIt: filtered observed points in the base frame + support plane(s)
    trimesh.PointCloud(scene_b).export(out_dir / 'scene_base.ply')
    save(out_dir / 'plans.json', dict(meaning='robot-frame grasp plans for ROS 2 / MoveIt; NOT executed, NOT physically validated',
                                      run=str(run_dir), calibration=str(calibration), calibration_source=cal.get('source'),
                                      selection_rule='per gripper and object: geometry PASS in mechanics-ranking order (slip PASS, smaller worst-case COM lever, score), else score; first k reachable',
                                      k=k, scene_point_cloud='scene_base.ply (frame_id=%s)' % base_link, support_plane_base=dict(normal=plane_b[0].tolist(), d=plane_b[1]),
                                      mechanics_pass_required=require_mechanics_pass, grasps_skipped=skipped, plans=plans))
    with open(out_dir / 'trial_log.csv', 'w', newline='') as f:
        csv.writer(f).writerow(['date', 'operator', 'plan_id', 'candidate_id', 'trial', 'authorized_by', 'speed_scaling',
                                'result(success/fail/aborted)', 'failure_reason', 'object_lifted_or_moved', 'collision', 'video_file', 'notes'])
    return plans
