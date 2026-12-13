"""KINEMATIC pick & place simulation of a planned grasp (no physics; executable=false; not a validation).

From a finished run: the planner's validated approach + closure, then with the tool rigidly attached to the jaws:
lift along the support normal, straight horizontal transfer, lower onto a free observed table spot, open, retreat
(the approach reversed at the place pose). Every segment is collision-checked with the planner's own rules:
gripper links as convex sweeps (`Scene.clear`), the carried tool as its voxelised solid with the environment
margin r = sqrt(3)/2 voxel + sensor uncertainty + clearance and the isolated-noise rule (>= environment_min_occupied_voxels).

Scene rebuild from the run directory (saved points/labels/plane/config, obstacle planes). APPROXIMATIONS, all on the
conservative side except the rim:
  - every observed object solid = occlusion-filled solid of its points on its recorded support plane, space-carved with
    the Label Factory depth maps exactly as in planning (FreeSpace) when the dataset is found; without the dataset
    NOT carved (bigger than in planning: the occlusion fill reaches behind the tool, under neighbouring objects);
  - unlabelled points within the segmentation eps of the tool = its unmasked rim, carried with it (the planner also
    requires the same geometric segment; that label is not saved in the run).
Place = pure translation of the tool on the table (orientation kept). Candidates on a grid of pitch 2r around the pick,
nearest first; valid if the placed tool is clear of every scene point by r, lies over OBSERVED table (every footprint
column has a table point within r) and does not overlap its old place. Physical success is NOT simulated: slip, twist
and squeeze-out are the separate mechanics report.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np, trimesh, yaml
from scipy.spatial import cKDTree
from .geometry_config import GeometryConfig
from .geometry_collision import Scene, swept
from .object_init import occlusion_filled_solid
from .models import check, save

SRC = Path(__file__).resolve().parents[1]


def _grippers():
    from .ur_hardware import CADGripper, HardwareSpec
    out = {}
    for f in (SRC / 'configs/grippers').glob('*.yaml'):
        s = HardwareSpec.model_validate(yaml.safe_load(f.read_text())); out[s.name] = CADGripper(s)
    return out


def free_space(dataset, cfg):
    """FreeSpace of the dataset's depth maps, built as in `object_init.select_targets_by_masks` (same frames, margin)."""
    from .models import Capture
    from .object_init import FreeSpace
    ref = Capture(dataset, load_objects=False)
    rp = ref.root / 'reconstruction/metric_alignment/depth_scale_report.json'
    e = float(json.loads(rp.read_text())['median_absolute_depth_error_m']) if rp.exists() else 0.
    fs = FreeSpace(cfg.voxel_m, e, cfg.segmentation_alpha)
    for i in np.linspace(0, len(ref.poses) - 1, min(cfg.evidence_frames, len(ref.poses))).astype(int):
        po = ref.poses[i]; _, depth, _ = ref.frame(po['frame_id']); fs.add(po['camera_from_world'], ref.K, depth, cfg.pixel_stride)
    return fs


def load_run(run_dir, dataset=None):
    """dataset: Label Factory scene for space carving; default <repo>/../data/<dataset_id> if it exists."""
    run_dir = Path(run_dir)
    ec = json.loads((run_dir / 'effective_config.json').read_text())
    cfg = GeometryConfig.model_validate({k: v for k, v in ec.items() if k in GeometryConfig.model_fields})
    z = np.load(run_dir / 'reconstruction.npz'); rec = SimpleNamespace(points=z['points'], labels=z['labels'], plane=z['plane'])
    oi = json.loads((run_dir / 'object_init.json').read_text()); prm = {r['name']: r['value'] for r in oi['parameters']}
    dataset = Path(dataset) if dataset else SRC.parent / 'data' / str(ec.get('dataset_id', ''))
    fs = free_space(dataset, cfg) if cfg.space_carving and ec.get('dataset_id') and (dataset / 'camera.json').exists() else None
    base = {v['object']: v['local_support_plane']['plane'] for v in oi.get('target_selection', {}).get('instances', {}).values()
            if isinstance(v, dict) and 'local_support_plane' in v and 'object' in v}
    objs = []
    for k in sorted(set(rec.labels.tolist()) - {0}):
        n = f'target_{k:02d}'
        mesh, _ = occlusion_filled_solid(rec.points[rec.labels == k], np.asarray(base.get(n, rec.plane), float), cfg.voxel_m,
                                         prm.get('solid_lateral_radius_m'), free=fs)
        objs.append(SimpleNamespace(id=int(k), name=n, mesh=mesh, source='observed', kind='observed'))
    rec.space_carved = fs is not None
    planes = [trimesh.load(p) for p in sorted(run_dir.glob('obstacle_plane_*.ply'))]
    return cfg, rec, SimpleNamespace(objects=objs), planes, prm


def carried_voxels(mesh, tool_pts, other_pts, up, cell):
    """Voxel centres of the CARRIED tool. The occlusion-filled solid reaches the table under every observed column
    (conservative as an obstacle), but a tool lying ON something (e.g. a cube) would then carry that support with it.
    Per column (lateral radius = cell): non-tool points BELOW the column's lowest tool observation are its support,
    and the tool ends there; voxels below the highest such support point are dropped. Non-tool points ABOVE the tool
    are kept as obstacles (something resting on the tool still blocks the lift)."""
    V = mesh.voxelized(cell).fill().points; up = np.asarray(up, float) / np.linalg.norm(up)
    e1 = np.cross(up, [1., 0, 0] if abs(up[0]) < .9 else [0, 1., 0]); e1 /= np.linalg.norm(e1); B = np.c_[e1, np.cross(up, e1)]
    if not len(other_pts):
        return V, 0
    zt = tool_pts @ up; zo = other_pts @ up; tt = cKDTree(tool_pts @ B); to = cKDTree(other_pts @ B); keep = np.ones(len(V), bool)
    for i, (xy, z) in enumerate(zip(V @ B, V @ up)):
        jt = tt.query_ball_point(xy, cell)   # the tool is observed in this column
        if not jt:
            continue
        lo = zt[jt].min(); jo = [j for j in to.query_ball_point(xy, cell) if zo[j] < lo]
        if jo and z < zo[jo].max():
            keep[i] = False
    return V[keep], int((~keep).sum())


def carried_hits(scene, V, d, rad, cfg):
    """Scene points the body voxels V sweep into along the straight segment d (start excluded only through the
    caller's choice of segment; here every point within rad of the swept voxels counts). Steps <= rad/2, query radius
    rad + step/2 covers the continuous segment. Returns indices (isolated-noise rule applied by the caller)."""
    L = float(np.linalg.norm(d)); n = max(1, int(np.ceil(L / (rad / 2)))); step = L / n; hit = set()
    t = cKDTree(scene.points)
    for s in np.linspace(0, 1, n + 1):
        for js in t.query_ball_point(V + s * np.asarray(d), rad + step / 2):
            hit.update(js)
    return np.fromiter(hit, int, len(hit))


def vertical(scene, g, A, q, V, up, h, cfg, name):
    """Vertical move by h along `up` (lift, or lower read backwards) of the gripper (convex link sweeps, full margins)
    and the carried voxels V. A scene point is hit only if it lies in the tool's vertical SHADOW (lateral distance to
    a voxel centre <= rho = sqrt(2)/2 voxel + clearance, the in-plane voxel half-diagonal) and ABOVE the tool's top
    in that column (more than half a voxel, at most h + r higher). A pure vertical motion keeps every lateral distance:
    things beside the tool (neighbours, walls, cubes it leans on) cannot be hit, things above it can. The sensor
    uncertainty is not added laterally: tool and neighbour come from the same reconstruction and their observed rest
    state (no interpenetration) fixes their lateral relation; residual risk: an overhang within 4 mm of the tool's edge."""
    up = np.asarray(up, float) / np.linalg.norm(up); B_ = A.copy(); B_[:3, 3] += h * up
    r = scene.clear([swept(a, b) for a, b in zip(g.parts(A, q), g.parts(B_, q))])
    if r['status'] != 'PASS':
        return check(False, segment=name, part='gripper', **{k: v for k, v in r.items() if k != 'status'})
    e1 = np.cross(up, [1., 0, 0] if abs(up[0]) < .9 else [0, 1., 0]); e1 /= np.linalg.norm(e1); Bm = np.c_[e1, np.cross(up, e1)]
    rho = np.sqrt(2) / 2 * cfg.voxel_m + cfg.environment_clearance_m
    rad = np.sqrt(3) / 2 * cfg.voxel_m + cfg.sensor_uncertainty_m + cfg.environment_clearance_m
    P = scene.points; zp = P @ up; zv = V @ up; near = np.flatnonzero((zp > zv.min()) & (zp <= zv.max() + h + rad)); hit = []
    if len(near):
        for i, js in zip(near, cKDTree(V @ Bm).query_ball_point(P[near] @ Bm, rho)):
            if js:
                top = zv[js].max()
                if top + cfg.voxel_m / 2 < zp[i] <= top + h + rad:
                    hit.append(i)
    n = scene._unique_voxels(np.asarray(hit, int))
    if n >= cfg.environment_min_occupied_voxels:
        return check(False, segment=name, part='carried_object', occupied_voxels_hit=n, witness_world_m=P[hit[0]], witness_label=int(scene.labels[hit[0]]))
    return check(True, segment=name, shadow_radius_m=float(rho), height_m=float(h))


def _segment(scene, g, A, B, q, V, rad, cfg, name):
    r = scene.clear([swept(a, b) for a, b in zip(g.parts(A, q), g.parts(B, q))])
    if r['status'] != 'PASS':
        return check(False, segment=name, part='gripper', **{k: v for k, v in r.items() if k != 'status'})
    if V is not None:
        h = carried_hits(scene, V, B[:3, 3] - A[:3, 3], rad, cfg); n = scene._unique_voxels(h)
        if n >= cfg.environment_min_occupied_voxels:
            return check(False, segment=name, part='carried_object', occupied_voxels_hit=n, witness_world_m=scene.points[h[0]])
    return check(True, segment=name)


def find_place(scene, table_xyz, V0, up, rad, cfg, max_radius_m):
    """Nearest pure-translation placement on observed free table; returns (d, info) or (None, info)."""
    e1 = np.cross(up, [1., 0, 0] if abs(up[0]) < .9 else [0, 1., 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    pitch = 2 * rad; k = int(max_radius_m / pitch)
    grid = [(i * pitch, j * pitch) for i in range(-k, k + 1) for j in range(-k, k + 1) if 0 < np.hypot(i, j) * pitch <= max_radius_m]
    grid.sort(key=lambda u: np.hypot(*u))
    st = cKDTree(scene.points); tt = cKDTree(table_xyz @ np.c_[e1, e2]); old = cKDTree(V0); tried = 0
    cols = np.unique(np.round(V0 @ np.c_[e1, e2] / cfg.voxel_m).astype(int), axis=0) * cfg.voxel_m   # footprint columns
    for a, b in grid:
        d = a * e1 + b * e2; V = V0 + d; tried += 1
        if np.isfinite(old.query(V, distance_upper_bound=rad)[0]).any():
            continue   # overlaps (or touches) the old place: not "moved aside"
        if not np.isfinite(tt.query(cols + [a, b], distance_upper_bound=rad)[0]).all():
            continue   # some footprint column has no observed table under it (edge / unobserved)
        hits = [i for js in st.query_ball_point(V, rad) for i in js]
        if scene._unique_voxels(np.unique(np.asarray(hits, int))) >= cfg.environment_min_occupied_voxels:
            continue
        return d, dict(tried=tried, distance_m=float(np.hypot(a, b)), grid_pitch_m=pitch)
    return None, dict(tried=tried, reason='no free observed table spot within max_radius_m')


def simulate(run_dir, cand, g, cfg, rec, cap, planes, prm, transfer_heights=(.03, .06, .1, .15), max_radius_m=.25):
    """One candidate. transfer_heights: lift heights tried in order (task parameters, the lowest clear one is used)."""
    o = next(x for x in cap.objects if x.name == cand['object_instance'])
    up = np.asarray(rec.plane[:3], float); up /= np.linalg.norm(up)
    # attached rim: unlabelled points within eps of the tool move with it (see module doc)
    T = rec.points[rec.labels == o.id]; eps = prm['dbscan_eps_m']
    rim = (rec.labels == 0) & np.isfinite(cKDTree(T).query(rec.points, distance_upper_bound=eps)[0])
    rec2 = SimpleNamespace(points=rec.points, labels=np.where(rim, o.id, rec.labels), plane=rec.plane)
    scene = Scene(cap, rec2, o, cfg, planes)
    rad = np.sqrt(3) / 2 * cfg.voxel_m + cfg.sensor_uncertainty_m + cfg.environment_clearance_m
    M = np.asarray(cand['world_from_mount'], float); q = cand['joint']; qo = cand['open_joint']
    oc = (cand['checks'].get('closure') or {}).get('observed_closure') or {}
    _, tcp, _ = g.contact_geometry(q); shift = oc.get('object_shift_tcp_x_m', 0.) * (M @ tcp)[:3, 0]
    oth = rec.points[(rec2.labels != o.id) & (rec.points @ up + rec.plane[3] > cfg.environment_ignore_table_band_m)]
    tp = rec.points[rec2.labels == o.id]
    V0, dropped = carried_voxels(o.mesh, tp, oth, up, cfg.voxel_m); V0 = V0 + shift            # transfer / placement
    body = trimesh.voxel.ops.points_to_marching_cubes(V0, pitch=cfg.voxel_m)   # display only
    out = dict(candidate_id=cand['id'], hardware=cand['hardware'], object=o.name, geometry_status=cand['status'],
               scope='KINEMATIC simulation: tool rigidly attached after closing; no physics (slip/twist in the mechanics report); executable=false',
               approximations=['object solids rebuilt ' + ('space-carved as in planning' if getattr(rec, 'space_carved', False) else 'WITHOUT space carving (dataset not found; conservative)'), 'rim = unlabelled points within eps of the tool (segment label not saved)'],
               margin_m=float(rad), closing_push_m=float(np.linalg.norm(shift)), support_voxels_dropped=dropped)
    if cand['status'] != 'PASS':
        out.update(status='FAIL', reason='candidate is not geometry PASS'); return out, None
    table = rec.points[(rec.labels == 0) & (rec.points @ up + rec.plane[3] <= cfg.environment_ignore_table_band_m)]
    d, pinfo = find_place(scene, table, V0, up, rad, cfg, max_radius_m); out['place_search'] = pinfo
    if d is None:
        out.update(status='FAIL', reason=pinfo['reason']); return out, None
    segs = []; path = None
    for h in transfer_heights:
        up_m = lambda A, s: np.r_[np.c_[A[:3, :3], A[:3, 3] + s], [[0, 0, 0, 1]]]
        M1 = up_m(M, h * up); M2 = up_m(M1, d); M3 = up_m(M, d)
        s1 = vertical(scene, g, M, q, V0, up, h, cfg, 'lift')   # V0 includes the closing push
        s2 = _segment(scene, g, M1, M2, q, V0 + h * up, rad, cfg, 'transfer')
        s3 = vertical(scene, g, M3, q, V0 + d, up, h, cfg, 'lower')   # lowering = the lift reversed at the place
        segs = [s1, s2, s3]
        if all(s['status'] == 'PASS' for s in segs):
            path = (h, M1, M2, M3); break
    out['transfer_attempts_last'] = segs
    if path is None:
        out.update(status='FAIL', reason='no collision-free lift/transfer/lower up to the highest transfer height'); return out, None
    h, M1, M2, M3 = path
    opn = scene.closure(g, M3, q, qo, env_only=True)
    P = np.asarray(cand['trajectory']['waypoints_world_m']); rets = []
    for a, b in zip(P[::-1][:-1], P[::-1][1:]):   # approach reversed, shifted to the place, jaws open
        A = M3.copy(); A[:3, 3] += a - P[-1]; B = M3.copy(); B[:3, 3] += b - P[-1]
        rets.append(_segment(scene, g, A, B, qo, None, rad, cfg, 'retreat'))
    ret = next((r for r in rets if r['status'] != 'PASS'), check(True, segment='retreat'))
    out.update(open_at_place=opn['status'], retreat=ret['status'], transfer_height_m=h, place_translation_m=d.tolist(),
               place_distance_m=pinfo['distance_m'], segments=segs + [dict(segment='open', status=opn['status']), ret])
    out['status'] = 'PASS' if opn['status'] == 'PASS' and ret['status'] == 'PASS' else 'FAIL'
    if out['status'] == 'FAIL':
        out['reason'] = 'opening or retreat at the place pose collides'
    return out, dict(M=M, M1=M1, M2=M2, M3=M3, q=q, qo=qo, body=body, d=d, P=P, shift=shift)


def animate(path_out, scene_pts, labels, g, cand, path, title):
    """Plotly animation in the run's world frame (same style as replay_*.html)."""
    import plotly.graph_objects as go
    M, M1, M2, M3, q, qo, body, d, P = (path[k] for k in ('M', 'M1', 'M2', 'M3', 'q', 'qo', 'body', 'd', 'P'))
    sel = np.random.default_rng(0).choice(len(scene_pts), min(40000, len(scene_pts)), replace=False)
    base = [go.Scatter3d(x=scene_pts[sel, 0], y=scene_pts[sel, 1], z=scene_pts[sel, 2], mode='markers',
                         marker=dict(size=1.5, color=labels[sel], colorscale='Viridis'), name='observed scene')]
    local = {}
    for part in g.parts(np.eye(4), qo):
        m = part.raw.copy(); m.merge_vertices(digits_vertex=5)
        local[part.name] = m.simplify_quadric_decimation(face_count=400) if len(m.faces) > 400 else m
    bm = body.simplify_quadric_decimation(face_count=800) if len(body.faces) > 800 else body
    sh = lambda A, s: np.r_[np.c_[A[:3, :3], A[:3, 3] + s], [[0, 0, 0, 1]]]
    lin = lambda A, B, n: [sh(A, t * (B[:3, 3] - A[:3, 3])) for t in np.linspace(0, 1, n)]
    st = [(sh(M, p - P[-1]), qo, 0., 'approach') for p in P[::max(1, len(P) // 8)]]
    st += [(M, j, 0., 'close') for j in np.linspace(qo, q, 6)]
    st += [(A, q, None, 'lift') for A in lin(M, M1, 6)] + [(A, q, None, 'transfer') for A in lin(M1, M2, 12)] + [(A, q, None, 'lower') for A in lin(M2, M3, 6)]
    st += [(M3, j, 'placed', 'open') for j in np.linspace(q, qo, 6)] + [(sh(M3, p - P[-1]), qo, 'placed', 'retreat') for p in P[::-1][::max(1, len(P) // 8)]]
    mt = lambda m, T, name, color: go.Mesh3d(x=(v := m.vertices @ T[:3, :3].T + T[:3, 3])[:, 0], y=v[:, 1], z=v[:, 2], i=m.faces[:, 0], j=m.faces[:, 1], k=m.faces[:, 2], color=color, opacity=.9, name=name, flatshading=True)
    traces = list(base); frames = []; moving = list(range(len(traces), len(traces) + len(local) + 1))
    for i, (A, j, carried, phase) in enumerate(st):
        fk = g.fk(j)
        # before closing: the tool where it lay; carried: moves with the mount; placed: at the place
        Tb = sh(np.eye(4), -path['shift']) if carried == 0. else (sh(np.eye(4), d) if carried == 'placed' else sh(np.eye(4), A[:3, 3] - M[:3, 3]))
        data = [mt(m, A @ fk[n], n, '#d8625a') for n, m in local.items()] + [mt(bm, Tb, 'tool (observed solid)', '#4a90d9')]
        if i == 0:
            traces += data
        frames.append(go.Frame(name=str(i), data=data, traces=moving, layout=dict(title=f'{title} / {phase} / kinematic, executable=false')))
    f = go.Figure(traces, frames=frames)
    f.update_layout(title=title + ' — kinematic pick & place (no physics)', height=850, scene=dict(aspectmode='data'),
                    updatemenus=[dict(type='buttons', buttons=[dict(label='Lejátszás', method='animate', args=[None, dict(frame=dict(duration=180, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
                                                               dict(label='Szünet', method='animate', args=[[None], dict(mode='immediate', frame=dict(duration=0, redraw=False))])])],
                    sliders=[dict(steps=[dict(label=str(i), method='animate', args=[[str(i)], dict(mode='immediate', frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for i in range(len(frames))])])
    f.write_html(path_out, include_plotlyjs='cdn')


def run(run_dir, out_dir, candidate=None, per_object=1):
    """Default: per (gripper, object) the mechanics-ranked geometry PASS candidates in order until `per_object` succeed."""
    from .robot_export import ordered_pass
    run_dir, out_dir = Path(run_dir), Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cfg, rec, cap, planes, prm = load_run(run_dir); G = _grippers()
    rows = json.loads((run_dir / 'all_candidates.json').read_text())
    groups = ({('', ''): [(next(r for r in rows if r['id'] == candidate), None)]} if candidate else ordered_pass(run_dir, rows))
    res = []
    for (hw, obj), lst in sorted(groups.items()):
        ok = 0
        for r, _ in lst:
            rep, path = simulate(run_dir, r, G[r['hardware']], cfg, rec, cap, planes, prm); res.append(rep)
            if path is not None:
                fn = f"pick_place_{r['id']}.html"; animate(out_dir / fn, rec.points, rec.labels, G[r['hardware']], r, path, r['id']); rep['animation'] = fn
                ok += 1
            if ok >= per_object or len([x for x in res if x['hardware'] == r['hardware'] and x['object'] == r['object_instance']]) >= 10:
                break   # at most 10 tries per (gripper, object)
    save(out_dir / 'pick_place_sim.json', dict(meaning='KINEMATIC pick & place simulation, not physics, not executed', run=str(run_dir), results=res))
    return res
