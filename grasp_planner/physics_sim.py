"""PHYSICS pick & place simulation (MuJoCo) of a planned grasp. Evaluation only: never a gate, executable=false.

Input: a geometry-PASS candidate and its collision-free kinematic pick & place path (`pick_place_sim.simulate`).
Model (table frame: z = support normal, origin on the support plane):
  environment  height field of every observed point except the tool and its rim (cell = voxel; table band = 0),
               i.e. table, other tools, cubes, with their unobserved undersides filled (column maxima); clamped to the tool's
               bottom under it and within sqrt(3)/2 voxel + sensor_uncertainty beside it (support only)
  tool         free body: the CARRIED voxel body (stops at its observed support) as convex hulls of small k-means
               voxel clusters (cut at the table), uniform density, mass from the mechanics interval
  gripper      base = free body welded (stiff weld) to a mocap target following the kinematic path (a teleported mocap
               body has zero velocity, so velocity-based friction would never drag the tool); each PAD face (box) on a
               slide joint along the jaw axis, position actuator force-limited to the datasheet F_max, closing at the
               datasheet jaw speed. Non-pad links are not simulated (their collisions are the kinematic checks).
               RG2/RG6 fingertips move on an arc; here the pads only slide along the jaw axis (approximation).
  contact      friction mu (slide), mu*rho (torsional; rho = contact-patch lever from the observed closure, the same
               model as the mechanics report), condim 4. Cases: worst (mu_min, m_max, COM moved by its estimated radius to the side
               that maximises the gravity torque about the jaw axis: non-uniform density) and best (mu_max, m_min, uniform COM).
Motions: trapezoidal speed profile, v_max (task parameter) and a_max = transport_acceleration_max_m_s2 (robot limit).
Measured: tool pose relative to the gripper base (slip / twist while carried), pad contact at the top, final pose
error at the place, drop. Physical success is NOT claimed: assumed mass/friction, rigid contacts, simplified pads.
"""
import json
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial.transform import Rotation
from .models import save


def _table_frame(plane, origin):
    n = np.asarray(plane[:3], float); n /= np.linalg.norm(n)
    o = np.asarray(origin, float) - (np.asarray(origin) @ n + plane[3]) * n   # projection onto the plane
    x = np.cross(n, [0, 1., 0]) if abs(n[1]) < .9 else np.cross(n, [1., 0, 0]); x /= np.linalg.norm(x)
    R = np.c_[x, np.cross(n, x), n]; T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = -R.T @ o
    return T   # table_from_world


def _verts(v):
    return ' '.join(f'{x:.6f}' for x in np.asarray(v).ravel())


def _quat(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat(); return np.array([w, x, y, z])


def build(g, cand, scene_pts, scene_labels, tool_id, rim, V_tool, plane, cfg, mass, mu, rho, F, path_world, cell, com_shift=None):
    """Returns (mjcf xml, hfield array, table_from_world, meta). com_shift (world, m): the tool's COM is moved by it from the
    uniform-density centroid (non-uniform density, e.g. steel head / plastic handle); mass and inertia then come from an
    explicit <inertial> (voxel point masses about the shifted COM), the geoms only give the contact shape."""
    M = path_world['M']; Tt = _table_frame(plane, M[:3, 3])
    pts = scene_pts @ Tt[:3, :3].T + Tt[:3, 3]; V = V_tool @ Tt[:3, :3].T + Tt[:3, 3]
    # height field over pick and place (+ margin)
    mid = [Tt @ np.r_[path_world[k][:3, 3], 1] for k in ('M', 'M3')]
    lo = np.minimum(*[m[:2] for m in mid]) - .15; hi = np.maximum(*[m[:2] for m in mid]) + .15
    nx, ny = (np.ceil((hi - lo) / cell).astype(int) + 1)
    env = (scene_labels != tool_id) & ~rim; E = pts[env]
    ij = np.floor((E[:, :2] - lo) / cell).astype(int); ok = (ij >= 0).all(1) & (ij[:, 0] < nx) & (ij[:, 1] < ny)
    H = np.zeros((ny, nx)); band = float(cfg.environment_ignore_table_band_m)
    for (i, j), z in zip(ij[ok], E[ok, 2]):
        if z > band:
            H[j, i] = max(H[j, i], z)
    # under the tool and within r = sqrt(3)/2 voxel + sensor_uncertainty beside it (+1 cell: the height field
    # interpolates between grid points) the environment is only the tool's SUPPORT: clamped to the tool's bottom.
    # Above the tool the kinematic vertical check found nothing; beside it, within r, tool model and neighbour are not
    # separable (voxel + sensor error) and a pure vertical lift cannot be blocked by them (same shadow rule).
    nd = int(np.ceil((np.sqrt(3) / 2 * cell + cfg.sensor_uncertainty_m) / cell)) + 1; dd = range(-nd, nd + 1)
    vij = np.floor((V[:, :2] - lo) / cell).astype(int); bot = np.full((ny, nx), np.inf)
    for (i, j), z in zip(vij, V[:, 2] - cell / 2):
        for di in dd:
            for dj in dd:
                if 0 <= j + dj < ny and 0 <= i + di < nx:
                    bot[j + dj, i + di] = min(bot[j + dj, i + di], z)
    clamped = int((H > bot).sum()); H = np.minimum(H, np.maximum(bot, 0.))
    zmax = max(float(H.max()), .01)
    surf = trimesh.voxel.ops.points_to_marching_cubes(V, pitch=cell)   # display only
    # tool: convex hulls of k-means clusters of the carried voxels (corners), cut at the table (z = 0: the voxel grid
    # is not aligned with the plane, uncut the bottom layer wedges into the table). Few hulls keep the contact count
    # solvable (thousands of exact voxel boxes gave ~4000 table contacts and a non-converged solver). Over-approximation:
    # concavities inside one cluster are filled (cluster extent ~ tool length / n^(1/3)).
    hulls, n_vox = tool_hulls(V, cell)
    vol = len(V) * cell ** 3; com = V.mean(0); dens = mass / vol
    # gripper: pads at the open joint, in the mount frame
    qo = cand['open_joint']; fk = g.fk(qo); pads = [p for p in g.parts(np.eye(4), qo) if p.pad]
    fr = f'{mu:.4f} {mu * rho:.6f} 0.0001'
    a = ['<mujoco model="pick_place"><option timestep="0.0005" gravity="0 0 -9.80665" cone="elliptic" impratio="10" iterations="200" ls_iterations="50"/><default><geom solref="0.002 1" solimp="0.95 0.99 0.0005"/></default>',
         '<asset>', f'<hfield name="env" nrow="{ny}" ncol="{nx}" size="{(nx - 1) * cell / 2:.6f} {(ny - 1) * cell / 2:.6f} {zmax:.6f} 0.01"/>']
    a += [f'<mesh name="tool{k}" vertex="{_verts(h - com)}"/>' for k, h in enumerate(hulls)]
    a += ['</asset><worldbody>',
          f'<geom name="env" type="hfield" hfield="env" pos="{(lo[0] + hi[0]) / 2:.6f} {(lo[1] + hi[1]) / 2:.6f} 0" friction="{fr}" condim="4"/>',
          f'<body name="tool" pos="{_verts(com)}"><freejoint/>']
    if com_shift is not None:
        sh = Tt[:3, :3] @ np.asarray(com_shift, float); r = V - com - sh; mi = mass / len(V)
        I = mi * ((r * r).sum() * np.eye(3) - r.T @ r) + mass * cell ** 2 / 6 * np.eye(3)
        a += [f'<inertial pos="{_verts(sh)}" mass="{mass:.6f}" fullinertia="{I[0, 0]:.4e} {I[1, 1]:.4e} {I[2, 2]:.4e} {I[0, 1]:.4e} {I[0, 2]:.4e} {I[1, 2]:.4e}"/>']
    a += [f'<geom type="mesh" mesh="tool{k}" mass="{mass * n / len(V):.6f}" friction="{fr}" condim="4"/>' for k, n in enumerate(n_vox)]
    a += ['</body>', '<body name="target" mocap="true" pos="0 0 1"/>',
          '<body name="base" pos="0 0 1"><freejoint name="base"/><inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>']
    w_open = g.width(qo)
    for k, p in enumerate(pads):
        c, h = pad_box(p, cell)
        a += [f'<body name="pad{k}"><joint name="slide{k}" type="slide" axis="{-p.side} 0 0" range="0 {w_open / 2 + .005:.6f}" damping="40" armature="0.01"/>',
              f'<geom type="box" pos="{_verts(c)}" size="{_verts(h)}" mass="0.05" friction="{fr}" condim="4"/></body>']
    a += ['</body></worldbody><equality><weld body1="base" body2="target" solref="0.002 1"/></equality><actuator>']
    a += [f'<position joint="slide{k}" kp="{F / 0.002:.1f}" forcelimited="true" forcerange="{-F:.2f} {F:.2f}" ctrlrange="0 {w_open / 2 + .005:.6f}"/>' for k in range(len(pads))]
    a += ['</actuator></mujoco>']
    meta = dict(table_from_world=Tt, hfield=dict(rows=int(ny), cols=int(nx), cell_m=cell, zmax_m=zmax, cells_clamped_under_tool=clamped), tool_parts=len(hulls),
                tool_com_table=com, tool_com_shift_m=None if com_shift is None else list(map(float, com_shift)), tool_volume_m3=float(vol), pad_count=len(pads), w_open=w_open, tool_display=(surf.vertices - com, surf.faces))
    return '\n'.join(a), H / zmax, meta


def pad_box(p, thick):
    """The flat inner pad face of a fingertip part (mount frame) as a box: face vertices = within 0.4 mm of the
    innermost jaw-axis coordinate (same rule as pad_footprints), extruded outward by `thick`. The rest of the finger
    (its convex hull fills the L-shaped 2FG7 fingertip and reaches past the face) is not simulated."""
    v = p.raw.vertices @ p.T[:3, :3].T + p.T[:3, 3]; s = 1 if v[:, 0].mean() > 0 else -1
    f = v[s * v[:, 0] < (s * v[:, 0]).min() + .0004]; x0 = f[:, 0].mean()
    lo, hi = f[:, 1:].min(0), f[:, 1:].max(0)
    return np.r_[x0 + s * thick / 2, (lo + hi) / 2], np.r_[thick / 2, (hi - lo) / 2]


def tool_hulls(V, cell, per_cluster=6, max_parts=1024):
    """Carried voxels (table frame) -> convex hull vertex arrays of k-means clusters, z clipped at 0, + voxel counts."""
    from scipy.cluster.vq import kmeans2
    k = int(np.clip(len(V) // per_cluster, 1, max_parts))
    _, lab = kmeans2(V, k, seed=0, minit='++') if k > 1 else (None, np.zeros(len(V), int))
    C = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * cell
    out, n = [], []
    for c in np.unique(lab):
        P = (V[lab == c][:, None] + C).reshape(-1, 3); P[:, 2] = np.maximum(P[:, 2], 0.)
        h = trimesh.convex.convex_hull(P)
        if h.volume > 0:
            out.append(np.asarray(h.vertices)); n.append(int((lab == c).sum()))
    return out, n


def _profile(L, v, a, dt):
    """Trapezoidal distance-over-time samples from 0 to L."""
    if L <= 0:
        return np.zeros(1)
    ta = min(v / a, np.sqrt(L / a)); vp = a * ta; tc = max(0., (L - a * ta * ta) / vp); T = 2 * ta + tc
    t = np.arange(0, T + dt, dt); s = np.where(t < ta, .5 * a * t ** 2, np.where(t < ta + tc, .5 * a * ta ** 2 + vp * (t - ta),
                                                                                 L - .5 * a * np.clip(T - t, 0, None) ** 2))
    return np.clip(s, 0, L)


def run_case(xml, H, meta, path_world, g, cand, F, v_max, a_max, closing_speed, record_every=.05, hold_s=0.):
    """hold_s > 0 (probe lift): after M -> M1 the gripper holds still for hold_s; the wrench the pads apply to the tool
    (what a wrist force-torque sensor sees after taring the gripper) and the tool slip / jaw-width change during the
    hold are reported under 'probe'."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml); m.hfield_data[:] = H.ravel(); d = mujoco.MjData(m)
    Tt = meta['table_from_world']; dt = m.opt.timestep; tool = m.body('tool').id
    pose = lambda T: (T[:3, 3], _quat(T[:3, :3]))
    Mt = {k: Tt @ path_world[k] for k in ('M', 'M1', 'M2', 'M3')}
    frames = []; t_rec = [0.]

    base = m.body('base').id; qb = m.jnt_qposadr[m.joint('base').id]
    qs = [m.jnt_qposadr[m.joint(f'slide{k}').id] for k in range(meta['pad_count'])]

    def set_base(T):
        p, qt = pose(T); d.mocap_pos[0] = p; d.mocap_quat[0] = qt

    def step(n=1):
        for _ in range(int(n)):
            mujoco.mj_step(m, d)
            if d.time >= t_rec[0]:
                t_rec[0] += record_every
                frames.append(dict(t=float(d.time), base=_mat(d.xpos[base], d.xquat[base]), tool=_mat(d.xpos[tool], d.xquat[tool]),
                                   slide=[float(d.qpos[i]) for i in qs]))

    def rel():
        Tb = _mat(d.xpos[base], d.xquat[base]); To = _mat(d.xpos[tool], d.xquat[tool]); return np.linalg.inv(Tb) @ To

    def pad_contacts():
        s = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if tool in (b1, b2):
                o = b2 if b1 == tool else b1
                if m.body(o).name.startswith('pad'):
                    s.add(m.body(o).name)
        return s

    set_base(Mt['M']); d.qpos[qb:qb + 3], d.qpos[qb + 3:qb + 7] = pose(Mt['M']); mujoco.mj_forward(m, d)
    tool0 = _mat(d.xpos[tool], d.xquat[tool])
    step(.5 / dt)                                                       # settle on the environment, jaws open
    settle = _mat(d.xpos[tool], d.xquat[tool]); settle_mm = float(1e3 * np.linalg.norm(settle[:3, 3] - tool0[:3, 3]))
    target = meta['w_open'] / 2 + .005
    for c in np.arange(0, target, closing_speed * dt):                   # close at the jaw speed, force-limited
        d.ctrl[:] = c; step(1)
        if len(pad_contacts()) == meta['pad_count'] and np.all(np.abs(d.actuator_force) >= .95 * F):
            break
    d.ctrl[:] = target; step(.3 / dt)                                    # squeeze
    R0 = rel(); squeezed = len(pad_contacts()) == meta['pad_count']; drift = []; probe = None

    def wrench():
        """Sum of contact forces on the tool from the pads (world) and its torque about the contact centroid; env contacts counted."""
        f, P, env = [], [], 0
        for i, c in enumerate(d.contact[:d.ncon]):
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if tool not in (b1, b2):
                continue
            o = b2 if b1 == tool else b1
            if not m.body(o).name.startswith('pad'):
                env += 1; continue
            f6 = np.zeros(6); mujoco.mj_contactForce(m, d, i, f6)
            fw = np.asarray(c.frame).reshape(3, 3).T @ f6[:3]   # MuJoCo: force of geom1 on geom2
            f.append(fw if b2 == tool else -fw); P.append(np.array(c.pos))
        if not f:
            return np.zeros(3), np.zeros(3), env
        f, P = np.array(f), np.array(P); c0 = P.mean(0)
        return f.sum(0), np.cross(P - c0, f).sum(0), env
    for A, B in (('M', 'M1'), ('M1', 'M2'), ('M2', 'M3')):
        pa, pb = Mt[A][:3, 3], Mt[B][:3, 3]; L = np.linalg.norm(pb - pa)
        for s in _profile(L, v_max, a_max, dt):
            T = Mt[A].copy(); T[:3, 3] = pa + (pb - pa) * (s / L if L else 0); set_base(T); step(1)
            Rr = np.linalg.inv(R0) @ rel(); drift.append((1e3 * np.linalg.norm(Rr[:3, 3]), np.degrees(Rotation.from_matrix(Rr[:3, :3]).magnitude())))
        if B == 'M1' and hold_s:
            r0 = rel(); w0 = [float(d.qpos[i]) for i in qs]; acc = []
            n_hold = int(hold_s / dt)
            for k in range(n_hold):
                step(1)
                if k >= n_hold - int(.2 / dt):   # average over the last 0.2 s of the hold
                    acc.append(wrench())
            Rr = np.linalg.inv(r0) @ rel(); up = np.array([0, 0, 1.])   # MuJoCo world = table frame: z = support normal
            Fm = np.mean([a[0] for a in acc], 0); Tm = np.mean([a[1] for a in acc], 0); env = max(a[2] for a in acc)
            mh = float(Fm @ up / 9.81)
            probe = dict(lift_m=float(np.linalg.norm(Mt['M1'][:3, 3] - Mt['M'][:3, 3])), hold_s=hold_s,
                         slip_during_hold_mm=float(1e3 * np.linalg.norm(Rr[:3, 3])), twist_during_hold_deg=float(np.degrees(Rotation.from_matrix(Rr[:3, :3]).magnitude())),
                         jaw_change_mm=float(1e3 * max(abs(float(d.qpos[i]) - w) for i, w in zip(qs, w0))),
                         force_on_tool_n=Fm.tolist(), torque_about_contacts_nm=Tm.tolist(), env_contacts=int(env),
                         mass_estimate_kg=mh, lever_estimate_m=float(np.linalg.norm(Tm - (Tm @ up) * up) / (mh * 9.81)) if mh > 1e-6 else None)
        if B == 'M2':
            top_contacts = sorted(pad_contacts())
    held = len(top_contacts) == meta['pad_count']
    d.ctrl[:] = 0; step(.6 / dt)                                         # open
    T = Mt['M3'].copy()
    for s in _profile(.05, v_max, a_max, dt):                            # retreat straight up (approach reversal is kinematic)
        T2 = T.copy(); T2[:3, 3] += [0, 0, s]; set_base(T2); step(1)
    step(.5 / dt)
    final = _mat(d.xpos[tool], d.xquat[tool]); want = Mt['M3'] @ np.linalg.inv(Mt['M']) @ tool0
    err = np.linalg.inv(want) @ final; dr = np.array(drift) if drift else np.zeros((1, 2))
    res = dict(squeezed_both_pads=squeezed, held_at_top=held, pads_in_contact_at_top=top_contacts,
               settle_drift_mm=settle_mm, carry_slip_max_mm=float(dr[:, 0].max()), carry_twist_max_deg=float(dr[:, 1].max()),
               place_error_mm=float(1e3 * np.linalg.norm(err[:3, 3])), place_error_deg=float(np.degrees(Rotation.from_matrix(err[:3, :3]).magnitude())),
               dropped=bool(not held))
    if probe is not None:
        res['probe'] = probe
    return res, frames


def _mat(p, q):
    T = np.eye(4); w, x, y, z = q; T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix(); T[:3, 3] = p; return T


def case_inputs(cand, g, cfg, rec, prm, tool_mesh):
    """Mass / friction intervals, patch radius, grip force, object id, rim mask and carried voxels of one candidate."""
    from scipy.spatial import cKDTree
    from .pick_place_sim import carried_voxels
    mech = cand.get('mechanics') or {}; mass = mech.get('mass_kg'); mu = mech.get('friction_interval')
    oc = (cand['checks'].get('closure') or {}).get('observed_closure') or {}
    rho = float(min(oc.get('patch_mean_radius_m') or [cfg.voxel_m / 2]))   # no patch: half a voxel (point-like)
    F = float(g.spec.grip_force_n[1]); oid = int(cand['object_instance'][-2:])
    up = np.asarray(rec.plane[:3], float) / np.linalg.norm(rec.plane[:3])
    T = rec.points[rec.labels == oid]
    rim = (rec.labels == 0) & np.isfinite(cKDTree(T).query(rec.points, distance_upper_bound=prm['dbscan_eps_m'])[0])
    oth = rec.points[(rec.labels != oid) & ~rim & (rec.points @ up + rec.plane[3] > cfg.environment_ignore_table_band_m)]
    V, _ = carried_voxels(tool_mesh, rec.points[(rec.labels == oid) | rim], oth, up, cfg.voxel_m)
    return mass, mu, rho, F, oid, rim, V


def worst_com_shift(cand, V, up):
    """COM shift (world) of length r = the estimated COM radius that maximises the gravity torque about the jaw contact
    axis: horizontal, perpendicular to the axis, away from it (same side as the uniform COM; +n if on the axis)."""
    props = (cand.get('original_mesh_audit') or {}).get('properties') or {}; r = float((props.get('center_of_mass_world_m') or {}).get('radius_m') or 0.)
    c1, c2 = np.asarray(cand['contacts_world_m'], float)[:2]; a = (c2 - c1) / np.linalg.norm(c2 - c1)
    n = np.cross(a, up)
    if np.linalg.norm(n) < 1e-6:   # vertical jaw axis: gravity gives no torque about it; shift sideways (slip lever)
        n = np.cross(a, [1., 0, 0]) if abs(a[0]) < .9 else np.cross(a, [0, 1., 0])
    n /= np.linalg.norm(n); side = np.sign((np.asarray(V).mean(0) - c1) @ n) or 1.
    return side * r * n


def vertical_test(cand, g, cfg, rec, prm, tool_mesh, lift_m, v, hold_s=1.):
    """Grasp, lift straight up along the support normal by lift_m at speed v, hold hold_s, lower back, open; both mechanics
    cases. lift_m = a few mm: the PROBE LIFT (what a wrist F/T sensor and the jaw width would show); 0.1 m: a real lift."""
    mass, mu, rho, F, oid, rim, V = case_inputs(cand, g, cfg, rec, prm, tool_mesh)
    if not mass or not mu:
        return dict(status='UNVERIFIED: mass or friction interval missing')
    up = np.asarray(rec.plane[:3], float) / np.linalg.norm(rec.plane[:3]); M = np.asarray(cand['world_from_mount'])
    M1 = M.copy(); M1[:3, 3] += lift_m * up; path = dict(M=M, M1=M1, M2=M1, M3=M); out = {}
    sh = worst_com_shift(cand, V, up)
    for name, mm, uu, cs in (('worst_mu_min_m_max', mass[1], mu[0], sh), ('best_mu_max_m_min', mass[0], mu[1], None)):
        xml, H, meta = build(g, cand, rec.points, rec.labels, oid, rim, V, rec.plane, cfg, mm, uu, rho, F, path, cfg.voxel_m, com_shift=cs)
        res, _ = run_case(xml, H, meta, path, g, cand, F, v, cfg.transport_acceleration_max_m_s2, g.spec.closing_speed_m_s, hold_s=hold_s)
        out[name] = dict(mass_kg=mm, mu=uu, com_shift_mm=None if cs is None else float(1e3 * np.linalg.norm(cs)), **res)
    return out


def simulate(cand, kin_path, g, cfg, rec, prm, tool_mesh, v_max=.1):
    """Both mechanics cases for one candidate with a PASS kinematic path. Returns (report, frames of the worst case)."""
    mass, mu, rho, F, oid, rim, V = case_inputs(cand, g, cfg, rec, prm, tool_mesh)
    out = dict(candidate_id=cand['id'], hardware=cand['hardware'], object=cand['object_instance'], scope=__doc__.split('\n')[0],
               grip_force_n=F, patch_rho_m=rho, mass_interval_kg=mass, friction_interval=mu, v_max_m_s=v_max,
               a_max_m_s2=cfg.transport_acceleration_max_m_s2, cases={})
    if not mass or not mu:
        out['status'] = 'UNVERIFIED: mass or friction interval missing'; return out, None
    frames_worst = None; sh = worst_com_shift(cand, V, np.asarray(rec.plane[:3], float) / np.linalg.norm(rec.plane[:3]))
    for name, mm, uu, cs in (('worst_mu_min_m_max', mass[1], mu[0], sh), ('best_mu_max_m_min', mass[0], mu[1], None)):
        xml, H, meta = build(g, cand, rec.points, rec.labels, oid, rim, V, rec.plane, cfg, mm, uu, rho, F, kin_path, cfg.voxel_m, com_shift=cs)
        res, frames = run_case(xml, H, meta, kin_path, g, cand, F, v_max, cfg.transport_acceleration_max_m_s2, g.spec.closing_speed_m_s)
        out['cases'][name] = dict(mass_kg=mm, mu=uu, com_shift_mm=None if cs is None else float(1e3 * np.linalg.norm(cs)), **res)
        if name.startswith('worst'):
            frames_worst = (frames, meta)
    out['model'] = dict(tool_parts=meta['tool_parts'], hfield=meta['hfield'], tool_volume_m3=meta['tool_volume_m3'])
    return out, frames_worst


def animate(path_out, scene_pts, labels, g, cand, frames, meta, title):
    """Plotly animation of the worst-case physics run (world frame)."""
    import plotly.graph_objects as go
    W = np.linalg.inv(meta['table_from_world']); qo = cand['open_joint']
    sel = np.random.default_rng(0).choice(len(scene_pts), min(40000, len(scene_pts)), replace=False)
    traces = [go.Scatter3d(x=scene_pts[sel, 0], y=scene_pts[sel, 1], z=scene_pts[sel, 2], mode='markers',
                           marker=dict(size=1.5, color=labels[sel], colorscale='Viridis'), name='observed scene')]
    parts = g.parts(np.eye(4), qo); local = {}
    for p in parts:
        mm = p.raw.copy(); mm.merge_vertices(digits_vertex=5); local[p.name] = (mm.simplify_quadric_decimation(face_count=400) if len(mm.faces) > 400 else mm, p)
    tool = trimesh.Trimesh(*meta['tool_display']) if 'tool_display' in meta else None
    mt = lambda m, T, name, color: go.Mesh3d(x=(v := m.vertices @ T[:3, :3].T + T[:3, 3])[:, 0], y=v[:, 1], z=v[:, 2], i=m.faces[:, 0], j=m.faces[:, 1], k=m.faces[:, 2], color=color, opacity=.9, name=name, flatshading=True)
    out = []; moving = list(range(1, 1 + len(local) + (tool is not None)))
    pads = [p for p in parts if p.pad]
    for i, f in enumerate(frames):
        B = W @ f['base']; data = []
        for n, (m, p) in local.items():
            T = B @ p.T
            if p.pad:
                k = pads.index(p); T = T.copy(); T[:3, 3] += B[:3, 0] * (-p.side) * f['slide'][k]
            data.append(mt(m, T, n, '#d8625a'))
        if tool is not None:
            data.append(mt(tool, W @ f['tool'], 'tool (carried body)', '#4a90d9'))
        if i == 0:
            traces += data
        out.append(go.Frame(name=str(i), data=data, traces=moving, layout=dict(title=f"{title} / t={f['t']:.2f}s / PHYSICS worst case / executable=false")))
    fig = go.Figure(traces, frames=out)
    fig.update_layout(title=title + ' — physics (MuJoCo), worst case mu_min / m_max', height=850, scene=dict(aspectmode='data'),
                      updatemenus=[dict(type='buttons', buttons=[dict(label='Lejátszás', method='animate', args=[None, dict(frame=dict(duration=50, redraw=True), transition=dict(duration=0), fromcurrent=True)]),
                                                                 dict(label='Szünet', method='animate', args=[[None], dict(mode='immediate', frame=dict(duration=0, redraw=False))])])],
                      sliders=[dict(steps=[dict(label=f"{f['t']:.1f}", method='animate', args=[[str(i)], dict(mode='immediate', frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for i, f in enumerate(frames)])])
    fig.write_html(path_out, include_plotlyjs='cdn')


def run(run_dir, out_dir, candidate=None, per_object=1, v_max=.1):
    """Kinematic path first (pick_place_sim); physics only for candidates whose kinematic pick & place is PASS."""
    from . import pick_place_sim as kin
    from .robot_export import ordered_pass
    run_dir, out_dir = Path(run_dir), Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cfg, rec, cap, planes, prm = kin.load_run(run_dir); G = kin._grippers()
    rows = json.loads((run_dir / 'all_candidates.json').read_text())
    groups = ({('', ''): [(next(r for r in rows if r['id'] == candidate), None)]} if candidate else ordered_pass(run_dir, rows))
    res = []
    for _, lst in sorted(groups.items()):
        done = 0
        for k, (r, _) in enumerate(lst[:10]):
            g = G[r['hardware']]; krep, path = kin.simulate(run_dir, r, g, cfg, rec, cap, planes, prm)
            if path is None:
                res.append(dict(candidate_id=r['id'], hardware=r['hardware'], object=r['object_instance'], status='SKIPPED', reason='kinematic: ' + krep.get('reason', '')))
                continue
            o = next(x for x in cap.objects if x.name == r['object_instance'])
            rep, fw = simulate(r, path, g, cfg, rec, prm, o.mesh, v_max); rep['kinematic'] = {k2: krep[k2] for k2 in ('status', 'transfer_height_m', 'place_distance_m')}
            if fw is not None:
                frames, meta = fw
                fn = f"physics_{r['id']}.html"; animate(out_dir / fn, rec.points, rec.labels, g, r, frames, meta, r['id']); rep['animation'] = fn
            res.append(rep); done += 1
            if done >= per_object:
                break
    save(out_dir / 'physics_sim.json', dict(meaning='PHYSICS (MuJoCo) pick & place simulation; assumed mass/friction; not physical validation; executable=false',
                                            run=str(run_dir), results=res))
    return res


_PW = {}


def _phys_init(run_dir):
    from . import pick_place_sim as kin
    cfg, rec, cap, planes, prm = kin.load_run(run_dir)
    _PW.update(cfg=cfg, rec=rec, prm=prm, G=kin._grippers(), meshes={o.name: o.mesh for o in cap.objects})


def _phys_job(c, lift_m, v, hold_s):
    w = _PW
    return vertical_test(c, w['G'][c['hardware']], w['cfg'], w['rec'], w['prm'], w['meshes'][c['object_instance']], lift_m, v, hold_s)


def check_plans(plans_dir, run_dir, lift_m=.1, v=.1, hold_s=1., max_slip_mm=10., max_twist_deg=10., workers=1):
    """Second filter after lab-export: every exported plan is grasped, lifted by lift_m along the support normal, held
    hold_s and put back, in both cases (worst incl. the shifted COM). status.physics_sim = PASS iff in both cases both pads
    still hold the tool at the top AND it moved in the jaws by at most max_slip_mm / max_twist_deg (task tolerance: a tool
    swung round in the jaws is not a usable grasp even if not dropped); written into plans.json (the executor requires PASS) and physics_check.json."""
    plans_dir = Path(plans_dir); P = json.loads((plans_dir / 'plans.json').read_text())
    rows = {r['id']: r for r in json.loads((Path(run_dir) / 'all_candidates.json').read_text())}; out = []
    cands = [rows[p['candidate_id']] for p in P['plans']]
    # Each plan is an independent deterministic MuJoCo run: workers>1 only spreads them over processes (same results).
    _phys_init(run_dir)
    if workers > 1 and len(cands) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(workers, len(cands)), initializer=_phys_init, initargs=(run_dir,)) as ex:
            results = list(ex.map(_phys_job, cands, [lift_m] * len(cands), [v] * len(cands), [hold_s] * len(cands)))
    else:
        results = [_phys_job(c, lift_m, v, hold_s) for c in cands]
    cfg = _PW['cfg']
    for p, res in zip(P['plans'], results):
        cases = {k: v2 for k, v2 in res.items() if isinstance(v2, dict)}
        st = ('UNVERIFIED' if not cases else 'PASS' if all(x['held_at_top'] and not x['dropped'] and x['carry_slip_max_mm'] <= max_slip_mm
                                                   and x['carry_twist_max_deg'] <= max_twist_deg for x in cases.values()) else 'FAIL')
        p['status']['physics_sim'] = st
        out.append(dict(plan_id=p['plan_id'], status=st, **{k: dict(mass_kg=x['mass_kg'], mu=x['mu'], com_shift_mm=x['com_shift_mm'], held=x['held_at_top'],
                        carry_slip_max_mm=x['carry_slip_max_mm'], carry_twist_max_deg=x['carry_twist_max_deg']) for k, x in cases.items()}))
    P['physics_check'] = dict(lift_m=lift_m, v_m_s=v, hold_s=hold_s, max_slip_mm=max_slip_mm, max_twist_deg=max_twist_deg, a_max_m_s2=cfg.transport_acceleration_max_m_s2,
                              meaning='MuJoCo simulation with assumed mass/friction and estimated COM; not physical validation')
    save(plans_dir / 'plans.json', P); save(plans_dir / 'physics_check.json', dict(P['physics_check'], results=out))
    return out
