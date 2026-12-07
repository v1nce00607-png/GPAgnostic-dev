"""Weight-line diagnostic. Report-only: never changes a gate or status.

r = COM - contact midpoint. Gravity torque about the midpoint = m*|g+a| * (r_h x g_hat), r_h = horizontal part of r.
Two geometric lever arms (both mass-independent):
  d_m   (twist)  = |r . n|, n = unit(g x x): torque about the CONTACT AXIS (pad-patch friction torque must resist it)
  lx_m  (pitch)  = |r . x|: offset along the closing axis -> torque about the axis perpendicular to x; harmless only
                   while the COM lies between the pads (x_excess_m = max(0, lx_m - w/2) is the part outside the span)
  lever_m        = sqrt(d^2 + lx^2) = horizontal distance of the COM from the vertical line through the midpoint.
Capacities of the pads are a separate (unvalidated) model. The COM is a MODEL ASSUMPTION (uniform density) and is
carried as an interval: *_worst = value + com_radius_m.
"""
import math
import numpy as np

def pivot_offset(contacts, com, load_dir, com_radius_m=0.0):
    a1, a2 = np.asarray(contacts, float)
    x = a1 - a2
    n = np.linalg.norm(x)
    if n < 1e-12: raise ValueError('degenerate contact axis')
    x /= n
    g = np.asarray(load_dir, float); g = g / np.linalg.norm(g)
    nrm = np.cross(g, x); m = np.linalg.norm(nrm)
    r = np.asarray(com, float) - (a1 + a2) / 2
    w = float(np.linalg.norm(a1 - a2)); lx = abs(float(r @ x))
    if m < 1e-6:   # closing axis parallel to the load: no twist about it; the offset is r_h
        rh = r - (r @ g) * g
        return dict(d_m=0.0, d_worst_m=float(com_radius_m), lx_m=0.0, x_excess_m=0.0,
                    lever_m=float(np.linalg.norm(rh)), lever_worst_m=float(np.linalg.norm(rh) + com_radius_m), degenerate=True)
    nrm /= m
    d = abs(float(r @ nrm)); lever = math.hypot(d, lx)
    return dict(d_m=d, d_worst_m=d + float(com_radius_m), lx_m=lx, x_excess_m=max(0., lx - w / 2),
                lever_m=lever, lever_worst_m=lever + float(com_radius_m), degenerate=False)

def com_uniform(mesh):
    """Uniform-density COM; only for a watertight mesh, else None (caller must use a repaired solid)."""
    return None if not mesh.is_watertight else mesh.center_mass

G0 = 9.80665   # standard gravity [m/s^2]

def mechanics(contacts, gravity_dir, props, grip_force_n=None, payload_max_kg=None, accel_max_m_s2=0.0):
    """Report-only mechanics of one two-contact grasp; NEVER a gate. All inputs carry their source labels.

    props: object properties from object_init.characterize (center_of_mass_world_m, mass_kg, friction_coefficient).
    Slip (translational, worst case): the load m*(g+a) is carried by friction at TWO contacts, each pressed with
    the grip force F:  2*mu_min*F >= m_max*(g+a_max)  ->  F_req = m_max*(g+a_max)/(2*mu_min).
    Twist about the contact axis (torque m*(g+a)*d_worst) needs pad torsional friction, which is NOT modelled:
    reported as UNVERIFIED and used only for ranking via the lever arm.
    """
    com = props['center_of_mass_world_m']
    lev = pivot_offset(contacts, com['value'], gravity_dir, com.get('radius_m', 0.0))
    m = (props.get('mass_kg') or {}).get('interval'); mu = (props.get('friction_coefficient') or {}).get('interval')
    out = dict(report_only=True, gravity_dir=list(map(float, np.asarray(gravity_dir) / np.linalg.norm(gravity_dir))),
               com_source=com.get('source'), com_reliable=com.get('reliable', True), **lev,
               mass_kg=m, mass_source=(props.get('mass_kg') or {}).get('source'), friction_interval=mu,
               friction_source=(props.get('friction_coefficient') or {}).get('source'),
               accel_max_m_s2=float(accel_max_m_s2), grip_force_n=list(grip_force_n) if grip_force_n else None,
               payload_max_kg=payload_max_kg)
    if not m or not mu:
        out.update(slip_status='UNVERIFIED', slip_reason='mass or friction interval unavailable'); return out
    load = m[1] * (G0 + accel_max_m_s2)
    F = load / (2 * mu[0]); out.update(slip_force_required_n=F, twist_torque_worst_nm=load * lev['d_worst_m'],
                                       twist_status='UNVERIFIED: pad torsional friction not modelled')
    if grip_force_n is None:
        out.update(slip_status='UNVERIFIED', slip_reason='gripper force limit not configured')
    else:
        ok = F <= grip_force_n[1] and (payload_max_kg is None or m[1] <= payload_max_kg)
        out.update(slip_status='PASS' if ok else 'FAIL', slip_reason=(
            'worst-case slip force within the datasheet maximum' if ok else
            ('payload above datasheet' if payload_max_kg is not None and m[1] > payload_max_kg else 'required force above datasheet maximum')))
    return out

def mechanical_rank_key(r):
    """Among geometry PASS: slip PASS first, then smaller worst-case lever arm, then the geometric score."""
    mech = r.get('mechanics') or {}
    return (mech.get('slip_status') == 'PASS', -float(mech.get('lever_worst_m', np.inf)), float(r.get('score') or 0.))
