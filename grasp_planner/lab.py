"""Lab bring-up: one parameter file (configs/lab/*.yaml) filled in the lab -> calibration + mounting + robot-frame plans.
Nothing here moves a robot. Refuses to run while a required lab field is null (no silent defaults for measured values).
"""
import json
from pathlib import Path
import numpy as np, yaml

SRC = Path(__file__).resolve().parents[1]
REQUIRED = ['robot.model_confirmed', 'gripper.model_confirmed', 'gripper.quick_changer_thickness_m', 'gripper.mount_yaw_deg',
            'gripper.mount_source', 'calibration.mode', 'calibration.flange_camera_source']


def load(path):
    cfg = yaml.safe_load(Path(path).read_text())
    get = lambda k: cfg[k.split('.')[0]].get(k.split('.')[1])
    missing = [k for k in REQUIRED if get(k) is None]
    if cfg['calibration'].get('mode') == 'touch_points' and not cfg['calibration'].get('touch_points_csv'):
        missing.append('calibration.touch_points_csv')
    if missing:
        raise SystemExit(f'{path}: fill these lab fields first: ' + ', '.join(missing))
    if cfg['robot']['model_confirmed'] is not True or cfg['gripper']['model_confirmed'] is not True:
        raise SystemExit(f'{path}: robot/gripper model not confirmed (model_confirmed must be true); use the matching configs')
    if cfg['calibration']['mode'] not in ('lf_world_is_robot_base', 'touch_points'):
        raise SystemExit(f"{path}: calibration.mode must be 'lf_world_is_robot_base' or 'touch_points'")
    return cfg


def flange_from_mount(cfg):
    """tool0 -> gripper mounting face: rotation about tool0 z by mount_yaw_deg, translation along z by the changer thickness."""
    g = cfg['gripper']; a = np.radians(float(g['mount_yaw_deg'])); T = np.eye(4)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]; T[2, 3] = float(g['quick_changer_thickness_m'])
    return T


def export(lab_path, run_dir, out_dir, dataset=None, k=None):
    from .robot_export import export as robot_export, calibrate_csv
    from .models import save
    cfg = load(lab_path); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); c = cfg['calibration']
    if c['mode'] == 'touch_points':
        if dataset is None:
            raise SystemExit('touch_points calibration needs --dataset (the LF recording the pixels refer to)')
        calibrate_csv(dataset, c['touch_points_csv'], out / 'calibration.json')
    else:
        save(out / 'calibration.json', dict(world_from_base=np.eye(4).tolist(), mode=c['mode'], flange_camera_source=c['flange_camera_source'],
                                            source='LF camera poses = robot tf (%s -> tool0) x flange-camera calibration; identity by construction, '
                                                   'not measured here: check with the hover dry run' % cfg['robot']['base_link']))
    F = flange_from_mount(cfg)
    save(out / 'flange_from_mount.json', dict(matrix=F.tolist(), source=cfg['gripper']['mount_source'],
                                              quick_changer_thickness_m=cfg['gripper']['quick_changer_thickness_m'], mount_yaw_deg=cfg['gripper']['mount_yaw_deg']))
    r = cfg['robot']
    plans = robot_export(run_dir, out / 'calibration.json', out, k, str(SRC / r['urdf']), r['base_link'], r['tip_link'], F,
                         require_mechanics_pass=bool(cfg.get('selection', {}).get('require_mechanics_pass', True)))
    (out / 'lab.yaml').write_text(Path(lab_path).read_text())   # the executor reads the motion/gripper sections from here
    save(out / 'moveit_scene.json', moveit_scene(cfg, out, F))
    return plans


def moveit_scene(cfg, out, F, cell=.02):
    """Collision objects for the executor's MoveIt free move (base frame): support plane, the observed points above it as
    occupied cubes, and the gripper as a box attached to the tip link (union over its whole joint range).
    shortcut: 2 cm cubes keep the MoveIt scene small and only over-approximate (every point lies inside its cube); the
    approach itself is the exported joint path checked with the exact meshes, so finer cubes would only matter for the
    free move near obstacles."""
    import trimesh, yaml as _y
    from .robot_export import _grippers
    plans = json.loads((out / 'plans.json').read_text()); n = np.asarray(plans['support_plane_base']['normal']); d = plans['support_plane_base']['d']
    pts = np.asarray(trimesh.load(out / 'scene_base.ply').vertices); zone = json.loads((Path(plans['run']) / 'effective_config.json').read_text())['sensor_uncertainty_m']
    pts = pts[pts @ n + d > zone]; cubes = np.unique(np.floor(pts / cell).astype(int), axis=0) * cell + cell / 2 if len(pts) else np.zeros((0, 3))
    spec_name = _y.safe_load((SRC / cfg['gripper']['config']).read_text())['name']; _, g = _grippers()[spec_name]
    V = np.vstack([np.vstack([p.mesh().vertices for p in g.parts(F, q)]) for q in g.joint_limits])   # tip-link frame
    lo, hi = V.min(0), V.max(0)
    return dict(frame_id=cfg['robot']['base_link'], support_plane=dict(normal=n.tolist(), d=d), cube_size_m=cell, cubes=cubes.tolist(),
                gripper_box=dict(link=cfg['robot']['tip_link'], size=(hi - lo).tolist(), center=((hi + lo) / 2).tolist()),
                meaning='MoveIt planning scene for the free move only; the approach/retreat joint path was checked against the exact arm meshes at export')
