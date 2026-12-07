"""Post-hoc, report-only mechanics for a finished (or partial) run: same function as the planner's
`mechanics_report`, for runs made with code that predates it (e.g. the frozen full600 run).

Usage: PYTHONPATH=. python scripts/analysis/mechanics_posthoc.py [--mass-model] <run_dir> [<run_dir> ...]
--mass-model: replace the run's COM by the report-only mass-model COM (object_init.mass_model, radius incl. the
LF depth error of ../data/<scene>), i.e. what `com_mass_model: true` gives in a new run.
Writes <run_dir>/mechanics_ranking[_massmodel].json and prints a per-target summary. Never changes a status.
"""
import collections, json, sys
from pathlib import Path
import numpy as np, yaml
from grasp_planner.geometry_config import GeometryConfig
from grasp_planner.pipeline import load_reconstruction
from grasp_planner.ur_hardware import HardwareSpec
from grasp_planner.object_init import mass_model, mass_model_com, occlusion_filled_solid
from grasp_planner.weightline import mechanics, mechanical_rank_key
from grasp_planner.models import save

ROOT = Path(__file__).resolve().parents[2]
SPECS = {s.name: s for s in (HardwareSpec.model_validate(yaml.safe_load(open(ROOT / f'configs/grippers/{f}.yaml')))
                             for f in ('rg2', 'rg6', '2fg7'))}


def mass_model_coms(run_dir, cell):
    """Per target: mass-model COM dict, rebuilt from the saved reconstruction and target labels."""
    z = np.load(run_dir / 'reconstruction.npz'); P, L, plane0 = z['points'], z['labels'], z['plane']
    oi = json.loads((run_dir / 'object_init.json').read_text()); prm = {p['name']: p['value'] for p in oi['parameters']}
    rp = ROOT.parent / 'data' / run_dir.name.split('_')[1] / 'reconstruction/metric_alignment/depth_scale_report.json'
    e = float(json.loads(rp.read_text())['median_absolute_depth_error_m'])
    out = {}
    for v in oi['target_selection']['instances'].values():
        if not (isinstance(v, dict) and 'object' in v):
            continue
        t = int(v['object'][-2:]); pts = P[L == t]; sup = v.get('local_support_plane')
        base = np.asarray(sup['plane']) if sup else plane0; r = prm['solid_lateral_radius_m']
        mm = mass_model(pts, base, cell, r, prm['dbscan_eps_m'], prm['dbscan_min_samples'],
                        sup['threshold_m'] if sup else prm['object_height_threshold_m'])
        out[v['object']] = mass_model_com(mm, occlusion_filled_solid(pts, base, cell, r)[0].center_mass, pts, cell, e)
    return out


def run(run_dir, use_mass_model=False):
    run_dir = Path(run_dir)
    rec = load_reconstruction(run_dir)
    gdir = -np.asarray(rec.plane[:3], float)
    accel = GeometryConfig().transport_acceleration_max_m_s2
    if (run_dir / 'all_candidates.json').exists():
        rows = json.loads((run_dir / 'all_candidates.json').read_text())
    else:
        rows = [r for f in sorted(run_dir.glob('OnRobot_*_candidates.json')) for r in json.loads(f.read_text())]
    mmc = mass_model_coms(run_dir, GeometryConfig.model_validate(json.loads((run_dir / 'effective_config.json').read_text())).voxel_m) if use_mass_model else {}
    names = {v['object']: k for k, v in json.loads((run_dir / 'object_init.json').read_text())['target_selection']['instances'].items()
             if isinstance(v, dict) and 'object' in v}
    ranking, lines = {}, []
    for r in rows:
        if r['status'] != 'PASS':
            continue
        s = SPECS[r['hardware']]; props = dict(r['original_mesh_audit']['properties'])
        if r['object_instance'] in mmc:
            props['center_of_mass_world_m'] = mmc[r['object_instance']]
        r['mechanics'] = mechanics(r['contacts_world_m'], gdir, props,
                                   s.grip_force_n, s.payload_max_kg, accel)
    for r in sorted((r for r in rows if 'mechanics' in r), key=mechanical_rank_key, reverse=True):
        m = r['mechanics']
        ranking.setdefault(r['hardware'], {}).setdefault(names.get(r['object_instance'], r['object_instance']), []).append(dict(
            id=r['id'], slip_status=m['slip_status'], lever_worst_m=m['lever_worst_m'], x_excess_m=m['x_excess_m'],
            slip_force_required_n=m.get('slip_force_required_n'), mass_kg=m['mass_kg'], score=r.get('score')))
    save(run_dir / ('mechanics_ranking_massmodel.json' if use_mass_model else 'mechanics_ranking.json'), dict(com_model='mass_model' if use_mass_model else 'table_filled_solid',
        meaning='geometry PASS only, ranked by slip status, worst-case COM lever arm, geometric score; mass and friction are '
                'ASSUMED intervals (density 900-8000 kg/m^3 x occlusion-filled volume upper bound), COM is an ESTIMATE '
                '(uniform density); gripper force = datasheet; not physical validation',
        transport_acceleration_max_m_s2=accel, ranking=ranking))
    for hw, objs in ranking.items():
        for nm, v in objs.items():
            L = np.array([x['lever_worst_m'] for x in v]) * 1e3
            lines.append(f'{run_dir.name} {hw} {nm}: PASS {len(v)} | slip {dict(collections.Counter(x["slip_status"] for x in v))} | '
                         f'lever_worst mm best {L.min():.0f} median {np.median(L):.0f} | mass kg {v[0]["mass_kg"]}')
    return lines


if __name__ == '__main__':
    a = sys.argv[1:]; mm = '--mass-model' in a
    for d in [x for x in a if x != '--mass-model']:
        print(chr(10).join(run(d, mm)))
