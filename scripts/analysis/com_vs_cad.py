"""EVALUATION ONLY: centre-of-mass estimates of the observed targets vs the CAD reference (Label Factory pose).
For each target of a finished run: COM of (a) the table-filled collision solid (planner default), (b) the
report-only mass model (object_init.mass_model), (c) the observed-point centroid, against (d) the uniform-density
COM of the posed CAD mesh. The weight line depends on the HORIZONTAL COM, so the error is split into horizontal
and vertical parts (table frame). CAD caveat: LF poses are SAM-6D + RANSAC (several mm) and one STL per class.

Usage: PYTHONPATH=. python scripts/analysis/com_vs_cad.py <run_dir> <dataset_dir> [...pairs]
"""
import json, sys
from pathlib import Path
import numpy as np
from grasp_planner.models import Capture
from grasp_planner.cad_repair import _volume_fill
from grasp_planner.object_init import occlusion_filled_solid, mass_model, plane_frame, FreeSpace


def free_space(run_dir, dataset):
    """Same evidence as select_targets_by_masks with space_carving: evidence_frames views, pixel_stride blocks."""
    ec = json.loads((Path(run_dir) / 'effective_config.json').read_text()); cap = Capture(Path(dataset))
    rp = Path(dataset) / 'reconstruction/metric_alignment/depth_scale_report.json'
    e = json.loads(rp.read_text())['median_absolute_depth_error_m'] if rp.exists() else 0.
    fs = FreeSpace(ec['voxel_m'], e, ec['segmentation_alpha'])
    for i in np.linspace(0, len(cap.poses) - 1, min(ec['evidence_frames'], len(cap.poses))).astype(int):
        po = cap.poses[i]; _, d, _ = cap.frame(po['frame_id']); fs.add(po['camera_from_world'], cap.K, d, ec['pixel_stride'])
    return fs


def run(run_dir, dataset, carve=False):
    run_dir = Path(run_dir); z = np.load(run_dir / 'reconstruction.npz'); P, L, plane0 = z['points'], z['labels'], z['plane']
    oi = json.loads((run_dir / 'object_init.json').read_text())
    prm = {p['name']: p['value'] for p in oi['parameters']}
    cell = json.loads((run_dir / 'effective_config.json').read_text())['voxel_m']
    cad = {o.name: o.mesh for o in Capture(Path(dataset)).objects}
    rows = []; fs = free_space(run_dir, dataset) if carve else None
    for name, v in oi['target_selection']['instances'].items():
        if not (isinstance(v, dict) and 'object' in v):
            continue
        t = int(v['object'][-2:]); pts = P[L == t]
        sup = v.get('local_support_plane'); base = np.asarray(sup['plane']) if sup else plane0
        tt = sup['threshold_m'] if sup else prm['object_height_threshold_m']
        r = prm['solid_lateral_radius_m']
        fill, _ = occlusion_filled_solid(pts, base, cell, r, free=fs)
        mm, info = mass_model(pts, base, cell, r, prm['dbscan_eps_m'], prm['dbscan_min_samples'], tt, free=fs)
        m = cad.get(name)
        if m is None:
            continue
        if m.is_watertight:
            ref = np.asarray(m.center_mass); cad_v = m.volume
        else:   # open STL: voxel-filled solid (cad_repair._volume_fill), uniform density, 0.5 mm pitch
            sol, vg = _volume_fill(m, 5e-4); ijk = np.argwhere(sol)
            ref = vg.indices_to_points(ijk).mean(0); cad_v = len(ijk) * 5e-4 ** 3
        _, _, n = plane_frame(plane0)
        def err(c):
            d = np.asarray(c) - ref; v_ = float(d @ n); return float(np.linalg.norm(d - v_ * n)), abs(v_)
        est = dict(table_filled=fill.center_mass, mass_model=mm.center_mass, centroid=pts.mean(0))
        rows.append(dict(scene=run_dir.name.split('_')[1], target=name, cad_watertight=bool(m.is_watertight),
                         cad_volume_cm3=float(cad_v * 1e6),
                         volume_cm3=dict(table_filled=float(fill.volume * 1e6), mass_model=float(mm.volume * 1e6)),
                         radius_mm=dict(centroid_rule=float((np.linalg.norm(mm.center_mass - pts.mean(0)) + cell / 2) * 1e3),
                                        max_rule=float((max(np.linalg.norm(mm.center_mass - pts.mean(0)), np.linalg.norm(mm.center_mass - fill.center_mass)) + cell / 2) * 1e3)),
                         error3d_mm=float(np.linalg.norm(np.asarray(mm.center_mass) - ref) * 1e3),
                         mass_model_info=info, **{k: dict(zip(('horizontal_mm', 'vertical_mm'), np.array(err(c)) * 1e3)) for k, c in est.items()}))
    return rows


if __name__ == '__main__':
    a = sys.argv[1:]; carve = '--carve' in a; a = [x for x in a if x != '--carve']; out = []
    for rd, ds in zip(a[::2], a[1::2]):
        out += run(rd, ds, carve)
    for r in out:
        print(f"{r['scene']} {r['target']:16s} horiz mm: fill {r['table_filled']['horizontal_mm']:5.1f} | mass {r['mass_model']['horizontal_mm']:5.1f} | "
              f"centroid {r['centroid']['horizontal_mm']:5.1f} || vert mm fill {r['table_filled']['vertical_mm']:5.1f} mass {r['mass_model']['vertical_mm']:5.1f} || "
              f"vol cm3 fill {r['volume_cm3']['table_filled']:6.1f} mass {r['volume_cm3']['mass_model']:6.1f} CAD {r['cad_volume_cm3'] or float('nan'):6.1f} | dropped {r['mass_model_info']['isolated_points_dropped']}")
    for k in ('table_filled', 'mass_model', 'centroid'):
        h = np.array([r[k]['horizontal_mm'] for r in out]); print(k, 'horizontal mm median', round(np.median(h), 1), 'max', round(h.max(), 1))
    for k in ('centroid_rule', 'max_rule'):
        print(k, 'covers CAD 3-D error in', sum(r['radius_mm'][k] >= r['error3d_mm'] for r in out), '/', len(out),
              '| radius median mm', round(float(np.median([r['radius_mm'][k] for r in out])), 1))
    Path('../runs/com_vs_cad' + ('_carved' if carve else '') + ('_labware' if 'lw' in a[0] else '') + '.json').write_text(json.dumps(out, indent=1, default=float))
