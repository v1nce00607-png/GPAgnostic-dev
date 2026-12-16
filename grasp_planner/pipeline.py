from pathlib import Path
import json,time,csv,os,platform,importlib.metadata
from datetime import datetime,timezone
import numpy as np,psutil
from .models import save,digest,Capture
from .reconstruction import Reconstruction,reconstruct,alignment
from .geometry_config import GeometryConfig
from .ur_hardware import HardwareSpec
from .geometry_planner import plan_model,plan_object,gripper_for,generate,rank_key,GATES
from .cleaning import filter_scene,obstacle_planes,estimate_normals
import yaml
def load_reconstruction(out):
    out = Path(out)
    z = np.load(out / "reconstruction.npz")
    return Reconstruction(
        **{k: z[k] for k in z.files},
        report=json.loads((out / "reconstruction_report.json").read_text()),
        frames=json.loads((out / "frame_metrics.json").read_text()),
    )


def runtime_hardware():
    cpu = (
        next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "unknown",
        )
        if Path("/proc/cpuinfo").exists()
        else platform.processor()
    )
    versions = {}
    for n in [
        "numpy",
        "scipy",
        "Pillow",
        "trimesh",
        "python-fcl",
        "scikit-learn", "embreex",
        "matplotlib",
        "plotly",
        "pydantic",
        "fastapi",
        "pytest",
    ]:
        try:
            versions[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            versions[n] = None
    return {
        "cpu_model": cpu,
        "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "available_cpu_affinity": (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        ),
        "host_memory_bytes": psutil.virtual_memory().total,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": versions,
        "cgroup_limits": {
            n: Path("/sys/fs/cgroup", n).read_text().strip()
            for n in ["memory.max", "cpu.max"]
            if Path("/sys/fs/cgroup", n).exists()
        },
        "compute_backend": "CPU; no GPU used",
        "sensor": "RealSense D455 per capture metadata",
        "physical_robot_or_gripper_tested": False,
        "threads": {
            n: os.environ.get(n) for n in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]
        },
    }


def store_diagnostic_checks(row, approach_result, closure_result, cfg):
    """Rejected candidates may have visual diagnostic paths; never count them as validation."""
    result={k:v for k,v in approach_result.items()
            if k not in ('samples','waypoints_world_m','world_from_mount_at_goal')}
    if cfg.opt5_enabled:
        row['diagnostic_checks']={'approach':result,'closure':closure_result}
    else:
        row['checks']['approach']=result
        row['checks']['closure']=closure_result


def finish(cap,rec,rows,specs,cfg,out):
    out=Path(out);rows.sort(key=rank_key,reverse=True)
    top=rows[:cfg.top_k]
    reps=[next((r for r in rows if r['hardware']==h.name and r['object_instance']==o.name),None) for h in specs for o in cap.objects]
    reps=[r for r in reps if r]
    from .geometry_collision import Scene
    from .geometry_planner import approach
    from .ur_hardware import CADGripper
    from .models import verdict
    import trimesh
    planes=[trimesh.load(p,force='mesh') for p in sorted(out.glob('obstacle_plane_*.ply'))]
    gg={h.name:CADGripper(h) for h in specs};oo={o.name:o for o in cap.objects};C=np.asarray(cap.by_id[cfg.reference_frame]['camera_from_world'])
    for r in {r['id']:r for r in top+reps}.values():
        if r['trajectory']:continue
        g=gg[r['hardware']];scene=Scene(cap,rec,oo[r['object_instance']],cfg,planes);M=np.asarray(r['world_from_mount']);q=r['joint'];qo=r['open_joint'];_,B,_=g.contact_geometry(q)
        a=approach(scene,g,M,qo,cfg,C,B);a['diagnostic_for_rejected_grasp']=True;r['trajectory']=a
        # OPT5: a diagnostic trajectory may be visualized but must NEVER
        # overwrite the ten scientific validation gates for rejected grasps.
        diagnostic_closure=scene.closure(g,M,qo,q)
        store_diagnostic_checks(r,a,diagnostic_closure,cfg)
        duration=max(.05,1.875*(g.width(qo)-g.width(q))/g.spec.closing_speed_m_s);ss=[]
        for u in np.linspace(0,1,51):
            v=10*u**3-15*u**4+6*u**5;w=(1-v)*g.width(qo)+v*g.width(q);j=g.joint(w);_,B,_=g.contact_geometry(j);ss.append(dict(time_s=a['duration_s']+u*duration,aperture_m=w,joint=j,camera_from_tcp=C@M@B,camera_from_mount=C@M))
        r['closure_trajectory']=dict(status=diagnostic_closure['status'],samples=ss,executable=False,diagnostic_for_rejected_grasp=True);r['status']=verdict(r['checks'],GATES)
    rows.sort(key=rank_key,reverse=True);top=rows[:cfg.top_k]
    save(out/'all_candidates.json',rows);save(out/'top10_grasps.json',top);save(out/'representatives.json',reps)
    if cfg.mechanics_report:   # separate ranking among geometry PASS; the geometric rank and all statuses are unchanged
        from .weightline import mechanical_rank_key
        mr={}
        for r in sorted((r for r in rows if r['status']=='PASS' and 'mechanics' in r),key=mechanical_rank_key,reverse=True):
            m=r['mechanics'];mr.setdefault(r['hardware'],{}).setdefault(r['object_instance'],[]).append(dict(id=r['id'],slip_status=m.get('slip_status'),
                lever_worst_m=m.get('lever_worst_m'),x_excess_m=m.get('x_excess_m'),slip_force_required_n=m.get('slip_force_required_n'),score=r.get('score'),
                twist_status=m.get('twist_status'),squeeze_status=m.get('squeeze_status'),accel_allowed_m_s2=m.get('accel_allowed_m_s2'),twist_force_required_n=m.get('twist_force_required_n')))
        save(out/'mechanics_ranking.json',dict(meaning='geometry PASS only, ranked by slip status, twist status, squeeze-out not FAIL, worst-case COM lever arm, geometric score; '
             'mass and friction are ASSUMED intervals, COM is an ESTIMATE (uniform density); not physical validation',ranking=mr))
    for h in specs:
        save(out/f'top10_{h.name}.json',[r for r in rows if r['hardware']==h.name][:cfg.top_k])
        (out/(h.name+'_candidates.json')).unlink(missing_ok=True)
    with (out/'all_candidates.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','hardware','object','status','score',*GATES])
        for r in rows:w.writerow([r['id'],r['hardware'],r['object_instance'],r['status'],r['score'],*[r['checks'][k]['status'] for k in GATES]])
    td=out/'trajectories';td.mkdir(exist_ok=True)
    for r in {r['id']:r for r in top+reps+[r for r in rows if r['status']=='PASS']}.values():
        if not r['trajectory']:continue
        save(td/(r['id']+'.json'),dict(candidate_id=r['id'],candidate_status=r['status'],approach=r['trajectory'],closure=r['closure_trajectory']))
        with (td/(r['id']+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['time_s','camera_x_m','camera_y_m','camera_z_m','qx','qy','qz','qw','speed_m_s','accel_m_s2'])
            for s in r['trajectory']['samples']:w.writerow([s['time_s'],*s['position_camera_m'],*s['quaternion_camera_xyzw'],np.linalg.norm(s['velocity_camera_m_s']),np.linalg.norm(s['acceleration_camera_m_s2'])])
    summary=dict(version=('3.0.5-geometry-opt5' if cfg.opt5_enabled else '3.0.4-geometry-opt4'),dataset_id=cfg.dataset_id,reference_camera=cfg.reference_frame,frames_processed=rec.report['frame_count'],scene_points=len(rec.points),candidates=len(rows),hardware_count=len(specs),object_instance_count=len(cap.objects),status_counts={s:sum(r['status']==s for r in rows) for s in ['PASS','FAIL','UNVERIFIED']},gate_counts={k:{s:sum(r['checks'][k]['status']==s for r in rows) for s in ['PASS','FAIL','UNVERIFIED']} for k in GATES},per_hardware={h.name:dict(candidates=sum(r['hardware']==h.name for r in rows),geometry_pass=sum(r['hardware']==h.name and r['status']=='PASS' for r in rows),environment_pass=sum(r['hardware']==h.name and r['checks']['environment']['status']=='PASS' for r in rows)) for h in specs},dynamics_executed=False,physical_robot_tested=False,executable_plans=0,top10_meaning='Ranked geometric candidates; rejected candidates retain FAIL.',validation_scope=('EXPERIMENTAL inferred scene after ROI deletion; any geometric PASS is CONDITIONAL, not certified clearance in original observed scene' if cfg.halo_policy=='experimental_roi' else 'Filtered observed scene and conservative CAD envelopes; no dynamics, unknown-volume certification, robot-arm IK or execution.'),halo_policy=cfg.halo_policy,opt5_enabled=cfg.opt5_enabled,diagnostic_trajectories_excluded_from_validation=cfg.opt5_enabled)
    save(out/'summary.json',summary);save(out/'hardware.json',runtime_hardware());save(out/'grippers.json',{h.name:h.model_dump() for h in specs});save(out/'effective_config.json',cfg.model_dump())
    return summary

_W={}
def _worker_init(state):
    _W.update(state);_W['g']={}
    # Pickled trimesh caches are not reusable: an rtree index (closest_point) arrives EMPTY but still "valid",
    # so every nearest-point query fails. Drop all derived caches; they are recomputed identically.
    import gc,trimesh
    for x in gc.get_objects():
        if isinstance(x,(trimesh.Trimesh,trimesh.PointCloud)):x._cache.clear()
def _worker_job(si,name):
    w=_W;spec=w['specs'][si];o=next(o for o in w['cap'].objects if o.name==name)
    if spec.name not in w['g']:w['g'][spec.name]=gripper_for(spec,w['cfg'])
    g=w['g'][spec.name];t=time.perf_counter()
    rows,gen=plan_object(w['cap'],w['rec'],w['al'],spec,g,o,w['cfg'],w['planes'],lambda m:print(m,flush=True),w['pools'])
    return rows,gen,time.perf_counter()-t,g.evidence()

def plan_all(cap,rec,al,specs,cfg,out,planes,progress,pools,workers=1):
    """plan_model for every gripper; workers>1 runs the (gripper, object) jobs in separate processes.
    Each job is independent (no shared random state; per-gripper caches are pure), and rows are merged in the
    serial order, so the candidates and statuses equal the serial run (verified on scene 0001, 2026-12-15)."""
    if workers<=1:return [r for spec in specs for r in plan_model(cap,rec,al,spec,cfg,out,planes,progress,pools)]
    from concurrent.futures import ProcessPoolExecutor
    jobs=[(si,o.name) for si in range(len(specs)) for o in cap.objects if not cfg.target_instances or o.name in cfg.target_instances]
    env={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}
    os.environ.update({k:'1' for k in env})   # one BLAS thread per process: the processes are the parallelism
    try:
        progress(f'planning {len(jobs)} (gripper, object) jobs in {min(workers,len(jobs))} processes')
        with ProcessPoolExecutor(min(workers,len(jobs)),initializer=_worker_init,initargs=(dict(cap=cap,rec=rec,al=al,specs=specs,cfg=cfg,planes=planes,pools=pools),)) as ex:
            res=dict(zip(jobs,ex.map(_worker_job,*zip(*jobs))))
    finally:
        for k,v in env.items():
            if v is None:os.environ.pop(k,None)
            else:os.environ[k]=v
    rows=[]
    for si,spec in enumerate(specs):
        mine=[res[j] for j in jobs if j[0]==si];r=[x for m in mine for x in m[0]];rows+=r
        save(out/(spec.name+'_hardware.json'),mine[0][3]);save(out/(spec.name+'_candidates.json'),r)
        save(out/(spec.name+'_generation.json'),{j[1]:res[j][1] for j in jobs if j[0]==si})
        save(out/(spec.name+'_timing.json'),dict(seconds=sum(m[2] for m in mine),candidates=len(r),workers=workers,note='seconds = sum over parallel jobs'))
    return rows

def run(dataset,config,grippers,output,progress=print,workers=1,figures=True):
    out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Output must be empty/new')
    out.mkdir(parents=True,exist_ok=True);t=time.perf_counter()
    cfg=GeometryConfig.model_validate(yaml.safe_load(Path(config).read_text()))
    specs=[HardwareSpec.model_validate(yaml.safe_load(Path(p).read_text())) for p in grippers]
    if len({s.name for s in specs})!=len(specs):raise ValueError('Duplicate hardware names')
    observed=cfg.object_source=='observed'
    cap=Capture(dataset,load_objects=not observed)
    if cfg.reference_frame not in cap.by_id:raise ValueError('Unknown reference camera')
    # Object size is unknown before segmentation in observed mode: the configured voxel is kept (logged in object_init.json).
    if cfg.adaptive_voxel and cap.objects:cfg.voxel_m=float(np.clip(min(min(o.mesh.extents) for o in cap.objects)/12,.0015,.003))
    save(out/'input_audit.json',cap.audit());raw=out/'raw';raw.mkdir()
    rec=reconstruct(cap,cfg,raw,progress)
    # Observed mode: object-independent cleaning FIRST (all points are background, so floating/low-view
    # samples near objects can still be removed), then segmentation on the cleaned cloud.
    rec=filter_scene(cap,rec,cfg,out,progress)
    if observed:
        from .object_init import initialize_observed_objects
        _rp=Path(dataset)/'reconstruction/metric_alignment/depth_scale_report.json'   # LF measured depth error -> COM radius
        rec.labels,cap.objects,init_report=initialize_observed_objects(rec,cfg,json.loads(_rp.read_text())['median_absolute_depth_error_m'] if _rp.exists() else 0.)
        init_report['voxel_m']=dict(value=cfg.voxel_m,source='configured',note='CAD-based adaptive voxel disabled: object size unknown before segmentation')
        if cfg.target_selection=='annotated_masks':
            from .object_init import select_targets_by_masks
            rec.segment_labels=rec.labels.copy();rec.segment_eps_m=next(r['value'] for r in init_report['parameters'] if r['name']=='dbscan_eps_m')   # geometric segments, kept for closure_attached_points
            cap.objects,rec.labels,init_report['target_selection']=select_targets_by_masks(Capture(dataset),rec,cap.objects,cfg,*(next(r['value'] for r in init_report['parameters'] if r['name']==k) for k in ('dbscan_eps_m','solid_lateral_radius_m')),prm={r['name']:r['value'] for r in init_report['parameters']})
        if cfg.exact_mask_membership:   # non-tool points at table height ARE the table: represented by the support plane (+clearance), not as point obstacles
            cfg.environment_ignore_table_band_m=next(r['value'] for r in init_report['parameters'] if r['name']=='object_height_threshold_m')
            init_report['table_band_m']=dict(value=cfg.environment_ignore_table_band_m,source='measured table threshold t (object_height_threshold_m)',decision='user 2026-12-04')
        save(out/'object_init.json',init_report)
        rec.report['label_counts']={str(i):int(sum(rec.labels==i)) for i in range(len(cap.objects)+1)}
        rec.save(out/'reconstruction.npz');save(out/'reconstruction_report.json',rec.report)
        if not cap.objects:
            raise RuntimeError('No object segmented inside the operating envelope; see object_init.json (explicit failure, no grasp claimed)')
        progress(f'object_init: {len(cap.objects)} observed objects')
    al=alignment(cap,rec,cfg);save(out/'object_alignment.json',al)
    if observed and (Path(dataset)/'sam6d_scene/annotations.json').exists():
        from .object_init import evaluate_against_annotations
        save(out/'object_init_evaluation.json',evaluate_against_annotations(Capture(dataset),rec,cap.objects,cfg))
    planes=obstacle_planes(rec,cfg,out,{r['name']:r['value'] for r in init_report['parameters']} if observed else None);estimate_normals(cap,rec,cfg,out)
    pools={o.name:generate(o,rec.plane[:3],cfg) for o in cap.objects}
    rows=plan_all(cap,rec,al,specs,cfg,out,planes,progress,pools,workers)
    result=finish(cap,rec,rows,specs,cfg,out)
    save(out/'run_provenance.json',dict(finished_utc=datetime.now(timezone.utc).isoformat(),pipeline_seconds=time.perf_counter()-t,config_sha256=digest(config),hardware_sha256={Path(p).name:digest(p) for p in grippers}))
    if figures:
        from .geometry_report import render
        render(out,cap,rec,rows,specs,cfg)
    return result
