import argparse, json, os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Grasp Planner V3.0 research pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--dataset", required=True)
    a.add_argument("--config", required=True)
    a.add_argument("--gripper", action="append", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--workers", type=int, default=1, help="parallel (gripper, object) planning processes; same candidates and statuses as 1")
    a.add_argument("--no-figures", action="store_true", help="skip the PNG figures (results unchanged)")
    a = sub.add_parser("serve")
    a.add_argument("--data-root", required=True)
    a.add_argument("--runs-root", required=True)
    a.add_argument("--port", type=int, default=8000)
    a = sub.add_parser("schemas")
    a.add_argument("--output", default="docs")
    a = sub.add_parser("calibrate", help="LF world -> robot base from touched points (writes calibration.json; moves nothing)")
    a.add_argument("--dataset", required=True)
    a.add_argument("--points", required=True, help="CSV: frame_id,u,v,x_base,y_base,z_base (metres)")
    a.add_argument("--output", required=True)
    a = sub.add_parser("workspace-bounds", help="workspace_bounds_m in the LF world frame from table corners touched with the TCP (after calibrate)")
    a.add_argument("--calibration", required=True); a.add_argument("--corner", nargs=3, type=float, action="append", required=True, metavar=("X", "Y", "Z"), help="corner in the robot base frame [m]; >= 2 opposite corners")
    a.add_argument("--side-m", type=float, default=.05); a.add_argument("--up-m", type=float, default=.3, help="margins as in configs/planner_lab.yaml")
    a = sub.add_parser("export-robot", help="robot-frame plans for ROS 2 / MoveIt (files only; executable=false)")
    a.add_argument("--run", required=True)
    a.add_argument("--calibration", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--k", type=int, default=None, help="max plans per gripper and object in rank order (default: all; user decision 2026-12-15)")
    a.add_argument("--urdf")
    a.add_argument("--base-link", default="base_link")
    a.add_argument("--tip-link", default="tool0")
    a.add_argument("--flange-from-mount", help="JSON file with a 4x4 matrix (gripper mounting spec)")
    a.add_argument("--hold-s", type=float, default=2.0, help="lift-and-return: hold time at the top (task parameter)")
    a.add_argument("--require-mechanics-pass", action="store_true", help="export only slip PASS + twist PASS + squeeze not FAIL grasps")
    a = sub.add_parser("lab-export", help="robot-frame plans from the lab parameter file (configs/lab/*.yaml); moves nothing")
    a.add_argument("--lab", required=True); a.add_argument("--run", required=True); a.add_argument("--output", required=True)
    a.add_argument("--dataset", help="LF recording (only for calibration.mode touch_points)")
    a.add_argument("--k", type=int, default=None, help="max plans per gripper and object in rank order (default: all mechanics PASS; user decision 2026-12-15)")
    phys_args = lambda a: (a.add_argument("--lift-m", type=float, default=.1), a.add_argument("--v", type=float, default=.1, help="lift speed [m/s]"),
                           a.add_argument("--max-slip-mm", type=float, default=10.), a.add_argument("--max-twist-deg", type=float, default=10., help="task tolerance: tool motion in the jaws (user-confirmed 2026-12-13)"),
                           a.add_argument("--workers", type=int, default=1, help="parallel MuJoCo processes (one plan each; same results)"))
    phys_args(a)  # lab-export runs the physics check itself (user decision 2026-12-13)
    a = sub.add_parser("physics-check", help="re-run the MuJoCo lift test on exported plans (lab-export already runs it); marks status.physics_sim")
    a.add_argument("--plans", required=True); a.add_argument("--run", required=True)
    phys_args(a)
    a = sub.add_parser("simulate-pick-place", help="KINEMATIC pick & place animation of planned grasps (no physics)")
    a.add_argument("--run", required=True); a.add_argument("--output", required=True)
    a.add_argument("--candidate", help="one candidate id (default: per gripper/object, mechanics order)")
    a.add_argument("--per-object", type=int, default=1)
    a = sub.add_parser("simulate-physics", help="PHYSICS (MuJoCo) pick & place of planned grasps; needs the sim extra")
    a.add_argument("--run", required=True); a.add_argument("--output", required=True)
    a.add_argument("--candidate"); a.add_argument("--per-object", type=int, default=1)
    a.add_argument("--v-max", type=float, default=0.1, help="TCP speed limit [m/s] (task parameter)")
    args = p.parse_args()
    if args.cmd == "calibrate":
        from .robot_export import calibrate_csv

        c = calibrate_csv(args.dataset, args.points, args.output)
        print(json.dumps({k: c[k] for k in ("points", "rms_mm", "max_mm", "leave_one_out_mm")}, indent=2))
        return
    if args.cmd == "workspace-bounds":
        from .robot_export import workspace_bounds

        if len(args.corner) < 2: raise SystemExit("need >= 2 opposite table corners")
        print(json.dumps({"workspace_bounds_m": workspace_bounds(json.loads(Path(args.calibration).read_text())["world_from_base"], args.corner, args.side_m, args.up_m)}))
        return
    if args.cmd == "simulate-physics":
        from .physics_sim import run as phys

        res = phys(args.run, args.output, args.candidate, args.per_object, args.v_max)
        print(len([r for r in res if r.get("cases")]), "simulated in physics ->", args.output)
        return
    if args.cmd == "simulate-pick-place":
        from .pick_place_sim import run as sim

        res = sim(args.run, args.output, args.candidate, args.per_object)
        print(sum(r["status"] == "PASS" for r in res), "of", len(res), "simulated pick & place PASS (kinematic) ->", args.output)
        return
    if args.cmd == "physics-check":
        from .physics_sim import check_plans

        res = check_plans(args.plans, args.run, args.lift_m, args.v, max_slip_mm=args.max_slip_mm, max_twist_deg=args.max_twist_deg, workers=args.workers)
        print(sum(r["status"] == "PASS" for r in res), "of", len(res), "plans hold the tool in simulation (status.physics_sim) ->", args.plans)
        return
    if args.cmd == "lab-export":
        from .lab import export as lab_export

        plans = lab_export(args.lab, args.run, args.output, args.dataset, args.k)
        print(len(plans), "plans written to", args.output, "- physics check (MuJoCo) ...", flush=True)
        from .physics_sim import check_plans

        res = check_plans(args.output, args.run, args.lift_m, args.v, max_slip_mm=args.max_slip_mm, max_twist_deg=args.max_twist_deg, workers=args.workers)
        print(sum(r["status"] == "PASS" for r in res), "of", len(res), "plans hold the tool in simulation (status.physics_sim; executable=false; next: ros2/check_plans.py, then ros2/execute_plan.py)")
        return
    if args.cmd == "export-robot":
        from .robot_export import export

        F = json.loads(Path(args.flange_from_mount).read_text()) if args.flange_from_mount else None
        if isinstance(F, dict):   # {matrix, source, how_to}: a template without a measured matrix must not run
            if F.get('matrix') is None:
                raise SystemExit(f'{args.flange_from_mount}: flange_from_mount not measured yet. ' + F.get('how_to', ''))
            F = F['matrix']
        plans = export(args.run, args.calibration, args.output, args.k, args.urdf, args.base_link, args.tip_link, F, args.hold_s,
                       require_mechanics_pass=args.require_mechanics_pass)
        print(len(plans), "plans written to", args.output, "(executable=false)")
        return
    if args.cmd == "run":
        from .pipeline import run

        print(
            json.dumps(
                run(
                    args.dataset,
                    args.config,
                    args.gripper,
                    args.output,
                    workers=args.workers,
                    figures=not args.no_figures,
                ),
                indent=2,
            )
        )
    elif args.cmd == "serve":
        import uvicorn

        os.environ["GRASP_DATA_ROOT"] = str(Path(args.data_root).resolve())
        os.environ["GRASP_RUNS_ROOT"] = str(Path(args.runs_root).resolve())
        uvicorn.run("grasp_planner.api:app", host="127.0.0.1", port=args.port)
    else:
        from .models import save
        from .geometry_config import GeometryConfig as PlannerConfig
        from .ur_hardware import HardwareSpec as GripperConfig

        for c in [PlannerConfig, GripperConfig]:
            save(
                Path(args.output) / (c.__name__ + ".schema.json"), c.model_json_schema()
            )


if __name__ == "__main__":
    main()
