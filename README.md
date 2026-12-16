# Grasp Planner: Object-Agnostic Geometric Grasp Planning from RGB-D Scenes

This research prototype generates and geometrically validates parallel-jaw grasp candidates from an RGB-D-based 3D reconstruction and manufacturer-provided gripper models (OnRobot RG2, RG6, 2FG7).

- **Q2 (TDK version, commit `d72434c`):** used the annotated CAD models of the objects.
- **Current version:** initializes the target objects from the observed point cloud. Instance masks from the Label Factory select which points belong to the target. CAD models and poses are used for evaluation only.

## Research scope and limitations

- **What `PASS` means:** a candidate satisfies the configured geometric checks. It does **not** show physical grasp stability, robot-arm IK feasibility, or successful execution on a real robot.
- **No robot validation yet:** no real-robot experiment has been performed with this version.
- **Mechanics are report-only:** center of mass, gravity lever arm, and slip margin are estimates with source-labelled intervals. They never change a gate.
- **Indirect CAD dependency:** the Label Factory instance masks are rendered from posed CAD models.
  - The planner's geometry (solids, contacts, collisions) comes from the measured point cloud.
  - The mask that selects target points still derives from CAD.

## Results

Result summaries are in `docs/results/`; full result directories are not in git. They cover:
- the 600-candidate run on the hand-tool dataset;
- mechanics (COM and lever arm);
- the COM check against CAD;
- the LabWare unseen-object test.

## Repository structure

```text
grasp_planner/            Core algorithms, object initialization, gripper/robot adapters
  assets/                 OnRobot manufacturer models and license
configs/                  Planner and gripper configurations (planner_observed*.yaml = current)
scripts/                  Import, auditing, benchmarking, reporting
  analysis/               Post-hoc analyses (mechanics, COM vs CAD)
tests/                    Automated tests
docs/                     Architecture, method, API, schemas
  results/                Result summaries
opt_versions/             OPT1–OPT7 optimization notes of the previous versions
examples/                 Example client
provenance/               Data provenance and checksums
```

## Installation

Python 3.10 or newer is required, along with a platform-compatible installation of `python-fcl`. The versions used for testing are listed in `requirements-tested-baseline.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -c requirements-tested-baseline.txt -e ".[api,test,sim]"
bash run_tests.sh
```

Example run on a Label Factory scene with the observed-object configuration:

```powershell
.\.venv\Scripts\python.exe -m grasp_planner.cli run --dataset ..\data\0000 --config .\configs\planner_observed.yaml --gripper .\configs\grippers\rg2.yaml --gripper .\configs\grippers\rg6.yaml --gripper .\configs\grippers\2fg7.yaml --output ..\runs\example
```

The planner requires the original capture data (not included).

## Real-robot preparation (no motion is ever started by this code)

The planner stays robot-agnostic; these tools turn a finished run into files for a supervised robot test.

1. **Calibration (Label Factory world -> robot base).**
   - Pick at least 4 well-spread points visible in one Label Factory frame (for example, table corners or marker corners).
   - Note their pixels (u, v) and touch each one with the robot TCP. Write `frame_id,u,v,x_base,y_base,z_base` to a CSV.
   - Then run:
   ```powershell
   .\.venv\Scripts\python.exe -m grasp_planner.cli calibrate --dataset ..\data\0000 --points touch.csv --output calibration.json
   ```
   - The command reports the fit residuals and the leave-one-out errors in mm. No threshold is applied: the operator accepts or rejects the calibration.
2. **Plan export for ROS 2 / MoveIt.**
   ```powershell
   .\.venv\Scripts\python.exe -m grasp_planner.cli export-robot --run ..\runs\example --calibration calibration.json --output robot_plans [--urdf robot.urdf --base-link base_link --tip-link tool0 --flange-from-mount mount.json]
   ```
   - **Selection.** Per gripper and object, it writes the first k geometry-PASS grasps (default 3). The order is fixed in advance: mechanics ranking (slip PASS, twist PASS, squeeze-out not FAIL, smaller worst-case COM lever, score), otherwise score. A grasp that only repeats an already selected one, up to the 180° jaw symmetry, is skipped.
   - **Plan steps** in the robot base frame:
     1. pregrasp;
     2. straight approach; the last `sensor_uncertainty_m` is a slow contact zone (at most the jaw closing speed);
     3. close (width plus the force interval; minimum = max of the slip and twist requirements);
     4. lift, hold and lower along the support normal. Only with the `lift` gate PASS, slip PASS, twist not FAIL and a positive allowed acceleration; acceleration capped by the mechanics `accel_allowed_m_s2`. Hold time: `--hold-s`;
     5. open;
     6. straight retreat.
   - **Optional reachability.** With a URDF, IK reachability is checked for every waypoint.
   - **Other outputs:**
     - `scene_base.ply`: the observed scene in the base frame, for the MoveIt planning scene;
     - `trial_log.csv`: a template for recording trials.
   - Every plan stays `executable=false`.
3. **MoveIt plan-only check.** `ros2/check_plans.py` runs on a ROS 2 machine with the robot's MoveIt.
   - It checks collision-free IK at the pregrasp, then the Cartesian approach, lift/lower (if exported) and retreat fractions. The tool is not attached in the MoveIt scene, so the carried-object check is the planner's `lift` gate.
   - It does not execute anything. It was written without a robot and has not been run yet.

Physical execution requires human authorization, reduced speed, an operator at the emergency stop, and a dry run above the table first.

### Prepared target: UR16e + OnRobot RG6 (robot model not yet confirmed on site)

- **Arm kinematics.** `configs/robots/ur16e/` holds verbatim copies of the official UR16e kinematics and joint limits (Universal_Robots_ROS2_Description, humble, commit b8de82c; nominal, not the robot's factory calibration). `scripts/ur_kinematic_urdf.py` turns them into `ur16e_kinematic.urdf` (kinematics + collision meshes, same frames as `ur_macro.xacro`). The controller frame `base` is the root, so TCP coordinates read on the pendant can go into the calibration CSV unchanged. `tests/test_ur16e.py` checks FK against the UR DH model and an IK round trip.
- **Other UR models.** `configs/robots/{ur3e,ur5e,ur10e,ur20,ur30}/` are built the same way (same pinned commit, collision meshes and origins per `config/<type>/visual_parameters.yaml`; UR3e wrist 3 is continuous). `tests/test_ur_models.py` checks each FK against UR's DH table, the IK round trip and the mesh placement. If the type plate is not a UR16e: set `robot.urdf` in the lab file to `configs/robots/<type>/<type>_kinematic.urdf` and start the driver with `ur_type:=<type>`; the planning run is unchanged.
- **Mounting.** `configs/robots/ur16e/flange_from_mount_rg6.json` is a template (`tool0` -> RG6 mounting face). Its matrix is not measured, and the export refuses to run with it until it is filled in.
- **Commands.**
  ```powershell
  .\.venv\Scripts\python.exe -m grasp_planner.cli export-robot --run ..\runs\<run with RG6> --calibration calibration.json --output robot_plans --urdf configs\robots\ur16e\ur16e_kinematic.urdf --base-link base --tip-link tool0 --flange-from-mount configs\robots\ur16e\flange_from_mount_rg6.json
  ```
  On the ROS 2 machine (ROS 2 Humble, Universal_Robots_ROS2_Driver with `ur_type:=ur16e`, ur_moveit_config): `python3 ros2/check_plans.py robot_plans --group ur_manipulator --link tool0 --poses flange`.
- **Arm collision.** The URDF also carries the official UR16e collision meshes (`configs/robots/ur16e/meshes/`, BSD-3, see `SOURCE.txt`). The export tries every IK branch of the pregrasp and keeps the first one whose dense straight approach (5 mm steps, one branch) stays within the joint limits and keeps the arm meshes at least `sensor_uncertainty_m` away from the observed points and the support plane. Otherwise the next grasp is used. The checked joint path is written into `plans.json`.
- **Gripper driver.** The RG6 is driven by the ABC-iRobotics `onrobot-ros2` package (Modbus TCP; tested by its authors on the RG6 under ROS 2 Humble). The executor uses its `/onrobot/sendCommand` service: width in 1/10 mm, `c` = close with the driver's force.

### Lab workflow: fill one parameter file, then run

Everything measured in the lab goes into **`configs/lab/ur16e_rg6.yaml`**. Copy it, then fill every `null`:

| field | where it comes from |
|---|---|
| `robot.model_confirmed`, `gripper.model_confirmed` | type plates (UR16e? RG6?) |
| `gripper.quick_changer_thickness_m`, `mount_yaw_deg`, `mount_source` | caliper + datasheet; yaw checked by jogging |
| `calibration.mode` (+ `touch_points_csv`), `flange_camera_source` | how the Label Factory camera poses relate to the robot base (see the comments in the file) |

`selection.require_mechanics_pass: true` (default) exports only grasps with slip PASS, twist PASS and squeeze not FAIL, i.e. grasps the conservative mechanics does not predict to be dropped. `lab-export` refuses to run while a required field is `null`.

`--workers N` (planning: one process per gripper/object; physics: one per plan) gives the same candidates, statuses and physics
results as the serial run (scene 0001, RG6: bit-identical 600 candidates and 71 physics results); use at most the number of CPU cores.
`--no-figures` skips the PNG figures only.

```bash
# 0. Label Factory 1.0 camera poses come from SfM (world frame != robot base) -> calibration.mode: touch_points. After calibrate,
#    touch two opposite table corners with the TCP (base frame, pendant) and paste the printed workspace_bounds_m into my_planner_lab.yaml
python -m grasp_planner.cli workspace-bounds --calibration calibration.json --corner <x y z> --corner <x y z>
# 1. plan on the LF recording of the lab scene (RG6 only); my_planner_lab.yaml = copy of configs/planner_lab.yaml with workspace_bounds_m filled (Q2_final has no mechanics -> lab-export would skip every grasp)
python -m grasp_planner.cli run --dataset <LF recording> --config my_planner_lab.yaml --gripper configs/grippers/rg6.yaml --output lab_run --workers 4
# 2. robot-frame plans + MoveIt scene from the lab parameters, then the physics second filter (MuJoCo, sim extra): every plan is lifted
#    0.1 m in simulation, worst case m_max, mu_min and the COM moved by its estimated radius to the worst side (non-uniform density);
#    PASS = held, slip <= 10 mm, twist <= 10 deg; the executor runs only PASS (moves nothing; ~85 s per plan).
#    Every mechanics-PASS grasp is checked (no top-k cut; --k N limits it). --workers: parallel processes, one plan each.
python -m grasp_planner.cli lab-export --lab my_lab.yaml --run lab_run --output lab_plans --workers 4
# 3. on the ROS 2 machine: plan-only MoveIt check (moves nothing)
python3 ros2/check_plans.py lab_plans --group ur_manipulator --link tool0 --poses flange
# 4. MOVES THE ROBOT, only with human authorization, pendant speed slider low, operator at the E-stop:
python3 ros2/execute_plan.py lab_plans --plan <plan_id> --stop-at pregrasp --authorized-by "<name>"   # then hover, then grasp
```

`ros2/execute_plan.py` opens the gripper, moves to the pregrasp with MoveIt (free move: support plane, observed points as 2 cm cubes, gripper box on `tool0`), then runs exactly the exported joint path: `--stop-at hover` stops `motion.hover_m` before the grasp, `--stop-at grasp` closes, opens and retreats. There is no lift. It asks for a typed `yes` before every motion. **Status: written without a robot or ROS installation and not yet run.** Test it first with fake hardware or URSim.

## Documentation

- `docs/ARCHITECTURE.md`: data flow, modules, and important functions (Q2).
- `docs/RESULTS_SUMMARY.md`: Q2 results and their interpretation.
- `docs/METHOD_AND_TDK.md`: technical background for the research project.
- `NOTICE.md`: data provenance and third-party materials.

Verify the licensing of your own code and the usage terms of all included manufacturer-provided data before making the repository public.
