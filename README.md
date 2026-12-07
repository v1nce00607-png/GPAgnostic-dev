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
.\.venv\Scripts\python.exe -m pip install -c requirements-tested-baseline.txt -e ".[api,test]"
bash run_tests.sh
```

Example run on a Label Factory scene with the observed-object configuration:

```powershell
.\.venv\Scripts\python.exe -m grasp_planner.cli run --dataset ..\data\0000 --config .\configs\planner_observed.yaml --gripper .\configs\grippers\rg2.yaml --gripper .\configs\grippers\rg6.yaml --gripper .\configs\grippers\2fg7.yaml --output ..\runs\example
```

The planner requires the original capture data (not included).

## Documentation

- `docs/ARCHITECTURE.md`: data flow, modules, and important functions (Q2).
- `docs/RESULTS_SUMMARY.md`: Q2 results and their interpretation.
- `docs/METHOD_AND_TDK.md`: technical background for the research project.
- `NOTICE.md`: data provenance and third-party materials.

Verify the licensing of your own code and the usage terms of all included manufacturer-provided data before making the repository public.
