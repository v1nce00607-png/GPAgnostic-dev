# GraspPlanner OPT4 — aggressive background halo ablation, with auditable provenance

This build is an EXPERIMENT, **not a certified reconstruction cleanup**. It
may increase Environment PASS because it assumes some unlabeled observed space
is empty; such a result is **not equivalent** to passing the original OPT3
scene. The conservative OPT3 run remains the unmodified reference.

## Changes

1. `geometry_config.py`: new `halo_policy` (`off`, `isolated_only`, `experimental_roi`),
   `halo_objects` whitelist, `halo_margin_m`, `halo_ceiling_margin_m`,
   `halo_plane_guard_m`, `halo_other_object_guard_m`. Defaults are `off`.
2. `cleaning.py`: 3D target CAD halo in **world support-plane coordinates**;
   orientation-independent despite the user's inverted 3D viewer. Protects
   object-labeled samples, the tabletop slab, and neighboring annotated CAD
   boxes. Only `label=0` points are eligible. `experimental_roi` deletes all
   eligible background samples in the selected ROI, *regardless of whether
   depth measurements proved free space*. The explicit policy is scientific
   sensitivity analysis, not proof that those points are noise.
3. `geometry_planner.py` / `pipeline.py`: explicit scene assumption in
   candidate `validation_scope`, `filter_policy` and top-level summary.
4. `opt4_preview.py`: check the potential impact of the ROI against OPT3's
   saved filtered scene without running full planning. First-collision witness
   counts are approximate and cannot predict PASS outcomes.
5. `opt4_run_cached.py`: reuse OPT3's **raw RGB-D fusion only** when the
   reconstruction parameters and capture audit match exactly. Filters all
   original unfiltered samples again and reruns all original collision checks.
6. `opt4_metrics.py` / `opt4_roi_visualize.py`: transparent OPT3-OPT4
   comparison, per-object removal counts, interactive 3D visualization of
   retained and removed samples.
7. `tests/test_opt4_halo.py`: protection, configuration and policy tests.

## Usage

Download **GraspPlanner_OPT4_PATCH.zip** and **GraspPlanner_OPT4_RUN.ps1** to
`%USERPROFILE%\Downloads` and execute the full PowerShell command shown in
ChatGPT. The script creates a new OPT4 project and result directory, preserving
OPT1, OPT3, and their baseline data. It uses the user's known capture 0000
and OPT3 results from 2026-11-01 21:21:39.

Inspect `OPT4_halo_review.html` before interpreting any increase. Red voxels
are *assumed false obstacles*, not sensor-confirmed empty space. If genuine
obstacles were erased, the experimental PASS numbers must not be presented as
validated robot grasps.

For a more conservative variant, change `halo_policy: isolated_only` in the
NEW OPT4 `configs/planner.yaml` and run into a *new result directory*; then
use that as an ablation against `experimental_roi` and OPT3. `off` disables
extra halo deletion. Do not change the manufacturer gripper CAD or clearance
thresholds to force a PASS.
