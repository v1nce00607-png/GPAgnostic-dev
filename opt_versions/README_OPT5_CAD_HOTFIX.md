# GPagnostic OPT5 — CAD audit hotfix (missing visual DAE)

## Root cause

`onrobot_2fg7/model.urdf` refers to `package://onrobot_2fg7/meshes/base_link.dae` under a `<visual>` element, but that visual mesh is not available in the extracted OEM assets. The original `scripts/opt5_cad_audit.py` raised `FileNotFoundError` and prevented the entire grasp planner from running *before the planning stage*.

## Fix

- The OEM **visual** mesh is optional *for this diagnostic only*. Missing or unreadable visual mesh files are recorded in `OPT5_2FG7_CAD_audit.json` under `visual_sources_missing` / `visual_sources_unreadable`. `visual_status` becomes `INCOMPLETE`, and the HTML viewer explicitly states that the full visual mesh is unavailable. No replacement or fabricated visual mesh is supplied.
- Every OEM **collision** geometry element is still mandatory. Missing, unreadable, or unsupported non-mesh collision geometry remains fatal. This hotfix does **not** disable or loosen collision checks.
- The audit still reports watertightness, boundary edges, disconnected mesh components and link counts for the geometry it can load.
- Corrected the obsolete multiple-collision-tag warning to reflect that the OPT5 loader now combines all tags.

This fix **does not prove or repair a physical hole** in the 2FG7 mesh. If visual DAE files are missing, visual geometry cannot be examined. The original manufacturer visual CAD assets are needed to complete that comparison.

## Regression tests

Three independent tests cover: missing visual but valid collision (audit succeeds + HTML produced), missing collision (audit fails), and both present (complete audit). Alongside existing targeted tests: **26 passed** in a local environment *without* the proprietary OEM assets. Full real-scene integration must be run in the user's Windows installation.

## Usage

1. Download `GraspPlanner_OPT5_CAD_HOTFIX.zip` and `GraspPlanner_OPT5_CAD_HOTFIX_RESUME.ps1` into the Windows `Downloads` folder.
2. Run the PowerShell resume script as shown in the assistant answer. It backs up the prior CAD-audit Python file in the **existing** `GraspPlanner_V3_UR_OPT5_20261102_094906` project, applies the fix, runs the 26 targeted tests, runs OPT5, then produces OPT4-to-OPT5 metrics.
3. Inspect `OPT5_2FG7_CAD_audit.json` and `OPT5_2FG7_visual_collision.html`. If `visual_status=INCOMPLETE`, do not interpret apparent openings in the viewer as OEM physical holes.

## Unchanged research limits

`OPT4 halo_policy=experimental_roi`, non-watertight target CAD, robot-arm IK and dynamics not evaluated, no guarantee of Full Geometric PASS.
