# GPAgnostic — OPT5 (experimental research patch)

## Intent

Explore gripper-dependent geometric feasibility while preserving the original
10 scientific validation gates and the aggressive OPT4 scene ablation as a
**clearly labeled experimental assumption**. An increase in PASS is not promised.
A *Full Geometric PASS* would still require the observed-scene assumptions,
original target CAD caveat, robot arm IK and dynamics to be evaluated separately.

## Implemented

1. **2FG7 / all URDF link collision blocks**: `resources()` now combines all
   `<collision>` mesh elements on each OEM link instead of silently using only
   the first one. Supports URDF mesh `scale`; does **not** edit OEM STL models.
   This is a potential, not confirmed, explanation for the apparent missing
   section. The original source STL/URDF on the user's Windows machine is
   necessary to determine whether a visual hole is real or an artifact.
2. **2FG7 CAD audit**: `scripts.opt5_cad_audit` exports
   `OPT5_2FG7_CAD_audit.json` and `OPT5_2FG7_visual_collision.html`, including
   visual and collision geometries, open boundary-edge counts, connected
   components, SHA256, missing meshes, and collision-link multiplicity. The
   viewer switches between OEM visual/collision overlays. A boundary is not
   necessarily a physical hole. Display simplification does not affect physics.
3. **OPT5 candidate refinement**: For a bounded set of environment-PASS,
   target-PASS or jointly-PASS candidates, try additional rotations about the
   actual gripper closing axis through the planned contact midpoint. Keep
   CAD contact points fixed, preserve opening, re-evaluate the **same** target
   and environment gates on every refined pose. No synthetic PASS or blanket
   collision threshold change. Candidate budget remains 200 per object+gripper.
4. **Approach alternatives**: Deterministic multiple lateral or diagonal
   corridors using the same conservative swept geometry. A failed final
   configuration invalidates all paths; no waypoint-only validation shortcut.
5. **2FG7 closure**: Subdivide the OEM prismatic jaw movement by up to 2 mm
   width increments; validate swept covers of both intermediate end states.
   Existing RG joint interpolation and curvature bounding remain in effect.
6. **Correct scientific trajectory reporting**: A diagnostic trajectory
   drawn for an already-rejected candidate is now stored under
   `diagnostic_checks` without overwriting `checks.approach` and
   `checks.closure`. This prevents misleading approach-PASS counts when
   `target_body` or `environment` failed.
7. **Cache reuse**: `scripts.opt5_run_cached` may reuse an unchanged OPT4 *raw*
   reconstruction, validates input audit and reconstruction configuration,
   but re-filters the raw points, rebuilds the obstacle model, re-screens the
   candidates and revalidates the trajectory geometry from scratch.

## Important limits

- OEM URDF/STL assets are deliberately **not bundled**. The previous OPT4
  project on the user's PC must already contain `model.urdf`, all meshes and
  SRDF files under `grasp_planner/assets/onrobot_*`.
- The presented OPT4 data contain 785 environment PASS but ZERO joint static
  PASS and ZERO full PASS. This patch cannot logically promise more closure
  PASS until jointly feasible static candidates are found.
- The OPT4 `halo_policy: experimental_roi` deletes 7,331 background points
  without full depth-ray confirmation; any additional PASS remains conditional.
- Original target CADs are non-watertight and are checked with conservative
  convex envelopes plus localized tip-witness assumptions. This patch does
  **not** silently replace this with a permissive surface-only model.
- Not certified for real robot execution: robot-arm IK, reachability, dynamics,
  unknown environment volume, physical grasp stability remain unverified.

## Windows instructions

Download `GraspPlanner_OPT5_PATCH.zip` and `GraspPlanner_OPT5_RUN.ps1` into the
Windows Downloads folder. The PowerShell runner creates an independent OPT5
project from the latest verified OPT4 project and a new result directory.
It runs deterministic regression tests before starting geometric planning.

Inspect: `OPT5_metrics.md`, `all_candidates.json`,
`OPT5_2FG7_CAD_audit.json`, `OPT5_2FG7_visual_collision.html`, `report.html`,
and the saved `gripper_generation.json` files.

To test without the aggressive halo deletion, create a **new independent run**
with `halo_policy: off` and compare to the experimental run; results must not
be conflated.
