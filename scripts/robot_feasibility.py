"""Kinematic feasibility of a run's geometry-PASS grasps for ANY robot (report-only, nothing is executed).

Usage:
  PYTHONPATH=. python scripts/robot_feasibility.py <run_dir> <robot.urdf> <base_link> <flange_link> <calibration.json>
calibration.json: {"world_from_base": 4x4, "flange_from_mount": 4x4, "source": "<calibration report / tool-flange spec>"}
world_from_base MUST come from a calibration report (camera/world to robot base); flange_from_mount from the
gripper mounting specification. Writes <run_dir>/robot_feasibility.json.
"""
import collections, json, sys
from pathlib import Path
import numpy as np
from grasp_planner.models import save
from grasp_planner.robot import SerialChain, feasibility


def main(run_dir, urdf, base, tip, calib):
    run_dir = Path(run_dir); cal = json.loads(Path(calib).read_text())
    chain = SerialChain(Path(urdf).read_text(), base, tip)
    W, F = np.asarray(cal['world_from_base'], float), np.asarray(cal['flange_from_mount'], float)
    src = run_dir / 'all_candidates.json'
    rows = json.loads(src.read_text()) if src.exists() else [r for f in sorted(run_dir.glob('OnRobot_*_candidates.json')) for r in json.loads(f.read_text())]
    out = {r['id']: feasibility(chain, W, F, np.asarray(r['world_from_mount'])) for r in rows if r['status'] == 'PASS'}
    save(run_dir / 'robot_feasibility.json', dict(robot_urdf=str(urdf), chain=f'{base}->{tip}', dof=chain.dof,
                                                  calibration_source=cal.get('source', 'UNSPECIFIED'), results=out))
    print(len(out), 'geometry-PASS grasps:', dict(collections.Counter(v['status'] for v in out.values())),
          '| within limits:', sum(v.get('within_limits', False) for v in out.values()))


if __name__ == '__main__':
    main(*sys.argv[1:6])
