# Results

Geometric PASS only; no real-robot validation.

## Per-run reports

Each `runs/<run>/report.html` shows the input, reconstruction, filtering, gates and the top 10 grasps. To view it, download or clone the repo and open the file in a browser.
The interactive 3D views (`scene_explorer.html`, `replay_*.html`) are too large for the repository. They are in the release zip: https://github.com/v1nce00607-png/GPAgnostic-dev/releases/tag/results-2026-12-07

| Run | Dataset | Gripper | Report |
|---|---|---|---|
| observed_0000_full600_2fg7 | Hand tools 0000 (600 cand.) | 2FG7 | [report](runs/observed_0000_full600_2fg7/report.html) |
| observed_0000_full600_rg2 | Hand tools 0000 (600 cand.) | RG2 | [report](runs/observed_0000_full600_rg2/report.html) |
| observed_0000_full600_rg6 | Hand tools 0000 (600 cand.) | RG6 | [report](runs/observed_0000_full600_rg6/report.html) |
| observed_0001_full600_2fg7 | Hand tools 0001 (600 cand.) | 2FG7 | [report](runs/observed_0001_full600_2fg7/report.html) |
| observed_0001_full600_rg2 | Hand tools 0001 (600 cand.) | RG2 | [report](runs/observed_0001_full600_rg2/report.html) |
| observed_0001_full600_rg6 | Hand tools 0001 (600 cand.) | RG6 | [report](runs/observed_0001_full600_rg6/report.html) |
| observed_0002_full600_2fg7 | Hand tools 0002 (600 cand.) | 2FG7 | [report](runs/observed_0002_full600_2fg7/report.html) |
| observed_0002_full600_rg2 | Hand tools 0002 (600 cand.) | RG2 | [report](runs/observed_0002_full600_rg2/report.html) |
| observed_0002_full600_rg6 | Hand tools 0002 (600 cand.) | RG6 | [report](runs/observed_0002_full600_rg6/report.html) |
| observed_0007_full600_2fg7 | Hand tools 0007 (600 cand.) | 2FG7 | [report](runs/observed_0007_full600_2fg7/report.html) |
| observed_0007_full600_rg2 | Hand tools 0007 (600 cand.) | RG2 | [report](runs/observed_0007_full600_rg2/report.html) |
| observed_0007_full600_rg6 | Hand tools 0007 (600 cand.) | RG6 | [report](runs/observed_0007_full600_rg6/report.html) |
| observed_lw0000_q_rg2 | LabWare 0000 (150 cand.) | RG2 | [report](runs/observed_lw0000_q_rg2/report.html) |
| observed_lw0000_q_rg6 | LabWare 0000 (150 cand.) | RG6 | [report](runs/observed_lw0000_q_rg6/report.html) |
| observed_lw0004_q_rg2 | LabWare 0004 (150 cand.) | RG2 | [report](runs/observed_lw0004_q_rg2/report.html) |
| observed_lw0004_q_rg6 | LabWare 0004 (150 cand.) | RG6 | [report](runs/observed_lw0004_q_rg6/report.html) |
| observed_lw0006_q_rg2 | LabWare 0006 (150 cand.) | RG2 | [report](runs/observed_lw0006_q_rg2/report.html) |
| observed_lw0006_q_rg6 | LabWare 0006 (150 cand.) | RG6 | [report](runs/observed_lw0006_q_rg6/report.html) |

## Summaries

- `full600_summary.md`, `full600_decision.json`: 600-candidate hand-tool run.
- `summary_p.md`: quick round p.
- `mechanics_full600*.txt`: COM lever arm and slip margin (report-only).
- `com_vs_cad*.json`: estimated COM vs CAD COM (evaluation only).
- `labware_2026-12-06.md`: unseen-object test on LabWare.
