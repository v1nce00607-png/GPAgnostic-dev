"""Summarize one planner round: geometry PASS per scene/gripper/target, coverage, first failing gate.

Usage: python scripts/analysis/summarize_round.py <round_suffix> [out.md]
Reads ../runs/observed_<scene>_<suffix>/OnRobot_*_candidates.json and object_init.json.
Geometry PASS only: not physical feasibility, not executability.
"""
import collections, json, sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3] / 'runs'


def summarize(suffix):
    lines = [f'# Round {suffix}: geometry PASS summary', '',
             'Geometric PASS != physical feasibility != executability. Counts are per tested candidate.', '']
    cover = total = keys = 0
    gates = collections.Counter()
    for run in sorted(RUNS.glob(f'observed_*_{suffix}')):
        if not run.is_dir():
            continue
        scene = run.name.split('_')[1]
        oi = run / 'object_init.json'
        names = {}
        if oi.exists():
            ins = json.loads(oi.read_text())['target_selection']['instances']
            names = {v['object']: k for k, v in ins.items() if isinstance(v, dict) and 'object' in v}
        lines += [f'## Scene {scene}', '', '| gripper | target | tested | geometry PASS | first failing gate (top 3) |', '|---|---|---|---|---|']
        files = sorted(run.glob('OnRobot_*_candidates.json'))
        if (run / 'all_candidates.json').exists():   # finished run: finish() merges and deletes the per-gripper files
            allrows = json.loads((run / 'all_candidates.json').read_text())
            groups = {h: [r for r in allrows if r['hardware'] == h] for h in sorted({r['hardware'] for r in allrows})}
        else:
            groups = {f.stem.replace('_candidates', ''): json.loads(f.read_text()) for f in files}
        for hw, rows in groups.items():
            by = collections.defaultdict(list)
            for r in rows:
                by[r['object_instance']].append(r)
            for t, rs in sorted(by.items()):
                req = rs[0].get('required_checks', [])
                c = collections.Counter()
                for r in rs:
                    k = r['checks']
                    g = next((x for x in req if k.get(x, {}).get('status') == 'FAIL'), 'PASS' if r['status'] == 'PASS' else 'other')
                    c[g] += 1
                p = c.pop('PASS', 0)
                gates.update(c)
                keys += 1; cover += p > 0; total += p
                top = ', '.join(f'{g} {n}' for g, n in c.most_common(3))
                lines.append(f'| {hw} | {names.get(t, t)} | {len(rs)} | {p} | {top} |')
        lines.append('')
    lines += ['## Totals', '', f'- target x gripper x scene combinations: {keys}',
              f'- with >=1 geometry PASS (coverage): {cover}', f'- geometry PASS total: {total}',
              f'- first failing gate over all non-PASS: {dict(gates.most_common())}', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    text = summarize(sys.argv[1])
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text, encoding='utf-8')
    print(text)
