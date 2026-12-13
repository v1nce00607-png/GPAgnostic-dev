"""Compare geometry PASS per (scene, gripper, object) across rounds, plus the mechanics ranking of the new round.

Usage: python scripts/analysis/compare_rounds.py <out.md> <label>=<glob> [<label>=<glob> ...]
  e.g. p='observed_*_p' A='observed_*_qA_*'   (globs relative to ../runs; one run dir = one or more grippers)
Objects are named by the evaluation-only annotation match (object_init_evaluation.json), else by target id.
Geometry PASS only: not physical feasibility, not executability.
"""
import collections, json, sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3] / 'runs'


def rows_of(run):
    f = run / 'all_candidates.json'
    if f.exists():
        return json.loads(f.read_text())
    out = []
    for g in run.glob('OnRobot_*_candidates.json'):
        out += json.loads(g.read_text())
    return out


def names_of(run):
    ev = run / 'object_init_evaluation.json'
    return {k: v.get('dominant') or k for k, v in json.loads(ev.read_text())['segments'].items()} if ev.exists() else {}


def scene_of(run):
    p = run.name.split('_')
    return p[1]


def collect(pattern):
    res, first, mech = collections.Counter(), collections.defaultdict(collections.Counter), {}
    tested = collections.Counter()
    for run in sorted(RUNS.glob(pattern)):
        if not run.is_dir() or not (run / 'summary.json').exists():
            continue
        nm, sc = names_of(run), scene_of(run)
        for r in rows_of(run):
            k = (sc, r['hardware'].replace('OnRobot_', ''), nm.get(r['object_instance'], r['object_instance']))
            tested[k] += 1
            if r['status'] == 'PASS':
                res[k] += 1
            else:
                first[k][next((g for g, v in r['checks'].items() if v and v.get('status') == 'FAIL'), 'UNVERIFIED')] += 1
        mf = run / 'mechanics_ranking.json'
        if mf.exists():
            for hw, objs in json.loads(mf.read_text())['ranking'].items():
                for t, lst in objs.items():
                    k = (sc, hw.replace('OnRobot_', ''), nm.get(t, t))
                    mech[k] = dict(slip_pass=sum(x['slip_status'] == 'PASS' for x in lst), n=len(lst),
                                   best_lever_mm=(1e3 * lst[0]['lever_worst_m'] if lst and lst[0]['lever_worst_m'] is not None else None))
    return res, tested, first, mech


def main(out, specs):
    data = {lab: collect(g) for lab, g in (s.split('=', 1) for s in specs)}
    labs = list(data)
    keys = sorted(set().union(*[set(d[1]) for d in data.values()]))
    L = ['# Round comparison: geometry PASS per (scene, gripper, object)', '',
         'Geometry PASS / tested candidates. Not physical feasibility, not executability. Object names are the evaluation-only annotation match.', '',
         '| scene | gripper | object | ' + ' | '.join(labs) + ' | first failing gate (' + labs[-1] + ') | mechanics (' + labs[-1] + '): slip PASS / ranked, best worst-case lever |',
         '|' + '---|' * (4 + len(labs) + 1)]
    for k in keys:
        cells = [f'{d[0][k]}/{d[1][k]}' if d[1][k] else '–' for d in data.values()]
        d = data[labs[-1]]
        fg = ', '.join(f'{g} {n}' for g, n in d[2][k].most_common(2))
        m = d[3].get(k)
        ms = f"{m['slip_pass']}/{m['n']}, {m['best_lever_mm']:.0f} mm" if m and m['best_lever_mm'] is not None else '–'
        L.append(f'| {k[0]} | {k[1]} | {k[2]} | ' + ' | '.join(cells) + f' | {fg} | {ms} |')
    L += ['', '| round | keys tested | keys with >=1 PASS | total PASS |', '|---|---|---|---|']
    for lab, d in data.items():
        ks = [k for k in keys if d[1][k]]
        L.append(f'| {lab} | {len(ks)} | {sum(d[0][k] > 0 for k in ks)} | {sum(d[0][k] for k in ks)} |')
    Path(out).write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L[-len(data) - 2:]))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
