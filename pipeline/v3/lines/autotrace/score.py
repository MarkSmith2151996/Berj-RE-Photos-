"""Score an autotrace result against a separately kept answer key (run after tracing; the tracer never reads keys).

  python -m pipeline.v3.lines.autotrace.score --trace DIR/trace.json --key answer_key/Z2.json [--out score.json]

Only marks the tracer drew count (flagged / undrawn ones do not). A key item whose body is visible is a visible
mark even when both its ends are hidden. A key item is found when drawn zone marks of the same kind (stripe, or outline = edge/divider) lie along it: angle
within 8 degrees, mean distance from the key line under 0.75 ft, covering at least half of it. A drawn zone mark that
lies along no key item is a false mark. Endpoint error: for every visible key end of a found item, the distance (in)
to the nearest end point of the marks that found it (any zone mark end when none of those ends is within 3 ft, as
where one drawn edge runs straight through a key corner). Hidden key ends are checked for a hidden flag instead.
"""
import argparse
import json
from pathlib import Path

import numpy as np

OUTLINE = ('edge', 'divider')


def kind_of(k): return 'stripe' if k == 'stripe' else 'outline'


def along(key_ab, mark_ab, ang_tol=8., dist_tol=.75):
    """(fraction of the key segment covered by the mark, mean distance ft) when parallel enough, else (0, inf)."""
    a, b = np.asarray(key_ab, float); c, d = np.asarray(mark_ab, float)
    u = b - a; L = np.linalg.norm(u); u = u / L; v = d - c; Lm = np.linalg.norm(v)
    if Lm < 1e-6: return 0., np.inf
    v = v / Lm; ang = np.degrees(np.arccos(min(1., abs(u @ v))))
    if ang > ang_tol: return 0., np.inf
    t = sorted([(c - a) @ u, (d - a) @ u]); lo, hi = max(0., t[0]), min(L, t[1])
    if hi <= lo: return 0., np.inf
    n = np.array([-u[1], u[0]]); s = np.linspace(lo, hi, 20)
    # distance from key samples to the mark's line
    pts = a + np.outer(s, u); w = np.array([-v[1], v[0]]); dist = np.abs((pts - c) @ w).mean()
    return ((hi - lo) / L, float(dist)) if dist <= dist_tol else (0., float(dist))


def score(trace_marks, key):
    items = key['items']; marks = [m for m in trace_marks if m['kind'] in OUTLINE + ('stripe',)]
    used = np.zeros(len(marks), bool); rows = []; errs = []
    all_ends = np.array([p for m in marks for p in m['pts']]) if marks else np.zeros((0, 2))
    for it in items:
        cov = []; hits = []
        for j, m in enumerate(marks):
            if kind_of(m['kind']) != kind_of(it['kind']): continue
            f, dist = along(it['pts'], m['pts'])
            if f > 0: cov.append((f, dist)); hits.append(j)
        covered = min(1., sum(f for f, _ in cov))
        found = covered >= .5
        if found: used[hits] = True
        ends = []
        for e, st in zip(it['pts'], it['ends']):
            e = np.asarray(e, float)
            if st != 'visible':
                # hidden key end: is the trace's nearest end flagged hidden?
                near = None
                for j in hits:
                    for q, est in zip(marks[j]['pts'], marks[j]['ends']):
                        dd = np.linalg.norm(np.asarray(q) - e)
                        if near is None or dd < near[0]: near = (dd, est)
                ends.append(dict(status='hidden', trace_flag=None if near is None else near[1],
                                 trace_dist_in=None if near is None else round(near[0] * 12, 1)))
                continue
            if not found: ends.append(dict(status='visible', err_in=None)); continue
            cand = np.array([p for j in hits for p in marks[j]['pts']])
            dd = np.linalg.norm(cand - e, axis=1).min() if len(cand) else np.inf
            if dd > 3. and len(all_ends): dd = np.linalg.norm(all_ends - e, axis=1).min()
            ends.append(dict(status='visible', err_in=round(float(dd) * 12, 1))); errs.append(float(dd) * 12)
        rows.append(dict(id=it['id'], kind=it['kind'], found=bool(found), covered=round(float(covered), 2),
                         mean_dist_in=round(float(np.mean([d for _, d in cov])) * 12, 1) if cov else None,
                         marks=[int(j) for j in hits], ends=ends))
    false = [dict(index=int(j), kind=m['kind'], pts=m['pts'], length_ft=m.get('length_ft')) for j, m in enumerate(marks) if not used[j]]
    body = {it['id']: it.get('body', 'visible') for it in items}
    vis_items = [r for r in rows if body[r['id']] != 'hidden']          # a visible mark, whatever its ends
    return dict(found=int(sum(r['found'] for r in vis_items)), visible_items=len(vis_items), false_marks=len(false),
                endpoint_err_in=dict(median=round(float(np.median(errs)), 1) if errs else None,
                                     max=round(float(np.max(errs)), 1) if errs else None, n=len(errs)),
                hidden_ends_flagged=sum(1 for r in rows for e in r['ends'] if e['status'] == 'hidden' and e.get('trace_flag') == 'hidden'),
                hidden_ends=sum(1 for r in rows for e in r['ends'] if e['status'] == 'hidden'),
                items=rows, false=false)


def main(argv=None):
    p = argparse.ArgumentParser(prog='autotrace.score', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trace', type=Path, required=True); p.add_argument('--key', type=Path, required=True)
    p.add_argument('--pass', dest='colour', default='yellow'); p.add_argument('--out', type=Path)
    a = p.parse_args(argv)
    tr = json.loads(a.trace.read_text())['passes'][a.colour]; key = json.loads(a.key.read_text())
    best = score([m for m in tr['marks'] if m.get('drawn', m['kind'] in OUTLINE or m.get('decision') == 'drawn')], key)
    per_round = []
    for r in tr['rounds']:
        s = score(r['marks'], key)
        per_round.append(dict(round=r['round'], self_precision=r['self_precision'], self_recall=r['self_recall'], self_F=r['self_F'],
                              key_found=s['found'], key_visible=s['visible_items'], key_false=s['false_marks'],
                              key_err_median_in=s['endpoint_err_in']['median'], key_err_max_in=s['endpoint_err_in']['max']))
    out = dict(best_round=tr['best_round'], best=best, per_round=per_round)
    if a.out: a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in best.items() if k not in ('items', 'false')}, indent=1))
    for r in per_round: print(r)
    for r in best['items']: print(r['id'], 'FOUND' if r['found'] else 'MISSED', r['covered'], r['mean_dist_in'], [e.get('err_in', e.get('trace_flag')) for e in r['ends']])
    for f in best['false']: print('FALSE', f)
    return out


if __name__ == '__main__':
    main()
