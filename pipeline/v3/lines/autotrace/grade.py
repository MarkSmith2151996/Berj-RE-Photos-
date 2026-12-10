"""Self-grade a trace by numbers against the photo's own paint, then fix and repeat (at most 8 rounds).

recall    share of the detected paint (base bar) that a drawn zone mark explains (within 0.3 ft); the self-grade
          uses the paint inside the traced zone grown by 1 ft, and the whole-box figures are logged beside it
precision share of the drawn mark length (where the ground is visible) that sits on paint
F         2PR / (P + R); the best round by the self-grade F is kept. Both numbers are logged every round, for the zone
          marks alone and for zone plus context marks (other paint in the box the tracer accounts for but does not draw).

Fixes between rounds, all from the numbers:
- unexplained paint on a predicted stripe line of a part -> look harder along that line at the lower bar;
- unexplained paint elsewhere that forms a straight run -> seed it as a line for the next round's outline;
- drawn stripe ends on bare asphalt -> trim them; stripes mostly on bare asphalt are dropped by the trace rule;
- context lines mostly on bare asphalt -> dropped;
- paint hidden by the pole, wires or a vehicle stays flagged hidden and is never filled.
A round that lowers the self-grade is undone and its changes are not proposed again.
"""
import cv2 as cv
import numpy as np

from . import shape as sh
from . import trace as tr

ZONE = ('edge', 'divider', 'stripe')


EDGE_MIN_ON_PAINT = .5   # an outline side under half on paint (where visible) is an inferred boundary, not a mark


def drawn(m):
    if m['kind'] == 'stripe': return m.get('decision') == 'drawn'
    if m['kind'] in ('edge', 'divider'):
        st = m['status']; vis = st >= 0
        return not m.get('box_limit') and bool(vis.any()) and float((st[vis] >= 1).mean()) >= EDGE_MIN_ON_PAINT
    return True


def explain_mask(marks, td, kinds):
    E = np.zeros((td.h, td.w), np.uint8); th = max(1, int(round(2 * sh.BAND_FT / td.res)))
    for m in marks:
        if m['kind'] not in kinds or not drawn(m): continue
        st = m['status']; n = len(st) - 1
        for i0, i1 in sh.runs(st >= 0):
            a = m['a'] + (m['b'] - m['a']) * i0 / max(n, 1); b = m['a'] + (m['b'] - m['a']) * i1 / max(n, 1)
            pa, pb = np.rint(td.to_px([a, b])).astype(int)
            cv.line(E, tuple(pa), tuple(pb), 1, th)
    return E > 0


def grade(t, L, td, colour, bar):
    P = sh.paint_px(L, bar, colour)
    nP = int(P.sum())
    res = {}
    for name, kinds in (('zone', ZONE), ('all', ZONE + ('context',))):
        E = explain_mask(t['marks'], td, kinds)
        on = vis = 0
        for m in t['marks']:
            if m['kind'] not in kinds or not drawn(m): continue
            st = m['status']; on += int((st >= 1).sum()); vis += int((st >= 0).sum())
        rec = float((P & E).sum() / max(nP, 1)); prec = float(on / max(vis, 1))
        res[name] = dict(recall=round(rec, 4), precision=round(prec, 4),
                         F=round(2 * prec * rec / max(prec + rec, 1e-9), 4))
    # recall of the zone marks against the paint inside the zone (parts grown by 1 ft): the zone's own paint
    if t['parts']:
        Z = np.zeros((td.h, td.w), np.uint8)
        for p in t['parts']:
            cv.fillPoly(Z, [np.rint(td.to_px(np.asarray(p.buffer(1.0).exterior.coords))).astype(np.int32)], 1)
        Pz = P & (Z > 0); Ez = explain_mask(t['marks'], td, ZONE)
        res['zone']['recall_inside'] = round(float((Pz & Ez).sum() / max(int(Pz.sum()), 1)), 4)
    # the self-grade: zone marks against the zone's own paint (precision on mark length, recall inside the zone)
    p_, r_ = res['zone']['precision'], res['zone'].get('recall_inside', 0.)
    res['self'] = dict(precision=p_, recall=r_, F=round(2 * p_ * r_ / max(p_ + r_, 1e-9), 4))
    return res


def diagnose(t, L, td, colour, state):
    """Changes for the next round from the numbers. Returns (new state, list of change notes)."""
    st = dict(state, lower=set(state['lower']), seeds=list(state['seeds']), trim=set(state['trim']),
              drop_ctx=set(state['drop_ctx']), banned=set(state.get('banned', ())))
    notes = []; keys = []
    ban = st['banned']
    P = sh.paint_px(L, state['bar'], colour)
    E = explain_mask(t['marks'], td, ZONE + ('context',))
    U = (P & ~cv.dilate(E.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).astype(np.uint8)
    n, lab, stats, _ = cv.connectedComponentsWithStats(U, 8)
    grid = [m for m in t['marks'] if m['kind'] == 'stripe']
    for i in range(1, n):
        if stats[i, cv.CC_STAT_AREA] * td.res ** 2 < .08: continue
        ys, xs = np.nonzero(lab == i); g = td.to_ground(np.c_[xs, ys].astype(float)); c = g.mean(axis=0)
        # on a predicted stripe line?
        hit = None
        for m in grid:
            d = m['b'] - m['a']; ln = np.linalg.norm(d)
            if ln < 1e-6: continue
            u = d / ln; nr = np.array([-u[1], u[0]]); s = (c - m['a']) @ u
            if abs((c - m['a']) @ nr) <= sh.BAND_FT + .1 and -1.0 <= s <= ln + 1.0: hit = m; break
        if hit is not None:
            key = (hit['grid']['part'], hit['grid']['k'])
            if key not in st['lower'] and ('lower', key) not in ban:
                st['lower'].add(key); keys.append(('lower', key)); notes.append(f'look harder on stripe line {key} (unexplained paint at {c.round(1).tolist()})')
            continue
        # a straight run of unexplained paint -> seed segment
        if len(g) >= 6:
            cc = g - c; u = np.linalg.svd(cc, full_matrices=False)[2][0]; t_ = cc @ u; w_ = cc @ np.array([-u[1], u[0]])
            if t_.max() - t_.min() >= 1.2 and np.abs(w_).max() <= .35:
                seg = [c + t_.min() * u, c + t_.max() * u]
                sk = ('seed', tuple(np.round(np.ravel(seg)).astype(int)))
                if not any(np.allclose(seg, s_, atol=.3) for s_ in st['seeds']) and sk not in ban:
                    st['seeds'].append([p.tolist() for p in seg]); keys.append(sk); notes.append(f'seed line from unexplained paint {np.round(seg, 1).tolist()}')
    # drawn stripes whose ends run onto bare asphalt -> trim
    for m in grid:
        if m.get('decision') != 'drawn': continue
        s_ = m['status']; key = (m['grid']['part'], m['grid']['k'])
        bare_end = lambda r: len(r) >= 6 and (r[:6] == 0).all()
        if (bare_end(s_) or bare_end(s_[::-1])) and key not in st['trim'] and ('trim', key) not in ban:
            st['trim'].add(key); keys.append(('trim', key)); notes.append(f'trim bare end of stripe {key}')
    # outline edges poorly on paint -> re-measure the outline along whole sides at the lower bar
    if not st.get('refit_edges'):
        weak = [m for m in t['marks'] if m['kind'] in ('edge', 'divider') and (m['status'] >= 0).sum()
                and (m['status'][m['status'] >= 0] >= 1).mean() < .8]
        if weak and ('refit', 0) not in ban:
            st['refit_edges'] = True; keys.append(('refit', 0))
            notes.append(f'refit outline along whole sides at the lower bar ({len(weak)} edges under 80% on paint)')
    # context lines mostly on bare asphalt -> drop
    for m in t['marks']:
        if m['kind'] != 'context': continue
        s_ = m['status']; vis = s_ >= 0
        if vis.sum() and (s_[vis] >= 1).mean() < .4 and m['line'] not in st['drop_ctx'] and ('ctx', m['line']) not in ban:
            st['drop_ctx'].add(m['line']); keys.append(('ctx', m['line'])); notes.append(f'drop context line {m["line"]} (on bare asphalt)')
    st['_keys'] = keys
    return st, notes


def loop(L, td, colour, priors=(), rounds=8, bar=6.0, low=3.5, log=print, refiner=None, extra=None):
    """Trace, grade, fix, repeat. A round whose self-grade F falls below the best so far is undone: the changes
    that led to it are banned and the next proposal is made from the best round instead. `extra`: fixed state for
    every round (RE-061: `known` lines that are never stripes, `snap_only` priors)."""
    state = tr.new_state(bar, low); state['banned'] = set(); hist = []; best = None
    if extra: state.update(extra)
    for r in range(1, rounds + 1):
        state['round'] = r
        t = tr.trace(L, td, colour, state, priors, refiner)
        g = grade(t, L, td, colour, bar)
        nz = sum(1 for m in t['marks'] if m['kind'] in ZONE and drawn(m))
        row = dict(round=r, **{f'{k}_{q}': v for k, d in g.items() for q, v in d.items()}, zone_marks=nz,
                   hidden_stripes=sum(1 for m in t['marks'] if m.get('decision') == 'hidden'),
                   dropped_stripes=sum(1 for m in t['marks'] if m.get('decision') == 'dropped'))
        key = (g['self']['F'], g['all']['F'])
        reverted = best is not None and key[0] < best[0][0] - .002
        if best is None or key > best[0]: best = (key, r, t, g, state)
        if reverted:
            bad = set(state.get('_keys', ()))
            base = dict(best[4], banned=set(best[4].get('banned', ())) | bad | state['banned'])
            row['undone'] = True
            new, notes = diagnose(best[2], L, td, colour, base)
            notes = [f'undo round {r} (self F {g["self"]["F"]:.3f} < best {best[0][0]:.3f}); banned {len(bad)} changes'] + notes
            if len(notes) == 1: row['changes'] = notes; row['_marks'] = t['marks']; hist.append(row); _log(log, r, g, nz, notes); break
        else:
            new, notes = diagnose(t, L, td, colour, state)
        row['changes'] = notes; row['_marks'] = t['marks']; hist.append(row)
        _log(log, r, g, nz, notes)
        if not notes: break
        state = new
    return best[2], best[1], hist


def _log(log, r, g, nz, notes):
    log(f"round {r}: self P {g['self']['precision']:.3f} R {g['self']['recall']:.3f} F {g['self']['F']:.3f} | "
        f"box: zone R {g['zone']['recall']:.3f}, zone+context P {g['all']['precision']:.3f} R {g['all']['recall']:.3f} "
        f"| marks {nz} | changes: {'; '.join(notes) if notes else 'none'}")
