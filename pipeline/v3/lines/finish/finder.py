"""Guided line finder: every expected line is looked for in the photo and measured on its own.

The row pattern from the overhead trace is only a search guide. For each stall line it says
roughly where to look; the photo then sets the line's position, angle, two ends and colour
wherever the ground is in view. A line the photo cannot see takes its position from the lines
found next to it, and its length from their visible length when they are short or faded (a
hidden line in a worn row is assumed worn too), otherwise from the overhead. A line in clear
view with no paint at all is dropped: the photo is trusted where it sees the ground.
"""
import numpy as np

from ..loop import rules
from ..loop.site import tf
from . import marks as mk
from .evidence import FAINT, FOUND, colour_of, measure, scales

SEARCH = .45          # sideways search for a stall line, in stall widths either way (never reaches the neighbour)
NEAR = .22            # second look, once the row's own offset is known
SHORT = .88           # a row whose visible lines are shorter than this share of the overhead length is "short or faded"


def _fit_trend(idx, val, wt):
    """Offset as a straight line over the lattice index (weighted, with outliers set aside); a few lines give a constant."""
    idx = np.asarray(idx, float); val = np.asarray(val, float); wt = np.asarray(wt, float)
    if not len(idx): return lambda i: np.zeros_like(np.asarray(i, float)), 0
    med = float(np.average(val, weights=wt)) if len(idx) < 3 else float(np.median(val))
    if len(idx) < 5: return (lambda i: np.full_like(np.asarray(i, float), med)), len(idx)
    keep = np.ones(len(idx), bool); coef = np.array([0., med])
    for _ in range(3):
        if keep.sum() < 4: break
        coef = np.polyfit(idx[keep], val[keep], 1, w=wt[keep])
        res = val - np.polyval(coef, idx); s = max(.15, float(np.median(np.abs(res[keep]))) * 1.4826)
        keep = np.abs(res) < 3 * s
    return (lambda i, c=coef: np.polyval(c, np.asarray(i, float))), int(keep.sum())


def measure_mark(sc, m, hm, *, reach_ft, ext_ft, want=None, tilt_deg=3., gap_ft=2.5, follow=(False, False), cap_ft=None):
    """Run the line measure for one line mark (its expected ends come from `uv`/`ft` through `hm`).

    `follow`: for each end, keep looking further while the paint still runs at the edge of the search (up to `cap_ft`
    past the expected end), so a line longer than the row pattern says is read to its real end."""
    ft = m['uv'] if m.get('uv') is not None else m['ft']
    al, ac = scales(hm, ft[0], ft[1]); ext = list(ext_ft)
    kw = dict(along=al, across=ac, reach_ft=reach_ft, want=want, tilt_deg=tilt_deg, gap_ft=gap_ft)
    r = measure(sc.ev, m['ends'][0], m['ends'][1], ext_ft=tuple(ext), **kw)
    for _ in range(3):
        more = [follow[k] and r.get(('at_limit_start', 'at_limit_end')[k]) and ext[k] < (cap_ft or 0) for k in (0, 1)]
        if r['status'] not in ('found', 'faint') or not any(more): break
        ext = [min(cap_ft, 2 * ext[k] + 2) if more[k] else ext[k] for k in (0, 1)]
        r = measure(sc.ev, m['ends'][0], m['ends'][1], ext_ft=tuple(ext), **kw)
    r['along'], r['across'] = al, ac
    return r


def find_row(sc, g, lines, divider):
    """Measure one row. `lines` are its half-line marks (divider end first), `divider` its divider mark or None."""
    state = sc.state; m = state.model['rows'][g]; hm = mk.row_matrix(state, g); inv = np.linalg.inv(hm)
    pitch = m['pitch']; double = m['kind'] == 'double'
    report = dict(lines=len(lines), found=0, faint=0, hidden=0, dropped=0, photo=0, neighbours=0, aerial=0)
    res = {}
    for ln in lines:
        depth = abs(ln['uv'][1][1] - ln['uv'][0][1])
        ext = (1. if double else min(6., .4 * depth), min(8., .5 * depth))
        ln['_ext'] = ext; ln['_expected'] = np.array(ln['ends'], float)
        ln['_follow'] = dict(follow=(not double, True), cap_ft=1.2 * depth)
        res[ln['id']] = measure_mark(sc, ln, hm, reach_ft=SEARCH * pitch, ext_ft=ext, **ln['_follow'])
    # how far one foot along the row moves a line sideways in the photo, per line
    def side_px(ln):
        uv = np.array(ln['uv'], float); a, b = tf(hm, uv); c = tf(hm, uv.mean(axis=0)[None] + [[1., 0.]])[0]
        d = (b - a) / max(np.linalg.norm(b - a), 1e-9); return float((c - (a + b) / 2) @ [-d[1], d[0]])
    for ln in lines: ln['_side'] = side_px(ln)
    sure = [ln for ln in lines if res[ln['id']]['status'] == 'found' and abs(ln['_side']) > .2 and
            (res[ln['id']].get('rival') is None or res[ln['id']]['rival'] < .7 * res[ln['id']]['z'])]
    du = lambda ln: float(np.mean(res[ln['id']]['offset_px'])) / ln['_side']
    trend, used = _fit_trend([ln['index'] for ln in sure], [du(ln) for ln in sure], [min(res[ln['id']]['z'], 30.) for ln in sure])
    report['trend_lines'] = used
    report['nudge_ft'] = round(float(trend(np.mean([ln['index'] for ln in lines]))), 2) if used else 0.
    # second look for lines that are off the row's own offset or were not found: near where the row says, narrow search
    for ln in lines:
        r = res[ln['id']]; want = float(trend(ln['index'])) * ln['_side'] if used else 0.
        off = float(np.mean(r['offset_px']))
        if used and (r['status'] != 'found' or abs(off - want) > NEAR * pitch * abs(ln['_side'])):
            r2 = measure_mark(sc, ln, hm, reach_ft=SEARCH * pitch, ext_ft=ln['_ext'], want=want, **ln['_follow'])
            near = abs(float(np.mean(r2['offset_px'])) - want) <= NEAR * pitch * abs(ln['_side']) + 2
            if r2['status'] in ('found', 'faint') and near:
                res[ln['id']] = r2
            elif r['status'] in ('found', 'faint') and not near and abs(off - want) > NEAR * pitch * abs(ln['_side']) + 2:
                # paint was found, but a good part of a stall away from where this row's other lines put it: not this line
                res[ln['id']] = dict(r2, status='none' if r2['clear'] >= .4 else 'hidden', z=r2['z'], stray=True)
    # ---- ends in the row frame: v runs from the divider (0) outwards -------------
    sign = lambda ln: 1. if ln['side'] == 'a' else -1.
    def to_v(ln, p):
        return float((tf(inv, [p])[0][1] - ln['uv'][0][1]) * sign(ln))
    full, part = {}, {}
    for ln in lines:
        r = res[ln['id']]
        if r['status'] not in ('found', 'faint'): continue
        v0, v1 = sorted((to_v(ln, r['ends'][0]), to_v(ln, r['ends'][1])))
        r['v'] = [v0, v1]
        if not r['hidden_end'] and not r['hidden_start']: full[ln['id']] = r
        else: part[ln['id']] = r
    depth_of = lambda ln: abs(ln['uv'][1][1] - ln['uv'][0][1])
    for side in ('a', 'b'):
        mine = [ln for ln in lines if ln['side'] == side]
        if not mine: continue
        seen = [ln for ln in mine if ln['id'] in full]
        ratio = float(np.median([res[ln['id']]['v'][1] / max(depth_of(ln), 1.) for ln in seen])) if seen else None
        short = ratio is not None and ratio < SHORT and len(seen) >= 2
        report[f'side_{side}'] = dict(measured=len(seen), visible_length_share=None if ratio is None else round(ratio, 2), short_or_faded=bool(short))
        def neighbours(ln, what, k=4):
            near = sorted(seen, key=lambda o: abs(o['index'] - ln['index']))[:k]
            near = [o for o in near if abs(o['index'] - ln['index']) <= 8]
            return float(np.median([res[o['id']]['v'][what] for o in near])) if near else None
        for ln in mine:
            r = res[ln['id']]; dep = depth_of(ln); i = ln['index']
            base_uv = np.array(ln['uv'], float)
            shift = float(trend(i)) if used else 0.
            k = (base_uv[1][0] - base_uv[0][0]) / (base_uv[1][1] - base_uv[0][1]) if abs(base_uv[1][1] - base_uv[0][1]) > 1e-6 else 0.
            at = lambda v: tf(hm, [[base_uv[0][0] + shift + k * (sign(ln) * v), base_uv[0][1] + sign(ln) * v]])[0]
            ln['measure'] = dict(status=r['status'], z=r['z'], clear=round(r['clear'], 2), colour=r.get('colour'))
            if r['status'] in ('found', 'faint'):
                e = np.array(r['ends'], float); v0, v1 = r['v']
                first_is_inner = to_v(ln, e[0]) <= to_v(ln, e[1])
                inner, outer = (e[0], e[1]) if first_is_inner else (e[1], e[0])
                hid_in, hid_out = (r['hidden_start'], r['hidden_end']) if first_is_inner else (r['hidden_end'], r['hidden_start'])
                ev_in = ev_out = 'photo'
                line_pt = lambda v: inner + (outer - inner) * ((v - v0) / max(v1 - v0, 1e-6))     # along the found line
                if hid_out:      # the far end is out of view: neighbours when the row is short or faded, else the overhead
                    nb = neighbours(ln, 1)
                    target = nb if (short and nb is not None) else dep
                    if target > v1 + .3: outer = line_pt(target); ev_out = 'neighbours' if (short and nb is not None) else 'aerial'
                if hid_in or (double and v0 > 1.):
                    nb = neighbours(ln, 0)
                    target = 0. if (double or nb is None) else nb
                    if hid_in and target < v0 - .3: inner = line_pt(target); ev_in = 'aerial' if double or nb is None else 'neighbours'
                ln['ends'] = np.array([inner, outer]); ln['evidence'] = 'photo'; ln['end_evidence'] = [ev_in, ev_out]
                ln['visible'] = True; report['found' if r['status'] == 'found' else 'faint'] += 1; report['photo'] += 1
                if r['status'] == 'faint': ln['faded'] = True
                col = colour_of(r.get('colour'), None)
                if col: ln['color_measured'] = col
            elif r['status'] == 'none' and r['clear'] >= .4:
                ln['dropped'] = 'clear view, no paint'; ln['visible'] = True; ln['evidence'] = 'photo'; report['dropped'] += 1
            else:
                nb1 = neighbours(ln, 1); nb0 = neighbours(ln, 0)
                use_nb = short and nb1 is not None
                v1 = nb1 if use_nb else dep
                v0 = 0. if (double or nb0 is None or not short) else nb0
                ln['ends'] = np.array([at(v0), at(v1)]); ln['visible'] = False
                ln['evidence'] = 'neighbours' if (use_nb or used) else 'aerial'
                ln['end_evidence'] = ['neighbours' if use_nb else 'aerial'] * 2
                if use_nb: ln['faded'] = True
                report['hidden'] += 1; report[ln['evidence']] += 1
    # ---- divider ------------------------------------------------------------
    if divider is not None:
        divider['_expected'] = np.array(divider['ends'], float)
        if used:      # carry the row's own offset first
            uv = np.array(divider['uv'], float); uv[:, 0] += [float(trend(rules.span(m)[0])), float(trend(rules.span(m)[1]))]
            divider['ends'] = tf(hm, uv)
        r = measure_mark(sc, divider, hm, reach_ft=3., ext_ft=(8., 8.), tilt_deg=2., gap_ft=pitch * 1.2)
        divider['measure'] = dict(status=r['status'], z=r['z'], clear=round(r['clear'], 2), colour=r.get('colour'))
        if r['status'] in ('found', 'faint'):
            e = np.array(r['ends'], float); exp = np.array(r.get('expected', divider['ends']), float)
            # ends in view come from the paint; an end out of view keeps the overhead position along the found line
            d = (e[1] - e[0]) / max(np.linalg.norm(e[1] - e[0]), 1e-9); along = lambda p: float((p - e[0]) @ d)
            a = e[0] if not r['hidden_start'] else e[0] + d * min(along(exp[0]), 0.)
            b = e[1] if not r['hidden_end'] else e[0] + d * max(along(exp[1]), along(e[1]))
            divider['ends'] = np.array([a, b]); divider['evidence'] = 'photo'; divider['visible'] = True
            divider['end_evidence'] = ['aerial' if r['hidden_start'] else 'photo', 'aerial' if r['hidden_end'] else 'photo']
            col = colour_of(r.get('colour'), None)
            if col: divider['color_measured'] = col
            # stall lines meet the divider: an inner end within reach of it sits exactly on it
            for ln in lines:
                if ln.get('dropped'): continue
                p, q = np.array(ln['ends'], float); dl = q - p; den = dl[0] * d[1] - dl[1] * d[0]
                if abs(den) < 1e-6: continue
                s = ((a[0] - p[0]) * d[1] - (a[1] - p[1]) * d[0]) / den
                if abs(s) * np.linalg.norm(dl) <= 1.6 * res[ln['id']].get('along', 8.) + 3:
                    ln['ends'] = np.array([p + s * dl, q])
        elif r['status'] == 'none' and r['clear'] >= .5:
            divider['dropped'] = 'clear view, no paint'; divider['evidence'] = 'photo'; divider['visible'] = True
        else:
            divider['visible'] = False; divider['evidence'] = 'neighbours' if used else 'aerial'
            inner = np.array([ln['ends'][0] for ln in lines if not ln.get('dropped')])
            if len(inner) >= 2:       # through the inner ends of its own stall lines
                c = inner.mean(axis=0); ax = np.linalg.svd(inner - c)[2][0]; t = (inner - c) @ ax
                divider['ends'] = np.array([c + ax * t.min(), c + ax * t.max()])
    # the row's own correction, for anything attached to it (wedge corners on the divider or a rail)
    sc.row_trend[g] = (trend, used)
    old = np.array([ln['_expected'].mean(axis=0) for ln in lines if not ln.get('dropped') and ln.get('visible')])
    new = np.array([np.asarray(ln['ends']).mean(axis=0) for ln in lines if not ln.get('dropped') and ln.get('visible')])
    if len(old): sc.moved += [(o, n - o) for o, n in zip(old, new)]
    lens = []
    for ln in lines:
        if ln.get('dropped'): continue
        a, b = tf(inv, ln['ends']); ln['length_ft'] = round(float(np.linalg.norm(b - a)), 2)
        ln['row_length_ft'] = round(float(abs(ln['uv'][1][1] - ln['uv'][0][1]) * np.hypot(1., (ln['uv'][1][0] - ln['uv'][0][0]) / max(abs(ln['uv'][1][1] - ln['uv'][0][1]), 1e-6))), 2)
        lens.append(abs(ln['length_ft'] - ln['row_length_ft']) > .75)
    report['lengths_differ_from_row'] = int(sum(lens))
    return report


def find_rows(sc):
    """Every row of the layout; returns the per-row report."""
    out = {}
    by_row = {}
    for m in sc.marks:
        if m['kind'] == 'line' and m.get('row') and m.get('uv') is not None:
            by_row.setdefault(m['row'], []).append(m)
    for g, ms in by_row.items():
        lines = [m for m in ms if m['type'] != 'divider']; div = next((m for m in ms if m['type'] == 'divider'), None)
        out[g] = find_row(sc, g, lines, div)
        sc.log(f"row {g}: {out[g]['found']} found, {out[g]['faint']} faint, {out[g]['hidden']} out of view, {out[g]['dropped']} dropped "
               f"(clear view, no paint); row offset {out[g]['nudge_ft']:+.1f} ft from {out[g]['trend_lines']} lines; "
               f"{out[g]['lengths_differ_from_row']} lengths differ from the row's old shared length")
    return out
