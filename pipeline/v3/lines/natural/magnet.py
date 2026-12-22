"""Magnet overlay -> natural renderer marks (RE-087).

`python -m pipeline.v3.lines.natural magnet --result RESULT --camera CAMERA --photo PHOTO --out MARKS
    [--drone D --aerial A --coarse-aerial C --retraces R] [--colour-ledger LEDGER]`

The magnet's `result.json` is the one source of truth for where paint goes. Its marks are open polylines in ground
feet with no colour; this module:

1. finds each mark's inherited colour, row and zone from the magnet's own inputs, through the mark's `sources`
   (first aerial source with a record, else the first drone or retrace source) -- `source_index`, `inherited`;
2. measures colour on the photo with RE-067's line labeller and RE-084's one-colour-per-row rule (rule B,
   `anchored.finish.row_colours`) on the marks' `photo_px`, with a palette measured from the photo -- `colour_marks`;
3. converts every mark to a ground-foot renderer mark at its overlay geometry, so lines keep the overlay's lengths --
   `from_magnet`.

Nothing here names a site; every threshold comes from the labeller, rule B or the renderer.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import marks as mk

GLYPHS = ('arrow', 'symbol', 'other')
TYPES = {'stall_line': 'stall', 'divider': 'divider', 'zone_edge': 'zone_edge', 'stripe': 'stripe'}


def _records(doc, expand_grids=True):
    if doc is None:
        return []
    if 'lines' in doc:
        from ..droneagent.compare import marks as expand
        return expand(doc) if expand_grids else doc['lines']
    return doc['marks']


def source_index(drone=None, aerial=None, coarse=None, retraces=None):
    """{(layer, id): {color, row, zone}} for every input stroke, keyed as the magnet's `sources` name them
    (`magnet.io`: coarse ids get 'coarse/', retraces 'retrace/'; drone grids are expanded to their strokes)."""
    out = {}

    def add(layer, rows, prefix=''):
        for r in rows:
            out.setdefault((layer, prefix+str(r['id'])), dict(color=r.get('color'), row=r.get('row'), zone=r.get('zone')))

    add('aerial', _records(aerial))
    add('aerial', _records(coarse), 'coarse/')
    add('drone', _records(drone))
    add('drone', _records(retraces), 'retrace/')
    return out


def inherited(mark, index):
    """The inherited record of one result mark: its first aerial source with a record, else its first drone source
    with one; colour None (and no row or zone) when no source has a record."""
    for layer in ('aerial', 'drone'):
        for src in mark['sources']:
            if src['layer'] == layer and (layer, src['id']) in index:
                return dict(index[(layer, src['id'])], source=f"{layer}:{src['id']}")
    return dict(color=None, row=None, zone=None, source=None)


def colour_doc(result, index, line_keep=False):
    """A replay-schema document in photo pixels for `replay.colour.label` / `anchored.finish.row_colours`: one line per
    result mark (its `photo_px`, kind, inherited colour, row and zone) and one zone record per zone; no grids."""
    lines, zones = [], {}
    for m in result['marks']:
        rec = inherited(m, index)
        if line_keep:
            rec['color'] = m.get('color') or rec['color']
            if m['kind'] in ('stripe', 'zone_edge') and rec['zone'] is None:
                rec['zone'] = m.get('group')
        line = dict(id=m['id'], kind=m['kind'], points=m['photo_px'], color=rec['color'], group=m['group'])
        if rec['row']:
            line['row'] = rec['row']
        if rec['zone']:
            line['zone'] = rec['zone']
            zones.setdefault(rec['zone'], Counter())[rec['color']] += 1
        lines.append(line)
    return dict(lines=lines, zones=[dict(id=z, color=c.most_common(1)[0][0]) for z, c in zones.items()], grids=[])


def measured_palette(meas, rows, renderable=tuple(mk.PALETTE_BGR)):
    """The paint colours the photo shows, measured rather than typed in.

    `meas` is the line labeller's ledger (`replay.colour.label`), `rows` rule B's row ledger. A chromatic colour is
    in the palette when the labeller learned a pole for it from the photo (at least two strokes in its tail) and at
    least one row or stroke measures it. White is in the palette only when no chromatic colour is: a neutral reading
    is paint the photo shows without a measurable colour, so where the photo shows chromatic paint it is mapped to the
    nearest measured pole (`anchored.finish.snap`), and where it shows none, white is the only paint there is.
    Colours the renderer cannot draw are left out and reported by the caller."""
    poles = [c for c in meas['clusters_delta_ab'] if c != 'white']
    seen = Counter(r['measured'] for r in rows.values())
    for key in ('lines', 'zones'):
        seen.update(r['measured_color'] for r in meas[key].values())
    palette = [c for c in poles if seen[c] > 0]
    if not palette:
        palette = ['white']
    return [c for c in palette if c in renderable] or palette


def measured_neutral(rows, palette):
    """Which palette colour a neutral (unmeasurably coloured) reading belongs to, measured rather than typed in.

    `rows` is rule B's row ledger measured without a palette. Faded or washed-out paint takes the colour that the
    photo's clearly measured stall rows show: the chromatic palette colour holding most of the samples of rows measured
    chromatic on their best-visible stall lines, when it holds more than half of them. Otherwise None, and a neutral
    reading goes to the nearest measured pole (`anchored.finish.snap`)."""
    votes = Counter()
    for r in rows.values():
        if r['measured'] in palette and r['measured'] != 'white' and r['why'].startswith('measured on'):
            votes[r['measured']] += r.get('samples') or 0
    if not votes:
        return None
    colour, n = votes.most_common(1)[0]
    return colour if n > sum(votes.values())/2 else None


def part_colours(result, meas, rule_b, palette, near_ft=6.):
    """A stripe or glyph whose own reading is neutral takes the colour of the clearly measured paint around it.

    Hatch stripes, arrows and symbols are parts of the marking they sit in, so a washed-out one (the labeller reads it
    neutral) takes the length-weighted majority colour of the strokes within `near_ft` that the labeller measured in
    a chromatic palette colour, when there are any. Lines and traced line pieces keep rule B's colour. Returns {mark id: (colour, why)}."""
    from shapely.geometry import LineString, Point

    lines = meas.get('lines', {})
    outside = rule_b.get('outside_rows', {})
    clear = []
    for m in result['marks']:
        c = lines.get(m['id'], {}).get('measured_color')
        if c in palette and c != 'white':
            p = np.asarray(m['ground_ft'], float)
            clear.append((m['id'], c, LineString(p) if len(p) > 1 else Point(p[0])))
    out = {}
    for m in result['marks']:
        if m['kind'] not in ('stripe', 'arrow', 'symbol') or outside.get(m['id'], {}).get('before') != 'white':
            continue
        p = np.asarray(m['ground_ft'], float)
        g = LineString(p) if len(p) > 1 else Point(p[0])
        votes = Counter()
        for i, c, h in clear:
            if i != m['id'] and g.distance(h) <= near_ft:
                votes[c] += max(h.length, .1)
        if votes:
            c, w = votes.most_common(1)[0]
            if w > sum(votes.values())/2:
                out[m['id']] = (c, f'neutral {m["kind"]}; takes the measured {c} paint within {near_ft:g} ft '
                                   f'({", ".join(f"{k} {v:.1f} ft" for k, v in votes.items())})')
    return out


def zone_colour_overrides(doc, meas, palette):
    """Prefer a well-supported measured zone colour over a conflicting low-support stroke reading.

    A short stroke can sample an occluder or a nearby marking while the zone as a whole has strong paint evidence.
    This rule is restricted to marks with an explicit zone and only fires when the zone has more samples than the
    individual mark; zones without a measured palette colour and marks whose own evidence is at least as strong keep
    their measured result.
    """
    lines, zones = meas.get('lines', {}), meas.get('zones', {})
    out = {}
    for line in doc.get('lines', []):
        zone_id = line.get('zone')
        if not zone_id:
            continue
        own = lines.get(line['id'], {})
        zone = zones.get(zone_id, {})
        own_colour, zone_colour = own.get('measured_color'), zone.get('measured_color')
        own_samples, zone_samples = own.get('samples', 0), zone.get('samples', 0)
        if (own_colour in palette and zone_colour in palette and own_colour != zone_colour
                and zone_samples > own_samples):
            out[line['id']] = (zone_colour,
                               f'conflicting stroke reading ({own_colour}, {own_samples} samples) yields to '
                               f'measured zone {zone_id} ({zone_colour}, {zone_samples} samples)')
    return out


def colour_marks(image, result, index, settings=None, line_keep=False, neutral_paint=False):
    """Colour per mark from the photo: RE-067's line labeller, then RE-084's rule B (one colour per row from its
    best-visible paint; a row with no clear paint keeps its inherited majority, i.e. the aerial's where the drone
    shows none), with the measured palette. Returns ({mark id: colour}, ledger)."""
    from ..anchored.finish import Settings, row_colours
    from ..replay.colour import label

    s = settings or Settings()
    doc = colour_doc(result, index, line_keep)
    _, meas = label(image, doc)
    _, first = row_colours(image, doc, s)
    palette = measured_palette(meas, first['rows'], tuple(mk.PALETTE_BGR)+('white',) if neutral_paint else tuple(mk.PALETTE_BGR))
    neutral = measured_neutral(first['rows'], palette)
    labelled, ledger = row_colours(image, doc, s, palette=tuple(palette), neutral_as=neutral)
    colours = {l['id']: l['color'] for l in labelled['lines']}
    parts = part_colours(result, meas, ledger, palette)
    part_changes = {}
    for i, (c, why) in parts.items():
        if colours.get(i) != c:
            part_changes[i] = dict(rule_b=colours.get(i), colour=c, why=why)
            colours[i] = c
    zone_overrides = zone_colour_overrides(doc, meas, palette)
    zone_changes = {}
    for i, (c, why) in zone_overrides.items():
        if colours.get(i) != c:
            zone_changes[i] = dict(before=colours.get(i), colour=c, why=why)
            colours[i] = c
    if line_keep:
        # Every explicit marking gets one reading. Count paint evidence, not trace labels.
        by_zone = {}
        for line in doc['lines']:
            if line.get('zone') and line['kind'] in ('stripe', 'zone_edge'):
                by_zone.setdefault(line['zone'], []).append(line['id'])
        for zone, ids in by_zone.items():
            votes = Counter()
            for i in ids:
                entry = meas['lines'].get(i, {})
                c = entry.get('measured_color')
                if c in palette:
                    votes[c] += entry.get('samples', 0)
            if not votes or sum(votes.values()) == 0:
                votes = Counter(colours.get(i) for i in ids if colours.get(i) in palette)
            if not votes:
                continue
            c = votes.most_common(1)[0][0]
            for i in ids:
                if colours.get(i) != c:
                    zone_changes[i] = dict(before=colours.get(i), colour=c, why=f'one measured colour for marking {zone}')
                    colours[i] = c
    rows = {}
    for l in doc['lines']:
        if l.get('row') in ledger['rows']:
            rows.setdefault(l['row'], dict(before=Counter(), marks=[]))
            rows[l['row']]['before'][l.get('color')] += 1
            rows[l['row']]['marks'].append(l['id'])
    table = []
    for rid, r in ledger['rows'].items():
        before = dict(rows.get(rid, {}).get('before', {}))
        table.append(dict(row=rid, before=before, measured=r['measured'], colour=r['colour'], why=r['why'],
                          changed=set(before) != {r['colour']}, votes=r['votes'], samples=r['samples'],
                          marks=rows.get(rid, {}).get('marks', [])))
    unresolved = sorted({c for c in colours.values() if c not in palette and not (neutral_paint and c == 'white')})
    return colours, dict(palette=palette, palette_rule=measured_palette.__doc__.split('\n\n')[1].strip(),
                         neutral_as=neutral, neutral_rule=measured_neutral.__doc__.split('\n\n')[1].strip(),
                         parts=part_changes, part_rule=part_colours.__doc__.split('\n\n')[1].strip(),
                         zone_overrides=zone_changes,
                         zone_override_rule=zone_colour_overrides.__doc__.split('\n\n')[1].strip(),
                         clusters_delta_ab=meas['clusters_delta_ab'], neutral_band_b=meas['neutral_band_b'],
                         rows=table, outside_rows=ledger['outside_rows'], rule_b=ledger, unresolved=unresolved,
                         inherited={m['id']: inherited(m, index) for m in result['marks']})


def _closed(pts, tol=1e-6):
    p = np.asarray(pts, float)
    return len(p) >= 4 and float(np.linalg.norm(p[0]-p[-1])) <= tol


def from_magnet(result, colours, index=None, width_in=mk.WIDTH_IN, neutral_paint=False):
    """Renderer marks (ground feet) from a magnet `result.json`, one per overlay mark, at the overlay's own geometry.

    stall lines, dividers and zone edges -> 'line'; stripes -> 'stripe'; a closed arrow -> 'fill'; any other glyph
    (open arrows, traced symbols, other strokes) -> 'line' along its traced stroke. Colours come from `colours`
    ({mark id: colour}) and must be renderer colours. `source` is 'paint' where the drone saw the mark (tags 'both' and
    'drone-only') and 'aerial' for aerial-only fill."""
    out = []
    for m in result['marks']:
        colour = colours.get(m['id'])
        if colour not in mk.PALETTE_BGR and not (neutral_paint and colour == 'white'):
            raise ValueError(f"{m['id']}: colour {colour!r} is not a renderer colour {tuple(mk.PALETTE_BGR)}")
        kind = m['kind']
        drawn = 'stripe' if kind == 'stripe' else 'fill' if kind == 'arrow' and _closed(m['ground_ft']) else 'line'
        rec = inherited(m, index) if index is not None else {}
        e = dict(id=m['id'], kind=drawn, type=TYPES.get(kind, kind), color=colour, group=m['group'],
                 source='aerial' if m['tag'] == 'aerial-only' else 'paint', tag=m['tag'], width_in=width_in,
                 pts=[list(map(float, p)) for p in m['ground_ft']], sources=[s['id'] for s in m['sources']])
        for k in ('row', 'zone'):
            if rec.get(k):
                e[k] = rec[k]
        out.append(e)
    return out


def length_ft(pts):
    p = np.asarray(pts, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def main(argv=None):
    p = argparse.ArgumentParser(prog='natural magnet', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--result', type=Path, required=True, help="the magnet's result.json")
    p.add_argument('--camera', type=Path, required=True, help="the magnet's camera (ground_to_photo)")
    p.add_argument('--photo', type=Path, required=True, help='photo in the magnet frame, for colour')
    for name in ('drone', 'aerial', 'coarse-aerial', 'retraces'):
        p.add_argument('--'+name, type=Path, help=f"the magnet's --{name} input (inherited colour, row and zone)")
    p.add_argument('--line-keep', action='store_true', help='Read or prepare shared ground decision and use marking consensus')
    p.add_argument('--neutral-paint', action='store_true', help='Permit a measured achromatic palette independently of ground policy')
    for name in ('lot', 'map', 'objects', 'wires', 'hard', 'supplement'):
        p.add_argument('--'+name, type=Path, help='Optional line-keep inputs; --lot required for a legacy placement')
    p.add_argument('--out', type=Path, required=True, help='marks JSON')
    p.add_argument('--colour-ledger', type=Path, help='colour ledger JSON (default: next to --out)')
    a = p.parse_args(argv)
    import cv2 as cv
    from .ground import Ground

    read = lambda path: json.loads(path.read_text()) if path else None
    result, ground = read(a.result), Ground.load(a.camera)
    shift = max((float(np.abs(ground.to_photo(np.asarray(m['ground_ft']))-np.asarray(m['photo_px'])).max())
                 for m in result['marks']), default=0.)
    if shift > .5:
        raise SystemExit(f'--camera is not the magnet camera: photo_px differ by {shift:.2f} px')
    index = source_index(read(a.drone), read(a.aerial), read(a.coarse_aerial), read(a.retraces))
    image = cv.imread(str(a.photo))
    if image is None:
        raise SystemExit(f'Photo not readable: {a.photo}')
    decision = None
    if a.line_keep and ('line_keep' not in result or a.lot):
        from ..line_keep import GroundDecision, refine
        from ..magnet.io import read_lines
        from .render import read_map, read_mask
        if not a.lot:
            p.error('--line-keep needs --lot when the result has no ground receipt')
        decision = GroundDecision(image, ground, read_mask(a.lot), read_map(a.map) if a.map else None,
                                  *(read_mask(k) if k else None for k in (a.objects, a.wires, a.hard)))
        if 'line_keep' not in result:
            more = read(a.supplement)['marks'] if a.supplement else []
            if a.drone:
                more += [dict(id=m.id, kind=m.kind, group=m.group, tag='drone-only', ground_ft=m.pts.tolist(),
                              sources=[dict(id=m.id, layer='drone', source='drone')]) for m in read_lines(read(a.drone), 'drone')]
            result = refine(result, decision, more)
        from ..line_keep import cut_report, settle_corners
        updated, cuts = settle_corners(result['marks'], decision)
        keep = result['line_keep']
        result = dict(result, marks=updated, line_keep=dict(keep, placement=cut_report(keep['placement']['cuts']+cuts)))
    colours, ledger = colour_marks(image, result, index, line_keep=a.line_keep, neutral_paint=a.neutral_paint or a.line_keep)
    if ledger['unresolved']:
        raise SystemExit(f"colours outside the renderer palette: {ledger['unresolved']}")
    out = from_magnet(result, colours, index, neutral_paint=a.neutral_paint or a.line_keep)
    if a.line_keep:
        from ..line_keep import clean_symbols
        out, ledger['symbol_measurements'] = clean_symbols(out, image, ground)
    mk.save(a.out, out, ground, note=f'RE-087 magnet overlay {a.result}; colour from {a.photo} (rule B, measured palette)',
            line_keep=result.get('line_keep') if a.line_keep else None)
    ledger_path = a.colour_ledger or a.out.with_name(a.out.stem+'_colour.json')
    ledger_path.write_text(json.dumps(ledger, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    print(len(out), 'marks ->', a.out, '| palette', ledger['palette'], '| colours', dict(Counter(colours.values())))


if __name__ == '__main__':
    main()
