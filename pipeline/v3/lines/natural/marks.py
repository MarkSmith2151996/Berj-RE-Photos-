"""Marks in ground feet: the one list the natural renderer draws and the diagnostic overlay reads.

A mark is a dict:
  id, group, color ('yellow' | 'blue' only: the fixed palette), kind:
    'line'    open polyline `pts`                      (stall lines, dividers, aisle edges, stubs)
    'outline' closed polygon `pts`, optional `painted` (one bool per edge; False edges are limits, never drawn)
    'stripe'  open polyline `pts` inside a zone
    'fill'    filled polygon `pts`                     (arrows)
    'symbol'  wheelchair figure: `center`, `heading_deg` (figure's up direction on the ground), `size_ft`
  width_in (default 4), source: 'paint' (drawn from paint visible in the drone photo), 'aerial' (filled from the
  overhead trace), 'neighbour' (taken from neighbouring lines), 'layout' (RE-054 layout as it is).
"""
import json
from pathlib import Path

import numpy as np

PALETTE_BGR = {'yellow': (95, 190, 228), 'blue': (175, 105, 45)}   # sunlit paint; never sampled from the dusk photo
NEUTRAL_BGR = (218, 218, 218)
WIDTH_IN = 4.


def palette_color(c):
    """Fraser paint is yellow and blue only: anything else (a white trace) becomes yellow."""
    return 'blue' if c == 'blue' else 'yellow'


def from_photo_marks(path, ground):
    """Convert an RE-054/057 marks file (photo px) into ground-foot marks, as drawn (the baseline layout)."""
    src = json.loads(Path(path).read_text())['marks']
    g = ground.to_ground; out = []
    for e in src:
        base = dict(group=e.get('group') or e['id'], color=palette_color(e.get('color')), source='layout',
                    type=e.get('type'), row=e.get('row'))
        if e['kind'] == 'line':
            out.append(dict(base, id=e['id'], kind='line', pts=g(e['ends']).tolist(), index=e.get('index'), side=e.get('side')))
        elif e['kind'] == 'wedge':
            out.append(dict(base, id=e['id'], kind='outline', pts=g(e['outline']).tolist(), zone=e['id']))
            pcs = e.get('pieces') or []
            if isinstance(pcs, str): pcs = []
            k = 0
            for pc in pcs:
                for s in pc.get('stripes', []):
                    out.append(dict(base, id=f"{e['id']}/h{k}", kind='stripe', pts=g(s).tolist(), zone=e['id'])); k += 1
        elif e['kind'] == 'poly':
            out.append(dict(base, id=e['id'], kind='line', pts=g(e['pts']).tolist()))
        elif e['kind'] == 'symbol':
            p = g(e['outline']); c = p.mean(axis=0); size = float(np.ptp(p, axis=0).max()) * 1.4
            out.append(dict(base, id=e['id'], kind='symbol', center=c.tolist(), heading_deg=None, size_ft=max(3., size)))
        else:  # arrows and other filled marks
            out.append(dict(base, id=e['id'], kind='fill', pts=g(e['outline']).tolist()))
    return out


def save(path, marks, ground, note='', line_keep=None):
    Path(path).write_text(json.dumps(dict(frame='ground feet; photo = ground_to_photo @ [x, y, 1]',
                                           ground_to_photo=ground.h.tolist(), note=note, marks=marks,
                                           **({'line_keep': line_keep} if line_keep is not None else {})), indent=1))


def load(path):
    return json.loads(Path(path).read_text())['marks']


def wheelchair(center, heading_deg, size_ft):
    """International symbol of access as stroked parts in ground feet: list of (polyline, width_ft) and (circle c, r).

    The figure faces `heading_deg` (ground degrees, 0 = +x); with no heading it faces +y.
    """
    t = np.radians(90. if heading_deg is None else heading_deg)
    up = np.array([np.cos(t), np.sin(t)]); right = np.array([up[1], -up[0]])
    c = np.asarray(center, float); s = float(size_ft)
    P = lambda x, y: (c + right * (x - .4) * s + up * (y - .5) * s).tolist()
    w = .085 * s
    strokes = [([P(.16, .71), P(.24, .42), P(.56, .42), P(.67, .14), P(.78, .16)], w),   # back, seat, shin, foot
               ([P(.18, .62), P(.44, .62)], w * .9)]                                    # arm
    arc = [P(.33 + .3 * np.cos(a), .3 + .3 * np.sin(a)) for a in np.radians(np.linspace(-210, 30, 24))]
    strokes.append((arc, w * .8))                                                        # wheel, open at the seat
    circles = [(P(.2, .88), .085 * s)]                                                   # head
    return strokes, circles
