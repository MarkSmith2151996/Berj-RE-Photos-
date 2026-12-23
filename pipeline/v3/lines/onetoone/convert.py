"""An older overhead trace, read as a one-to-one trace. Positions are never touched.

``place.read_trace`` wants marks that name their type, marking (``group``) and whether the aerial shows them. Older traces leave
some of that out, use other words for it, or keep repeated stripes as grids. The magnet's own reader (``magnet.io.read_lines``)
already knows those forms, so it does the reading; this only writes its answer in the form ``read_trace`` expects.
"""
from ..droneagent.compare import marks as expand
from ..magnet.io import read_lines

NEEDS = 'id', 'type', 'group', 'ground_ft', 'visibility'
SHOWN = 'visible', 'observed', 'partial', 'clear', 'exposed', 'faint'       # any other word: drawn, but not seen on the aerial


def one_to_one(doc):
    """(trace document, None) when every mark already has the form, else (converted document, what was done)."""
    rows = doc.get('marks')
    if 'lines' not in doc and rows and all(k in m for m in rows for k in NEEDS) and not any(m['visibility'] in SHOWN[1:] for m in rows):
        return doc, None
    if 'lines' not in doc and not rows:
        raise ValueError('The aerial trace has neither "marks" nor "lines"')
    rows = expand(doc) if 'lines' in doc else rows
    lines = read_lines(doc, 'aerial')
    out, unsaid = [], 0
    for row, m in zip(rows, lines, strict=True):
        said = row.get('visibility') or row.get('aerial_visibility')
        unsaid += said is None
        if m.kind == 'arrow' and len(m.pts) != 5:
            raise ValueError(f'Arrow {m.id} of the aerial trace is not drawn as tail, tip, head corner, tip, head corner')
        color = row.get('color')
        out.append(dict(id=m.id, type=m.kind, group=m.group, ground_ft=m.pts.tolist(), color=None if color == 'unknown' else color,
                        visibility='visible' if said is None or said in SHOWN else 'hidden', old_layout=bool(row.get('old_layout'))))
    note = dict(marks=len(out), visibility_not_recorded_taken_as_visible=unsaid, positions='unchanged',
                aerial_pixel='recorded' if doc.get('feet_per_pixel') else 'not recorded: no line may turn or flex onto its paint')
    return dict({k: v for k, v in doc.items() if k not in ('marks', 'lines', 'grids', 'zones')}, marks=out), note
