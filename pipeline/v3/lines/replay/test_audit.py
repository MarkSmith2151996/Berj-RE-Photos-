import copy
import math

import numpy as np
import pytest

from .audit import audit, loop_to_replay


def marks():
    def line(id_, a, b, kind='stall_line', color='yellow'):
        return dict(id=id_, points=[a,b], kind=kind, row='row', color=color)

    lines = [line(f'stall{i}', [x,0], [x,55]) for i,x in enumerate(range(0,161,20))]
    lines.extend([
        line('divider', [-5,0], [168,0], 'divider'),
        line('half-slot', [70,0], [70,55]),
        line('duplicate', [102,0], [102,55]),
        line('clip', [140,0], [140,41], color='white'),
        line('old-1', [10,10], [48,23], 'other'),
        line('old-2', [10,28], [48,41], 'other'),
        line('short-symbol', [12,22], [13,24], 'other'),
    ])
    zones=[dict(id='painted', kind='wedge', polygon=[[119,10],[145,10],[145,30],[119,30]],
                holes=[[[136,12],[143,12],[143,28],[136,28]]]),
           dict(id='along-edge', kind='wedge', polygon=[[0,5],[19,5],[19,43],[0,43]])]
    return dict(lines=lines, zones=zones, grids=[])


@pytest.mark.parametrize('angle,scale', [(0,1), (33.,3.8), (157.,.6)])
def test_recovers_pitch_and_flags_alternate_layout_without_editing(angle, scale):
    g=marks()
    rad=math.radians(angle)
    mat=scale*np.array([[math.cos(rad),-math.sin(rad)],[math.sin(rad),math.cos(rad)]])
    move=lambda p:(np.asarray(p) @ mat.T + [71,240]).tolist()
    for l in g['lines']:
        l['points']=move(l['points'])
    for z in g['zones']:
        z['polygon']=move(z['polygon'])
        z['holes']=[move(p) for p in z.get('holes',[])]
    snapshot=copy.deepcopy(g)
    a=audit(g); records={r['id']:r for r in a['lines']}
    assert g==snapshot
    assert a['rows']['row']['pitch_px']==pytest.approx(20*scale,rel=.02)
    assert 'spacing' in records['half-slot']['flags']
    assert 'near_duplicate' in records['duplicate']['flags']
    assert {'ends','white','row_color'}<=set(records['clip']['flags'])
    assert 'striped_zone' in records['stall6']['flags']
    assert 'striped_zone' not in records['stall0']['flags']
    assert 'angle' in records['old-1']['flags']
    assert records['old-1']['angle_family_peers']==['old-2']
    assert 'short-symbol' not in records


def test_loop_adapter_keeps_native_frame_and_sparse_rows_do_not_invent_grid():
    trace=dict(rows=[dict(id='sparse',color='blue',stall_lines=[[[2,1],[2,7]],[[6,1],[6,7]]],
                          divider=[[0,1],[8,1]])], zones=[])
    g=loop_to_replay(trace)
    assert g['lines'][0]['points']==trace['rows'][0]['stall_lines'][0]
    out=audit(g)
    assert out['rows']['sparse']['pitch_px'] is None
    assert all(r['grid_error_px'] is None and r['flags']==[] for r in out['lines'])
