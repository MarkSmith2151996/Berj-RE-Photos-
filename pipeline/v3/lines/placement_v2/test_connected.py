import numpy as np
from shapely.geometry import LineString, Polygon

from .chat import trim_for_replay
from .connected import mask_polygon, spans
from .painter import wipe


def test_exact_trim_crossing_does_not_remove_shared_zone_edge():
    rows = {'rows': {'r': dict(px=[[0,5,40,5],[0,0,40,0]], src=['paint','paint'],ft_per_px=[.1,.1])}}
    zones = {'z': dict(outline_px=[[10,0],[26,0],[26,10],[10,10]])}
    replay = trim_for_replay(rows,zones)['rows']['r']
    assert replay['chat_zone_trim']==[(0,'trim')]
    assert replay['px'][1]==[0,0,40,0]
    assert rows['rows']['r']['px'][0]==[0,5,40,5]


def test_divider_trim_returns_two_runs_without_intruding_zone():
    mask = np.ones((32,32),bool); mask[:,27:] = False
    permitted=mask_polygon(mask)
    zone=Polygon([(10,5),(15,5),(15,15),(10,15)])
    d=LineString([(2,10),(30,10)])
    assert spans(d.intersection(permitted).difference(zone))==[[2,10,10,10],[15,10,26,10]]


def test_wipe_is_masked_and_respects_alpha():
    slab=np.ones((3,3,3),np.uint8)*10
    overlay=np.ones((3,3,4),np.uint8)*100
    overlay[...,3]=128
    mask=np.eye(3,dtype=bool)
    out,changed=wipe(slab,overlay,mask)
    assert changed==3 and (out[mask]==55).all() and (out[~mask]==10).all()
