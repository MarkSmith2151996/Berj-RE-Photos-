import numpy as np
import pytest
from shapely import LineString
from shapely.ops import unary_union

from pipeline.v3.lines.droneagent.compare import compare, marks, metric, sector_clip
from pipeline.v3.lines.natural.ground import Frame
from pipeline.v3.lines.replay.render import paint


@pytest.mark.parametrize('mirror', [1,-1])
def test_metric_grid_keeps_the_same_stripes_after_rotation_and_reflection(mirror):
    frame = Frame([71,-34], .19, [72,38], [[.6,.8],[-mirror*.8,mirror*.6]])
    doc = dict(lines=[], zones=[dict(id='z',color='yellow',visibility='clear',
        polygon=[[2,2],[60,2],[50,36],[3,30]])], grids=[dict(id='g',color='yellow',
        visibility='clear',zones=['z'],angle_deg=37,pitch_px=9,phase_px=1.9)])
    expected = unary_union([LineString(frame.to_ground(p)) for _,_,p,_ in paint(doc)])
    actual = unary_union([LineString(m['pts']) for m in marks(metric(doc,frame,'sector'))])
    assert expected.hausdorff_distance(actual) < 1e-9
    assert expected.length == pytest.approx(actual.length)


def test_compares_clipped_partial_stroke_without_matching_crossing_stroke():
    frame = Frame([0,0], .1, [101,101])
    line = lambda tag, pts: dict(id=tag, kind='stall_line', pts=pts)
    drone = [line('visible',[[2,3.3],[7,3.3]]),line('crossing',[[4,0],[4,9]])]
    aerial = sector_clip([line('a', [[-2,3],[12,3]])],frame)
    pairs, d, a = compare(drone,aerial)
    assert (d,a) == (['crossing'],[])
    assert pairs[0]['offset_ft'] == pytest.approx(.3)
    assert min(pairs[0]['endpoint_gap_ft']) > 2
