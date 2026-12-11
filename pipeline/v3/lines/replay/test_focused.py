from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from pipeline.v3.lines.replay.colour import label
from pipeline.v3.lines.replay.focused import merge
from pipeline.v3.lines.replay.shape_pass import check_locks


def test_colour_distinguishes_paint_and_abstains_on_flat_pavement():
    image = np.full((140, 96, 3), 125, np.uint8)
    data = dict(lines=[], zones=[], grids=[])
    for i, (expected, bgr) in enumerate(zip(
        ('yellow', 'yellow', 'blue', 'blue', 'white', 'unclear'),
        ((20,210,235), (20,210,235), (210,153,80), (210,153,80), (228,228,228), None)
    )):
        a, b = (10, 12+22*i), (85, 12+22*i)
        if bgr:
            cv.line(image, a, b, bgr, 2)
        data['lines'].append(dict(id=expected+str(i), kind='stall_line', points=[list(a),list(b)], color='white'))
    result, measures = label(image, data)
    assert [r['measured_color'] for r in measures['lines'].values()] == ['yellow','yellow','blue','blue','white','unclear']
    assert [r['points'] for r in result['lines']] == [r['points'] for r in data['lines']]
    assert result['lines'][-1]['color'] == 'white'


def test_merge_and_review_keep_locked_stall_axis():
    line = dict(id='stall', kind='stall_line', points=[[5,1],[5,12]], color='white')
    clip = dict(id='w', kind='wedge', polygon=[[0,0],[0,20],[6,0]], color='yellow')
    base = dict(lines=[line], zones=[clip], grids=[])
    with pytest.raises(ValueError, match='locked'):
        merge(base, base)
    assert merge(base, dict(lines=[], zones=[], grids=[])) == base
    fixed = deepcopy(base)
    fixed['lines'][0]['points'][1] = [5,10]
    check_locks(base, fixed, base, {'stall'}, set())
    fixed['lines'][0]['points'][1] = [6,10]
    with pytest.raises(ValueError, match='centerline'):
        check_locks(base, fixed, base, {'stall'}, set())
