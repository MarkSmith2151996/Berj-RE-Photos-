from types import SimpleNamespace

import cv2 as cv
import numpy as np

from pipeline.v3.lines.autotrace.shape import TopDown
from pipeline.v3.lines.grade.geometry import Settings
from pipeline.v3.lines.twolayer import Rules, Warp, anchor, corrected, guard, merged, observation, pair_marks, samples


def line(name, y, kind='stall_line'):
    return dict(id=name,kind=kind,pts=[[0.,y],[12.,y]])


def evidence(ys):
    cfg=Settings()
    td=TopDown((-5.,-5.,20.,30.),cfg.metric_cell_ft)
    grid=np.ones((td.h,td.w),np.uint8)
    for y in ys:
        a,b=np.rint(td.to_px(line('paint',y)['pts'])).astype(int)
        cv.line(grid,tuple(a),tuple(b),0,3)
    return SimpleNamespace(cfg=cfg,td=td,visible=grid>=0,sharp=grid>=0,
                           dist={'all':cv.distanceTransform(grid,cv.DIST_L2,cv.DIST_MASK_PRECISE)*td.res})


def test_offset_copies_merge_with_aerial_length():
    ev=evidence([0.]); d=line('drone',0.); a=line('aerial',.75)
    pairs,separate=pair_marks([d],[a],8.,ev,Rules())
    assert len(pairs)==1 and not pairs[0]['why'] and not separate
    result=merged(d,a,ev)
    assert result['tag']=='both' and result['source_ids']==['drone','aerial']
    np.testing.assert_allclose(np.asarray(result['pts'])[[0,-1]],d['pts'])


def test_hairpins_with_bare_pavement_are_both_kept():
    pairs,separate=pair_marks([line('a',0.)],[line('b',1.5)],8.,evidence([0.,1.5]),Rules())
    assert not pairs and separate==[['a','b']]


def test_stripe_cannot_merge_with_stall_line():
    pairs,_=pair_marks([line('a',0.)],[line('b',.3,'stripe')],8.,evidence([0.]),Rules())
    assert len(pairs)==1 and 'kind' in pairs[0]['why']


def test_training_moves_held_line_toward_paint_and_fades_out():
    ev=evidence([0.,8.,16.]); rules=Rules()
    src=[line(f'a{i}',y+.8) for i,y in enumerate([0.,8.,16.])]
    dr=[line(f'd{i}',y) for i,y in enumerate([0.,8.,16.])]
    keys=[anchor(dict(drone=d,aerial=a),ev) for d,a in zip(dr,src)]
    warp=Warp([keys[0],keys[2]],8.,ev.cfg.metric_cell_ft,rules)
    fixed=corrected(src[1],warp,.2)
    score=lambda m: np.median(observation(ev,samples(m['pts'],.2))[1])
    assert score(fixed)<score(src[1])
    assert np.all(warp([[100.,100.]])==0)


def test_guard_does_not_replace_a_better_old_row_even_on_a_blind_win():
    old=dict(visible_ft=20.,paint_share=.90,distance_ft=.1,doubles=0,uncovered=12,extras=0)
    assert not guard(old,dict(old,paint_share=.5),'challenger',Rules(),.1)[0]
    assert not guard(old,dict(old,doubles=1),'challenger',Rules(),.1)[0]
    assert not guard(old,dict(old,uncovered=0),None,Rules(),.1)[0]
    assert guard(old,dict(old,uncovered=0),'challenger',Rules(),.1)[0]
