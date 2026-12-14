"""Offline controls for true strip evidence and winner guards."""
import cv2 as cv
import numpy as np
from shapely import box

from pipeline.v3.lines.natural.ground import Ground
from pipeline.v3.lines.grade.__main__ import decision
from pipeline.v3.lines.grade.evidence import Evidence, pavement
from pipeline.v3.lines.grade.geometry import Settings, align, conflicts, pair, samples


def stroke(name, *pts):
    return dict(id=name, pts=list(pts))


def test_shifted_pair_recovers_three_feet_using_photo_strips():
    cfg = Settings()
    ground = Ground([[8,0,40],[0,8,40],[0,0,1]])
    rng = np.random.default_rng(17)
    raw = (rng.normal(112,1.4,(340,370))).astype(np.uint8)
    photo = cv.cvtColor(raw,cv.COLOR_GRAY2BGR)
    a = [stroke('baseline',(6,11),(32,11)),stroke('leg',(13,13),(13,26)),stroke('stub',(24,14),(30,21))]
    for m in a:
        p,q = ground.to_photo(m['pts']).astype(int)
        cv.line(photo,p,q,(174,205,221),3,cv.LINE_AA)
    clear = np.zeros(photo.shape[:2],np.uint8)
    check = Evidence(photo,ground,box(3,7,35,28),(clear+1, clear==0, clear, clear, clear>0),cfg)
    b = [dict(m,pts=(np.array(m['pts'])+[0,3]).tolist()) for m in a]
    aligned, shift, before, after = align(b,check,cfg)
    assert abs(shift['dy_ft']+3) <= .25
    assert abs(shift['dx_ft']) <= .25
    assert after['paint_fraction'] > .85 and after['objective'] > before['objective'] + .4
    for old, new in zip(a,aligned):
        assert np.allclose(np.linalg.norm(np.diff(old['pts'],axis=0)),np.linalg.norm(np.diff(new['pts'],axis=0)))
    choices = [dict(id='mark',kind='zone',strokes=m) for m in (a,aligned)]
    assert len(pair(choices[:1],choices[1:],cfg)) == 1
    tiny = [stroke('tick',(16,14),(21,14))]
    unchanged, shift, _, _ = align(tiny,check,cfg)
    assert unchanged == tiny and shift['reason'] == 'short group'
    assert check(samples(a,cfg))['on_paint']


def test_pavement_gate_and_addition_conflicts():
    photo = np.full((80,100,3),112,np.uint8)
    photo[:,70:] = (45,120,170)
    ref = np.zeros(photo.shape[:2],bool); ref[:,:45] = True
    cfg = Settings()
    ok = pavement(photo,ref,cfg)
    assert ok[30,30] and not ok[30,90]
    main = stroke('main',(0,0),(20,0))
    assert conflicts(main,stroke('copy',(5,.7),(17,.7)),cfg)
    assert conflicts(main,stroke('cross',(12,-6),(12,6)),cfg)
    assert not conflicts(main,stroke('join',(20,0),(29,1)),cfg)


def test_votes_compare_decoded_source_and_hold_disagreement():
    first = dict(choice='B',answer='second',reason='supported')
    swap = dict(choice='B',answer='first',reason='supported')
    progress = dict(votes={'p':dict(first=first,swap=swap)},swap_ids=['p'],second_opinion=[])
    assert decision({'id':'p'},progress) == ('winner','supported','B')
    swap['choice'] = 'A'
    assert decision({'id':'p'},progress)[0] == 'flagged'
    swap['choice'] = 'B'
    progress['second_opinion'].append('p')
    assert decision({'id':'p'},progress)[0] == 'flagged'
