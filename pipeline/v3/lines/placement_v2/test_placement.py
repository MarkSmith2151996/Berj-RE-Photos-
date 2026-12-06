import numpy as np

from .calibration import horizon
from .fit import assess, layout
from .vehicles import vehicle_check


def test_own_ridge_requires_distributed_support():
    frame=np.diag([10.,10.,1.]); ridge=np.zeros((220,220),'float32'); valid=np.ones_like(ridge,dtype='uint8')
    p=np.array([[[6,1],[6,18]],[[9,1],[9,18]],[[12,1],[12,18]]])
    ridge[10:180,62:64]=45
    ridge[50:53,89:92]=45
    valid[:,116:125]=0; ridge[:,120]=45
    offset,measured,_=assess(p,ridge,valid,frame)
    assert measured.tolist()==[True,False,False]
    assert .15<=abs(offset[0])<=.35


def test_horizon_recovers_projective_line_from_oblique_families():
    h=np.array([[1.,0,0],[0,1,0],[0,.001,-.1]])
    p=np.array([[[250,400],[350,450]],[[280,420],[380,470]],[[310,440],[410,490]]],float)
    result=horizon({'row':dict(status='green',base=p,measured=[0,1,2])},h,h,200,104)
    assert abs(result['row_at_center']-100)<1e-6
    assert abs(result['difference_from_tree_px']+4)<1e-6


def test_periodic_contacts_cannot_authenticate_full_stall_shift():
    x=np.arange(10)*9; p=np.array([np.c_[x,np.zeros_like(x)],np.c_[x,np.full_like(x,18)]]).transpose(1,0,2)
    pairs=np.array([[[9*k+4.5,5],[9*k+4.5,12]] for k in range(2,7)])
    results,gate=vehicle_check({'row':dict(status='green',base=p)},pairs)
    assert results['row']['scores']['0.0']==results['row']['scores']['1.0']
    assert not gate['passed']


def test_raw_pattern_supports_dividers_and_hatches_without_graph():
    pattern=dict(rows=[dict(id='one',stall_count=2,lines_ft=[[[x,0],[x,18]] for x in (0,9,18)])],
                 elements=[dict(id='D',type='divider',feet=[[0,0],[18,0]]),
                           dict(id='H',type='hatch_outline',feet=[[0,0],[0,18],[5,18],[5,0]])])
    rows,zones=layout(pattern)
    assert rows['one']['paths'].shape==(3,2,2)
    assert [z['type'] for z in zones]==['single_line','striped_zone']


def test_fable_zone_can_carry_a_pair_only_with_close_paint():
    from .fable import statuses
    rows = dict(rows={'a':dict(pair='p',measured=0,own=False)},pairs={'p':dict(anchored=True)})
    zone = dict(pair='p',ok=True,move=[1.9,0,0])
    assert statuses(rows,{'z':zone})[0]['a']=='blue'
    zone['move'][0]=2.1
    assert statuses(rows,{'z':zone})[0]['a']=='red'


def test_visibility_retains_separate_spans_on_either_side_of_building():
    from .deliver import chunks
    lot=np.ones((20,20),bool); lot[:,18:]=False
    building=np.zeros_like(lot); building[:,8:11]=True
    spans,behind,outside=chunks([0,10],[19,10],lot,building)
    assert behind and outside and len(spans)==2
    assert spans[0][1][0]<8 and 10.5<=spans[1][0][0]<12 and spans[1][1][0]<18


def test_round2_projection_roundtrips_paint_location():
    from .fable import Model
    model=Model(dict(photo_to_feet=np.eye(3),focal_px=700,principal_px=[540,360],height_m=30,pitch_deg=-20,roll_deg=2),
                dict(rows=[dict(id='single')]),dict(zones=[]))
    ground=np.array([[80,10],[120,-8]])
    camera=np.array([0,0,0,20,2,100])
    img=model.g2p(camera,ground)
    np.testing.assert_allclose(model.px_to_ground(img,*camera[3:]),ground,atol=1e-10)
