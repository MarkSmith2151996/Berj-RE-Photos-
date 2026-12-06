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
