"""Check that the RE-064 adapter does not turn construction geometry into paint."""
import numpy as np
from shapely.affinity import translate
from shapely.geometry import box

from pipeline.v3.lines.replay.nudge import decide
from pipeline.v3.lines.replay.place import exact, export


def test_exact_preserves_holes_and_strokes():
    g = dict(lines=[dict(id='L',kind='stall_line',row='R',color='yellow',points=[[2,2],[3,8],[4,10]])],
             zones=[dict(id='Z',color='blue',kind='handicap',polygon=[[0,0],[10,0],[10,10],[0,10]],
                         holes=[[[4,4],[6,4],[6,6],[4,6]]])],
             grids=[dict(id='G',zones=['Z'],angle_deg=0,pitch_px=10,phase_px=5)])
    t=[[2,0,10],[0,-2,20],[0,0,1]]
    marks=exact(g,t)
    assert marks[0]['pts']==[[14.,16.],[16.,4.],[18.,0.]]
    assert len(marks)==3
    assert sorted(round(abs(m['pts'][1][0]-m['pts'][0][0]),3) for m in marks[1:])==[8.,8.]
    trace=export(g,dict(size=[20,20],to_feet=t,pixel_ft=2),dict(overhead=dict(to_feet=t),matches=[]))
    assert trace['zones'][0]['stripe_spacing_px']==10
    assert all(not e['painted'] for e in trace['zones'][0]['edges'])


def test_nudge_rejects_large_and_weak_matches():
    p=box(0,0,12,12)
    def candidate(dx,dy,f=.9):
        return dict(status='done',families=[dict(colour='blue',parts=[list(translate(p,dx,dy).exterior.coords)],
             self=dict(F=f),fits=[dict(angle=0,spacing=3)],marks=[dict(kind='stripe',drawn=True,on_paint=.95,
             pts=[[dx,1+k*3+dy],[12+dx,1+k*3+dy]]) for k in range(4)])])
    accepted=decide(p,'blue',(0,3,1),candidate(.3,.4))
    assert accepted['applied'] and np.allclose(accepted['delta'],[.3,.4])
    rejected=decide(p,'blue',(0,3,1),candidate(1.3,.4))
    assert not rejected['applied'] and rejected['proposed_ft']>1
    assert not decide(p,'blue',(0,3,1),candidate(.3,.4,.82))['applied']
