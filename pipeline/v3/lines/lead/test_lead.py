import unittest
import numpy as np
from shapely import box
from .geometry import grid, merge


def mark(name,x,start=0,end=18,kind='stall_line'):
    return dict(id=name,kind=kind,pts=np.array([[x,start],[x,end]],float),resolution=3.,
                sources=[name],paint=dict(eligible_samples=10,paint_fraction=0,on_paint=False))


class TestLead(unittest.TestCase):
    def test_broken(self):
        pieces=[mark('',x,a,b)['pts'] for x in (1,4,10) for a,b in ((0,3),(7,9))]
        bars=grid(box(0,0,11,10),pieces)
        self.assertEqual(len(bars),4)
        for p,_,pitch in bars:
            self.assertAlmostEqual(np.ptp(p[:,1]),10)
            self.assertAlmostEqual(pitch,3)

    def test_shift(self):
        a=[mark(str(i),i*9.3+1) for i in range(4)]
        d=[mark('a',0,1,4),mark('b',0,8,12),mark('c',18,4,15)]
        ms,_,_=merge(a,d,[])
        self.assertEqual(len(ms),4)
        for m in ms:
            np.testing.assert_allclose(m['pts'][:,0],int(m['id'])*9,atol=.001)
            self.assertAlmostEqual(np.ptp(m['pts'][:,1]),18,places=4)

    def test_empty(self):
        ms,_,drops=merge([mark('x',0,kind='divider')],[],[])
        self.assertFalse(ms)
        self.assertIn('no paint',drops['x'])
