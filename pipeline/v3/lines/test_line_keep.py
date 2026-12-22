import unittest

import cv2 as cv
import numpy as np

from pipeline.v3.slab.common import CODE
from pipeline.v3.lines.line_keep import DirectionIndex, GroundDecision, linked, restore_ground, settle_corners
from pipeline.v3.lines.line_keep_score import audit
from pipeline.v3.lines.natural.ground import Ground
from pipeline.v3.lines.onetoone.paint import walk


def mark(id_, p):
    return dict(id=id_, ground_ft=p, kind='stripe', color='yellow', group='hatch', tag='both', sources=[])


class KeepTest(unittest.TestCase):
    def setUp(self):
        self.camera = Ground(np.diag([10.,10.,1.]))
        self.photo = np.full((180,200,3), 94, np.uint8)
        self.lot = np.ones(self.photo.shape[:2], np.uint8)

    def stripe(self, p):
        cv.polylines(self.photo,[np.rint(self.camera.to_photo(p)).astype(np.int32)],False,(83,181,220),3)

    def test_touching_a_perpendicular_line_is_not_already_covered(self):
        _,q,v,_,_ = walk([[2,3],[8,3]],0)
        index = DirectionIndex([[[4,3],[4,8]]])
        self.assertFalse(index.covered(q,v).any())
        self.assertTrue(DirectionIndex([[[2,3.3],[8,3.3]]]).covered(q,v).all())

    def test_brick_wall_with_similar_brightness_does_not_extend_ground(self):
        self.lot[:,100:] = 0
        for y in range(40,145,5):
            self.photo[y,100:] = (86,86,90)
        d = GroundDecision(self.photo,self.camera,self.lot)
        rows = []
        out = d.placement(mark('a',[[7,10],[15,10]]),rows)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0]['ground_ft'][-1][0],10.,delta=.1)
        self.assertTrue(any(r['reason']=='boundary' for r in rows))

    def test_pad_edge_accepts_own_paint_and_refuses_bare_pad(self):
        cls = np.full(self.lot.shape,CODE['pavement'],np.uint8)
        cls[:,100:] = CODE['ground_fixture']
        self.photo[:,100:] = 122
        self.stripe([[3,7],[15,7]])
        d = GroundDecision(self.photo,self.camera,self.lot,cls)
        d.placement(mark('paint',[[5,7],[14,7]]),[])
        rows = []
        d.placement(mark('bare',[[5,11],[14,11]]),rows)
        g = restore_ground(self.lot,d.receipt())
        self.assertTrue(g[70,125])
        self.assertFalse(g[110,125])
        self.assertEqual(rows[-1]['reason'],'no visible paint on ground fixture')

    def test_gap_supported_by_paint_is_joined_but_bare_gap_is_not(self):
        a = mark('a',[[4,6],[7,6]])
        b = mark('b',[[11,6],[15,6]])
        self.stripe(a['ground_ft']); self.stripe(b['ground_ft'])
        self.assertFalse(linked([a,b], GroundDecision(self.photo,self.camera,self.lot)))
        self.stripe([[4,6],[15,6]])
        joins = linked([a,b],GroundDecision(self.photo,self.camera,self.lot))
        self.assertEqual(joins[0]['ground_ft'], [[7.,6.],[11.,6.]])

    def test_coverage_counts_only_rendered_part_and_all_visible_strokes(self):
        alpha = np.zeros_like(self.lot); alpha[40,20:50] = 255
        visible = [dict(id='partial', photo_px=[[20,40],[80,40]]), dict(id='untraced', photo_px=[[20,70],[80,70]])]
        marks = [dict(id='overlay', kind='line', pts=[[2,4],[8,4]])]
        defs = dict(direction_deg=20, distance_ft=1/6, distance_px=1, pass_minimum=.95)
        s = audit(visible,marks,self.camera,alpha,self.lot,defs)
        self.assertAlmostEqual(s['regions']['whole lot']['coverage_share'], .25, delta=.02)
        self.assertEqual(s['under_target'], ['partial','untraced'])

    def test_corner_removes_only_the_measured_bare_overshoot(self):
        a = mark('a', [[4,6],[11,6]])
        b = mark('b', [[10,6],[10,10]])
        self.stripe([[4,6],[10,6]]); self.stripe(b['ground_ft'])
        out, cut = settle_corners([a,b], GroundDecision(self.photo,self.camera,self.lot))
        self.assertEqual(out[0]['ground_ft'][-1], [10.,6.])
        self.assertAlmostEqual(cut[0]['length_ft'],1.)
        self.stripe(a['ground_ft'])
        out, cut = settle_corners([a,b], GroundDecision(self.photo,self.camera,self.lot))
        self.assertEqual(out,[a,b])
        self.assertEqual(cut,[])


if __name__ == '__main__':
    unittest.main()
