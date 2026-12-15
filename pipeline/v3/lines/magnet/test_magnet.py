from dataclasses import replace
from unittest import TestCase

import numpy as np
from shapely import LineString, Polygon

from .align import Line, Settings, align
from .merge import merge, trim_zones


class Surface:
    masked = True

    def __init__(self, paint=None):
        self.paint = paint

    def at(self, p):
        yes = np.ones(p.shape[:-1],bool)
        return yes, self.paint(p) if self.paint else yes, yes


def line(id, kind, pts, source='aerial', group='shape'):
    return Line(id,kind,group,np.asarray(pts,float),source,outline=group if kind in ('zone_edge','stripe') else '')


def wedge():
    polygon = [(0,-.45),(8,0),(0,.45)]
    return [line(f'border-{i}','zone_edge',[a,b]) for i,(a,b) in
            enumerate(zip(polygon,polygon[1:]+polygon[:1]))]


class MagnetTest(TestCase):
    s = Settings()

    def moved_wedge(self):
        aerial = wedge()
        drone = [replace(a,id='d-'+a.id,source='drone',pts=a.pts+[0,2.5]) for a in aerial]
        moved,log,_ = align(drone,aerial,Surface(),self.s,hold=set())
        return aerial,drone,moved,log

    def test_long_zone_snaps_and_draws_once(self):
        _,drone,moved,log = self.moved_wedge()
        self.assertTrue(log['shape']['whole_zone'])
        self.assertAlmostEqual(log['shape']['shift_ft'],2.5,delta=.5)
        drawing,ledger,_ = merge(drone,moved,log,Surface(),self.s)
        self.assertEqual(len(drawing),3)
        self.assertTrue(all(m['tag']=='both' for m in drawing))
        self.assertTrue(all(r['outputs'] for r in ledger))

    def test_long_zone_without_drone_stays_put(self):
        aerial = [line('border','zone_edge',[(0,0),(10,0)])]
        image = Surface(lambda p: np.abs(p[...,1]-3)<.15)
        moved,log,_ = align([],aerial,image,self.s,hold=set())
        self.assertGreater(log['shape']['candidate_shift_ft'],2.5)
        self.assertEqual(log['shape']['reason'],'long move without drone shape')
        np.testing.assert_array_equal(moved[0].pts,aerial[0].pts)

    def test_row_cannot_jump_past_cap(self):
        aerial = [line('a','stall_line',[(0,0),(10,0)])]
        drone = [line('d','stall_line',[(0,3),(10,3)],'drone')]
        image = Surface(lambda p: p[...,1]>.9)
        _,log,_ = align(drone,aerial,image,self.s,hold=set())
        self.assertTrue(log['shape']['moved'])
        self.assertLessEqual(log['shape']['shift_ft'],self.s.row_cap_ft)

    def test_stall_does_not_merge_into_border(self):
        a = [line('a','zone_edge',[(0,0),(10,0)])]
        d = [line('d','stall_line',[(0,0),(10,0)],'drone')]
        result,_,_ = merge(d,a,{},Surface(),self.s)
        self.assertEqual({m['tag'] for m in result},{'aerial-only','drone-only'})

    def test_thin_wedge_keeps_both_long_borders(self):
        _,drone,moved,log = self.moved_wedge()
        result,_,_ = merge(drone,moved,log,Surface(),self.s)
        long = [LineString(m['ground_ft']) for m in result if LineString(m['ground_ft']).length>6]
        self.assertEqual(len(long),2)
        self.assertGreater(long[0].hausdorff_distance(long[1]),.5)

    def test_stripe_is_clipped_to_outline(self):
        edges = wedge()
        stripe = line('hatch','stripe',[(2,-1),(2,1)])
        parts,notes = trim_zones(edges+[stripe],self.s)
        exact = Polygon([(0,-.45),(8,0),(0,.45)]).intersection(LineString(stripe.pts))
        self.assertTrue(LineString(parts[stripe.id][0].pts).equals(exact))
        self.assertIn('clipped',notes[stripe.id])
