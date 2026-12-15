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


class Ground:
    """Photo evidence by ground position: pavement and paint as functions of (x, y) in ft."""
    masked = True

    def __init__(self, pavement=None, paint=None):
        self.pavement, self.paint = pavement, paint

    def at(self, p):
        yes = np.ones(p.shape[:-1],bool)
        return (self.pavement(p) if self.pavement else yes), (self.paint(p) if self.paint else yes), yes


def drawn(result, aerial_id):
    return [m for m in result if any(x['id']==aerial_id for x in m['sources'])]


class JoinTest(TestCase):
    s = Settings()

    def test_short_drone_piece_places_whole_line(self):
        aerial = [line('a','stall_line',[(0,0),(20,0)])]
        drone = [line('d','stall_line',[(2,.5),(6,.5)],'drone')]   # 4 ft seen: 20% of the line
        result,ledger,_ = merge(drone,aerial,{},Ground(),self.s)
        self.assertEqual(len(result),1)
        path = np.asarray(result[0]['ground_ft'])
        self.assertEqual(result[0]['tag'],'both')
        np.testing.assert_allclose(path,[(0,.5),(20,.5)],atol=1e-6)
        self.assertEqual({x['id'] for x in result[0]['sources']},{'a','d'})
        self.assertTrue(any(x.startswith('joined') for r in ledger for x in r['actions']))

    def test_old_rule_stays_selectable(self):
        aerial = [line('a','stall_line',[(0,0),(20,0)])]
        drone = [line('d','stall_line',[(6,.5),(10,.5)],'drone')]
        result,_,_ = merge(drone,aerial,{},Ground(),replace(self.s,merge_rule='split'))
        self.assertEqual(sorted(m['tag'] for m in result),['aerial-only','aerial-only','both'])

    def test_short_fragments_fold_into_the_line(self):
        aerial = [line('a','stall_line',[(0,0),(20,0)])]
        drone = [line('d1','stall_line',[(2,.4),(4,.4)],'drone'), line('d2','stall_line',[(9,.4),(10.2,.4)],'drone')]
        result,ledger,_ = merge(drone,aerial,{},Ground(),self.s)
        self.assertEqual(len(result),1)
        self.assertEqual({x['id'] for x in result[0]['sources']},{'a','d1','d2'})
        np.testing.assert_allclose(np.asarray(result[0]['ground_ft']),[(0,.4),(20,.4)],atol=1e-6)
        rows = {r['id']:r for r in ledger}
        self.assertIn('joined into aerial line a',rows['d2']['actions'])

    def test_fragment_beside_the_aerial_folds_into_the_joined_line(self):
        # The fragment fails the same-line test against the aerial position, but runs along the joined line.
        aerial = [line('a','stall_line',[(0,0),(20,0)])]
        drone = [line('d','stall_line',[(2,1.),(8,1.)],'drone'), line('f','stall_line',[(14,1.3),(16,1.3)],'drone')]
        result,_,_ = merge(drone,aerial,{},Ground(),self.s)
        self.assertEqual(len(result),1)
        self.assertEqual({x['id'] for x in result[0]['sources']},{'a','d','f'})

    def test_bent_line_stays_joined_at_its_corner(self):
        aerial = [line('a','zone_edge',[(0,0),(10,0),(10,8)],group='edge')]
        drone = [line('d1','zone_edge',[(2,.4),(7,.4)],'drone'), line('d2','zone_edge',[(10.3,3),(10.3,6)],'drone')]
        result,_,_ = merge(drone,aerial,{},Ground(),self.s)
        self.assertEqual(len(result),1)
        np.testing.assert_allclose(np.asarray(result[0]['ground_ft']),[(0,.4),(10.3,.4),(10.3,8)],atol=1e-6)

    def test_bent_line_with_one_seen_segment_keeps_the_other_on_the_aerial(self):
        aerial = [line('a','zone_edge',[(0,0),(10,0),(10,8)],group='edge')]
        drone = [line('d1','zone_edge',[(2,.4),(7,.4)],'drone')]
        result,_,_ = merge(drone,aerial,{},Ground(),self.s)
        self.assertEqual(len(result),1)
        np.testing.assert_allclose(np.asarray(result[0]['ground_ft']),[(0,.4),(10,.4),(10,8)],atol=1e-6)

    def break_case(self, evidence):
        aerial = [line('a','stall_line',[(0,0),(8,0)]), line('b','stall_line',[(10,0),(20,0)])]
        drone = [line('d1','stall_line',[(1,.3),(6,.3)],'drone'), line('d2','stall_line',[(12,.3),(18,.3)],'drone')]
        return merge(drone,aerial,{},evidence,self.s)

    def test_real_painted_gap_on_clear_pavement_stays_a_gap(self):
        gap = lambda p: (p[...,0]>8)&(p[...,0]<10)
        result,ledger,_ = self.break_case(Ground(paint=lambda p: ~gap(p)))
        self.assertEqual(len(result),2)
        ends = sorted(np.asarray(m['ground_ft'])[:,0].min() for m in result)
        self.assertAlmostEqual(ends[1],10,places=6)
        self.assertTrue(any(x.startswith('real gap kept') for r in ledger for x in r['actions']))

    def test_hidden_break_is_drawn_straight_through(self):
        hidden = lambda p: ~((p[...,0]>8)&(p[...,0]<10))   # no pavement visible: a car over the break
        result,_,_ = self.break_case(Ground(pavement=hidden,paint=lambda p: np.zeros(p.shape[:-1],bool)))
        self.assertEqual(len(result),1)
        np.testing.assert_allclose(np.asarray(result[0]['ground_ft']),[(0,.3),(20,.3)],atol=1e-6)

    def test_disagreeing_drone_pieces_fall_back_to_the_old_rule(self):
        aerial = [line('a','stall_line',[(0,0),(20,0)])]
        drone = [line('d1','stall_line',[(2,.6),(6,.6)],'drone'), line('d2','stall_line',[(12,-.7),(16,-.7)],'drone')]
        result,ledger,_ = merge(drone,aerial,{},Ground(),self.s)
        old,_,_ = merge(drone,aerial,{},Ground(),replace(self.s,merge_rule='split'))
        self.assertEqual([m['ground_ft'] for m in result],[m['ground_ft'] for m in old])
        row = next(r for r in ledger if r['id']=='a')
        self.assertTrue(row['actions'][0].startswith('old rule: drone pieces disagree'))

    def test_fit_turned_past_the_limit_falls_back(self):
        aerial = [line('a','stall_line',[(0,0),(20,0)])]
        drone = [line('d','stall_line',[(2,.2),(8,.2+6*np.tan(np.radians(4)))],'drone')]
        _,ledger,_ = merge(drone,aerial,{},Ground(),replace(self.s,max_angle_deg=3.))
        row = next(r for r in ledger if r['id']=='a')
        self.assertTrue(row['actions'][0].startswith('old rule: fitted angle 4.0 deg'))
