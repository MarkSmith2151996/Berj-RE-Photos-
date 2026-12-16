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


def stub_log(group, dx=0., zone=False):
    """A magnet log entry as align() writes it, for a group left on (or moved by) its RE-080 pose."""
    return {group: dict(zone=zone, whole_zone=False, moved=bool(dx),
                        applied=dict(dx_ft=dx, dy_ft=0., rotation_deg=0., stretch=0.))}


def heading_deg(path):
    v = np.asarray(path[-1])-np.asarray(path[0])
    return float(np.degrees(np.arctan2(v[1], v[0])) % 180)


class RowFollowTest(TestCase):
    """A row of five parallel stall lines 9 ft apart (x = 0..36, y 0..18), one group."""
    s = Settings()
    xs = (0., 9., 18., 27., 36.)

    def row(self):
        return [line(f'r{i}','stall_line',[(x,0.),(x,18.)],group='row') for i,x in enumerate(self.xs)]

    def piece(self, x, turn=0., shift=0., about=(18., 9.), span=(5., 13.)):
        """The drone's view of part of line x: the row turned by `turn` deg about `about`, then shifted in x."""
        a = np.radians(turn)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p = (np.array([(x,span[0]),(x,span[1])])-about)@rot.T+about+[shift,0.]
        return p

    def drone(self, *pieces):
        return [line(f'd{i}','stall_line',p,'drone') for i,p in enumerate(pieces)]

    def lines_by_source(self, result):
        out = {}
        for m in result:
            for x in m['sources']:
                if x['layer']=='aerial':
                    out[x['id']] = np.asarray(m['ground_ft'])
        return out

    def test_two_agreeing_lines_turn_the_whole_row(self):
        drone = self.drone(self.piece(9.,4.,.3), self.piece(27.,4.,.3))
        log = stub_log('row')
        result,ledger,_ = merge(drone,self.row(),log,Ground(),self.s)
        r = log['row']['row_follow']
        self.assertEqual(r['action'],'row moved')
        self.assertAlmostEqual(r['applied']['rotation_deg'],4.,places=6)
        drawn = self.lines_by_source(result)
        self.assertEqual(set(drawn),{f'r{i}' for i in range(5)})
        angles = [heading_deg(p) for p in drawn.values()]
        self.assertLess(max(angles)-min(angles),1e-6)                       # all five stay parallel
        self.assertAlmostEqual(angles[0],94.,places=6)                       # and turned with the drone
        n = np.array([np.cos(np.radians(4.)),np.sin(np.radians(4.))])
        offsets = sorted(float(p[0]@n) for p in drawn.values())
        np.testing.assert_allclose(np.diff(offsets),9.,atol=1e-6)            # spacing kept
        tags = {k:m['tag'] for m in result for k in [x['id'] for x in m['sources'] if x['layer']=='aerial']}
        self.assertEqual(tags['r1'],'both'); self.assertEqual(tags['r0'],'aerial-only')
        self.assertTrue(any(x.startswith('row moved with its group row') for row in ledger if row['id']=='r0'
                            for x in row['actions']))
        self.assertTrue(all('row_move' in m for m in result))

    def test_one_seen_line_shifts_the_row_without_turning(self):
        drone = self.drone(self.piece(18.,4.,.8,about=(18.,9.)))          # one line, seen 0.8 ft east and turned 4 deg
        log = stub_log('row')
        # RE-086 fine-tune of a drone-angle fit: join_angle 'drone' (under 'row' the fit is already on the row angle).
        result,ledger,_ = merge(drone,self.row(),log,Ground(),replace(self.s,join_angle='drone'))
        r = log['row']['row_follow']
        self.assertEqual(r['action'],'row shifted')
        self.assertEqual(r['applied']['rotation_deg'],0.)
        self.assertAlmostEqual(r['applied']['dx_ft'],.8,places=6)
        self.assertAlmostEqual(r['applied']['dy_ft'],0.,places=6)            # no slide along the lines
        drawn = self.lines_by_source(result)
        for i,x in enumerate(self.xs):
            np.testing.assert_allclose(drawn[f'r{i}'][:,0],x+.8,atol=1e-6)   # every line, seen or not, parallel
        seen = next(row for row in ledger if row['id']=='r2')
        self.assertTrue(seen['merge_rule'][0]['fits'][0]['row_pose'])        # 4 deg is past fine_tune_deg

    def test_disagreeing_lines_leave_the_row_unchanged(self):
        drone = self.drone(self.piece(9.,4.,about=(9.,9.)), self.piece(27.,-4.,about=(27.,9.)))
        log = stub_log('row')
        result,_,_ = merge(drone,self.row(),log,Ground(),self.s)
        r = log['row']['row_follow']
        self.assertEqual(r['action'],'unchanged')
        self.assertTrue(r['reason'].startswith('seen lines disagree'))
        old,_,_ = merge(drone,self.row(),stub_log('row'),Ground(),replace(self.s,row_follow=False))
        self.assertEqual(result,old)                                         # the join draws it as in RE-085

    def test_move_past_the_max_is_refused(self):
        drone = self.drone(self.piece(9.,0.,.6), self.piece(27.,0.,.6))
        log = stub_log('row',dx=7.8)                                         # the RE-080 pose already moved 7.8 ft
        merge(drone,self.row(),log,Ground(),self.s)
        r = log['row']['row_follow']
        self.assertEqual(r['action'],'unchanged')
        self.assertTrue(r['reason'].startswith('move past the max: 8.40 ft'))
        log = stub_log('row',dx=7.8)
        merge(drone,self.row(),log,Ground(),replace(self.s,row_follow_max_ft=9.))
        self.assertEqual(log['row']['row_follow']['action'],'row moved')

    def test_paint_losing_move_is_refused(self):
        drone = self.drone(self.piece(9.,0.,.6), self.piece(27.,0.,.6))
        on_aerial = lambda p: np.abs((p[...,0]+4.5)%9-4.5)<.15                # paint on the aerial positions only
        log = stub_log('row')
        merge(drone,self.row(),log,Ground(paint=on_aerial),self.s)
        r = log['row']['row_follow']
        self.assertEqual(r['action'],'refused by paint')
        self.assertGreater(r['paint_before']-r['paint_after'],self.s.paint_loss)

    def test_row_follow_off_is_the_re085_join(self):
        drone = self.drone(self.piece(9.,4.,.3), self.piece(27.,4.,.3))
        log = stub_log('row')
        # The RE-085 join draws seen lines on their drone fits' angles: join_angle 'drone' (RE-087).
        result,ledger,_ = merge(drone,self.row(),log,Ground(),replace(self.s,row_follow=False,join_angle='drone'))
        self.assertNotIn('row_follow',log['row'])
        self.assertFalse(any('row_move' in m for m in result))
        self.assertFalse(any(x.startswith('row ') for row in ledger for x in row['actions']))
        drawn = self.lines_by_source(result)
        self.assertAlmostEqual(heading_deg(drawn['r1']),94.,places=6)       # seen lines on their own drone fits
        self.assertAlmostEqual(heading_deg(drawn['r0']),90.,places=6)       # unseen lines left on the aerial: the fan
        for k in ('r1','r3'):
            self.assertTrue(any(x.startswith('joined') for row in ledger if row['id']==k for x in row['actions']))


class JoinAngleTest(TestCase):
    """RE-087 join angle. A row of five parallel stall lines 9 ft apart (x = 0..36, y 0..18), one group; row follow is
    off unless a test says otherwise, so the join alone is tested."""
    s = replace(Settings(), row_follow=False)
    xs = RowFollowTest.xs

    def row(self, group='row'):
        return [line(f'r{i}','stall_line',[(x,0.),(x,18.)],group=group) for i,x in enumerate(self.xs)]

    def piece(self, x, turn, shift, about, span):
        return RowFollowTest.piece(None, x, turn, shift, about, span)

    def drone(self, *pieces):
        return [line(f'd{i}','stall_line',p,'drone') for i,p in enumerate(pieces)]

    def drawn(self, result):
        return RowFollowTest.lines_by_source(None, result)

    def fit(self, ledger, ident):
        return next(r for r in ledger if r['id']==ident)['merge_rule'][0]['fits'][0]

    def test_joined_line_with_a_5_degree_piece_keeps_the_row_angle(self):
        # Line x=18 seen over y 2..8, turned 5 deg about (18, 5) and 0.4 ft east: the drone fit leans 5 deg.
        drone = self.drone(self.piece(18.,5.,.4,(18.,5.),(2.,8.)))
        result,ledger,_ = merge(drone,self.row(),stub_log('row'),Ground(),self.s)
        drawn = self.drawn(result)
        self.assertAlmostEqual(heading_deg(drawn['r2']),90.,places=6)        # drawn at the row's angle
        np.testing.assert_allclose(drawn['r2'][:,0],18.4,atol=1e-6)          # offset to the piece (its centroid)
        angles = [heading_deg(p) for p in drawn.values()]
        self.assertLess(max(angles)-min(angles),1e-6)                       # the whole row stays parallel: no fan
        self.assertEqual(next(m for m in result if any(x['id']=='r2' for x in m['sources']))['tag'],'both')
        fit = self.fit(ledger,'r2')
        self.assertEqual(fit['join_angle'],'row')
        self.assertAlmostEqual(fit['row_offset_ft'],-.4,places=3)           # signed along the left normal (-1, 0)
        self.assertAlmostEqual(fit['angle_deg'],5.,places=1)                 # the drone's own angle stays on record
        old,_,_ = merge(drone,self.row(),stub_log('row'),Ground(),replace(self.s,join_angle='drone'))
        self.assertAlmostEqual(heading_deg(self.drawn(old)['r2']),95.,places=6)   # the RE-086 fan

    def test_offset_is_length_weighted_at_the_fixed_angle(self):
        # Two pieces of one line, 6 ft at x=18.2 and 2 ft at x=18.6: offset (6*0.2 + 2*0.6)/8 = 0.3 ft.
        drone = self.drone(np.array([(18.2,2.),(18.2,8.)]),np.array([(18.6,11.),(18.6,13.)]))
        result,_,_ = merge(drone,self.row(),stub_log('row'),Ground(),self.s)
        np.testing.assert_allclose(self.drawn(result)['r2'][:,0],18.3,atol=1e-6)

    def test_lone_group_line_keeps_the_drone_angle(self):
        aerial = [line('solo','stall_line',[(18.,0.),(18.,18.)],group='solo')]
        drone = self.drone(self.piece(18.,5.,.4,(18.,5.),(2.,8.)))
        result,ledger,_ = merge(drone,aerial,stub_log('solo'),Ground(),self.s)
        self.assertAlmostEqual(heading_deg(self.drawn(result)['solo']),95.,places=6)
        self.assertNotIn('join_angle',self.fit(ledger,'solo'))
        same,_,_ = merge(drone,aerial,stub_log('solo'),Ground(),replace(self.s,join_angle='drone'))
        self.assertEqual(result,same)

    def test_drone_setting_reproduces_the_re086_join(self):
        # 'drone' is the RE-086 code path: seen lines on their drone fits, unseen row-mates on the aerial, and no
        # RE-087 receipt keys. Checked with row follow off and on.
        drone = self.drone(self.piece(9.,4.,.3,(18.,9.),(5.,13.)), self.piece(27.,4.,.3,(18.,9.),(5.,13.)))
        result,ledger,_ = merge(drone,self.row(),stub_log('row'),Ground(),replace(self.s,join_angle='drone'))
        drawn = self.drawn(result)
        self.assertAlmostEqual(heading_deg(drawn['r1']),94.,places=6)
        self.assertAlmostEqual(heading_deg(drawn['r0']),90.,places=6)
        self.assertFalse(any('join_angle' in f for r in ledger for x in r.get('merge_rule',[]) for f in x['fits']))
        on = replace(Settings(),join_angle='drone')
        log = stub_log('row')
        moved,_,_ = merge(drone,self.row(),log,Ground(),on)
        self.assertEqual(log['row']['row_follow']['action'],'row moved')
        log2 = stub_log('row')
        again,_,_ = merge(drone,self.row(),log2,Ground(),replace(on,join_angle='row'))
        # On a moved row that fits its drone exactly, both angles draw the same lines (to rounding).
        self.assertEqual([m['sources'] for m in moved],[m['sources'] for m in again])
        for m,n in zip(moved,again):
            np.testing.assert_allclose(m['ground_ft'],n['ground_ft'],atol=1e-9)

    def test_row_moved_by_row_follow_keeps_its_row_pose_angle(self):
        # Default settings (row follow on): one seen line, 0.8 ft east and turned 4 deg. The row shifts 0.8 ft; the
        # seen line is drawn at the row angle through its piece, so it fine-tunes (offset 0 ft), not past the limit.
        drone = self.drone(RowFollowTest.piece(None,18.,4.,.8,about=(18.,9.)))
        log = stub_log('row')
        result,ledger,_ = merge(drone,self.row(),log,Ground(),Settings())
        self.assertEqual(log['row']['row_follow']['action'],'row shifted')
        drawn = self.drawn(result)
        for i,x in enumerate(self.xs):
            np.testing.assert_allclose(drawn[f'r{i}'][:,0],x+.8,atol=1e-6)
        fit = self.fit(ledger,'r2')
        self.assertFalse(fit['row_pose'])
        self.assertEqual(fit['join_angle'],'row')

    def test_linked_and_folded_lines_keep_the_row_angle(self):
        # Two collinear aerial pieces of one stall line (a break at y 8..10, hidden by a car) in a row of three, seen
        # turned 3 deg about (0.3, 10): the link refit keeps the row angle, through the pieces' length-weighted centroid.
        aerial = [line('a','stall_line',[(0.,0.),(0.,8.)],group='row'), line('b','stall_line',[(0.,10.),(0.,20.)],group='row'),
                  line('m','stall_line',[(9.,0.),(9.,20.)],group='row')]
        tilt = lambda y0,y1: np.array([(.3+(y0-10)*np.tan(np.radians(3)),y0),(.3+(y1-10)*np.tan(np.radians(3)),y1)])
        drone = self.drone(tilt(1.,6.),tilt(12.,18.))
        hidden = lambda p: ~((p[...,1]>8)&(p[...,1]<10))
        result,ledger,_ = merge(drone,aerial,stub_log('row'),Ground(pavement=hidden,paint=lambda p: np.zeros(p.shape[:-1],bool)),self.s)
        joined = [m for m in result if {x['id'] for x in m['sources']} >= {'a','b'}]
        self.assertEqual(len(joined),1)
        self.assertAlmostEqual(heading_deg(joined[0]['ground_ft']),90.,places=6)
        yc = (5*3.5+6*15.)/11                                                # centroid of the 5 ft and 6 ft pieces
        np.testing.assert_allclose(np.asarray(joined[0]['ground_ft'])[:,0],.3+(yc-10)*np.tan(np.radians(3)),atol=1e-6)
        link = [f for r in ledger if r['id']=='a' for x in r.get('merge_rule',[]) for f in x['fits'] if 'linked' in f]
        self.assertEqual(link[0]['join_angle'],'row')
        old,_,_ = merge(drone,aerial,stub_log('row'),Ground(pavement=hidden,paint=lambda p: np.zeros(p.shape[:-1],bool)),
                        replace(self.s,join_angle='drone'))
        tilted = [m for m in old if {x['id'] for x in m['sources']} >= {'a','b'}]
        self.assertAlmostEqual(heading_deg(tilted[0]['ground_ft']),87.,places=6)
