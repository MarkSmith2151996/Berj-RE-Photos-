"""What only the drone photo shows, on the --aerial-first route. Run: python -m pytest pipeline/v3/lines/onetoone/test_drone_only.py"""
import copy

import cv2 as cv
import numpy as np
import pytest

from pipeline.v3.front.handoff import GROUND
from pipeline.v3.lines.line_keep import GroundDecision, length, refine
from pipeline.v3.lines.natural.ground import Ground
from pipeline.v3.lines.onetoone.drone_only import SAME_FT, Copies, units
from pipeline.v3.slab.common import CODE

PX = 20.                    # photo pixels per foot
CHAIR = [[[30, 20], [31, 21.4], [32.4, 21.4], [33, 20.2]], [[31, 21.4], [31.6, 23]], [[31.4, 22.2], [32.6, 22.2]]]


class Lot:
    """Speckled pavement seen straight down, with whatever is painted on it."""

    def __init__(self):
        self.im = cv.GaussianBlur(np.random.default_rng(0).normal(100, 4, (1000, 1400, 1)).repeat(3, 2), (0, 0), .8).astype(np.uint8)
        self.cls = np.full(self.im.shape[:2], CODE['pavement'], np.uint8)
        self.hard, self.objects, self.lot = np.zeros_like(self.cls), np.zeros_like(self.cls), np.ones_like(self.cls)

    def paint(self, p, colour=(70, 190, 225), feet=.34):
        cv.polylines(self.im, [np.rint(np.asarray(p)*PX).astype(np.int32)], False, colour, max(1, round(feet*PX)), 16)
        return self

    def decide(self):
        return GroundDecision(self.im, Ground(np.diag([PX, PX, 1.])), self.lot, self.cls, self.objects, None, self.hard)


def mark(i, p, kind='stall_line', tag='both', group='g', layer='drone', **more):
    return dict(id=i, kind=kind, group=group, tag=tag, ground_ft=[list(map(float, q)) for q in p], sources=[dict(id=i, layer=layer, source=layer)], **more)


def kept(out, text):
    return [m for m in out['marks'] if text in (m.get('kept') or '')]


def raw(i, p, **more):
    return mark(i, p, tag='drone-only', **more)


def test_nothing_changes_without_the_switches():
    lot = Lot().paint([[10, 10], [10, 28]]).paint([[14, 10], [14, 28]])
    placed = dict(marks=[mark('a', [[10, 10], [10, 28]])])
    old = refine(copy.deepcopy(placed), lot.decide())
    assert set(old['line_keep']) == {'ground', 'placement'} and len(old['marks']) == 1


def test_the_raw_trace_adds_a_line_nobody_placed():
    lot = Lot().paint([[10, 10], [10, 28]]).paint([[19, 10], [19, 28]])
    strokes = [raw('seen', [[19, 10], [19, 28]]), raw('bare', [[30, 10], [30, 28]])]
    out = refine(dict(marks=[mark('a', [[10, 10], [10, 28]])]), lot.decide(), drone=strokes)
    new = kept(out, 'no line placed on it')
    assert [m['sources'][0]['id'] for m in new] == ['seen'] and length(new[0]['ground_ft']) > 17     # the photo still decides


@pytest.mark.parametrize('off_in', [3, 6, 7, 8, 9.5, 11, 14])
def test_a_copy_beside_a_placed_line_is_listed_not_drawn(off_in):
    x = 10+off_in/12
    lot = Lot().paint([[x, 10], [x, 28]])
    out = refine(dict(marks=[mark('placed', [[10, 10], [10, 28]])]), lot.decide(), drone=[raw('copy', [[x, 10], [x, 28]])])
    miss, = out['line_keep']['placement_misses']
    assert [m['id'] for m in out['marks']] == ['placed'] and out['marks'][0]['ground_ft'] == [[10, 10], [10, 28]]
    assert miss['id'] == 'copy' and miss['line'] == 'placed' and miss['off_in'] == pytest.approx(off_in, abs=.2) and miss['paint_seen_ft'] > 15
    assert SAME_FT == 1.2


def test_a_copy_that_crosses_a_placed_line_leaves_no_loose_ends():
    """A placed line turned 9 degrees off its paint: the ends of the stroke lie more than the copy distance to one side."""
    turned = [[10-9*np.sin(np.radians(9)), 10], [10+9*np.sin(np.radians(9)), 28]]
    lot = Lot().paint([[10, 10], [10, 28]])
    out = refine(dict(marks=[mark('placed', turned)]), lot.decide(), drone=[raw('copy', [[10, 10], [10, 28]])])
    assert [m['id'] for m in out['marks']] == ['placed']


def test_a_hook_at_the_end_of_a_copy_is_not_a_bend():
    p = [[10, 10], [10, 27], [10.4, 28.2]]
    out = refine(dict(marks=[mark('placed', [[9.1, 9], [9.1, 27]])]), Lot().paint(p).decide(), drone=[raw('hooked', p)])
    assert len(out['marks']) == 1


def test_a_copy_still_carries_a_line_on_past_its_end():
    lot = Lot().paint([[10, 10], [10, 34]])
    out = refine(dict(marks=[mark('placed', [[10.1, 10], [10.1, 28]])]), lot.decide(), drone=[raw('long', [[10, 10], [10, 34]])])
    assert max(np.array(m['ground_ft'])[:, 1].max() for m in out['marks']) > 33
    lot = Lot().paint([[10.8, 10], [10.8, 34]])
    out = refine(dict(marks=[mark('placed', [[10, 10], [10, 28]])]), lot.decide(), drone=[raw('long', [[10.8, 10], [10.8, 34]])])
    assert len(out['marks']) == 1                      # 9.6 in to one side it would be a loose piece


def test_several_readings_of_one_stroke_are_drawn_once():
    lot = Lot().paint([[10, 10], [10, 28]])
    strokes = [raw('one', [[10, 10], [10, 28]]), raw('two', [[10.6, 10], [10.7, 28]]), raw('three', [[9.9, 12], [9.9, 20]])]
    assert len(refine(dict(marks=[]), lot.decide(), drone=strokes)['marks']) == 1


def test_a_hatch_stripe_only_the_drone_shows_is_kept():
    bars = [[[x, 10], [x+5, 15]] for x in np.arange(10, 24, 2.5)]
    lot = Lot()
    for b in bars:
        lot.paint(b)
    placed = [mark(f'bar{i}', b, 'stripe') for i, b in enumerate(bars) if i != 3]
    out = refine(dict(marks=placed), lot.decide(), drone=[raw(f'd{i}', b, kind='stripe') for i, b in enumerate(bars)])
    new, = kept(out, 'no line placed on it')
    assert new['sources'][0]['id'] == 'd3' and new['kind'] == 'stripe'


def test_the_raw_trace_never_takes_from_what_line_keep_does_alone():
    lot = Lot().paint([[10, 10], [10, 40]])
    placed = dict(marks=[mark('a', [[10, 10], [10, 18]]), mark('b', [[10, 27], [10, 40]])])
    alone = refine(copy.deepcopy(placed), lot.decide())
    more = refine(copy.deepcopy(placed), lot.decide(), drone=[raw('bit', [[10, 21], [10, 23]])])
    assert kept(alone, 'straight gap') and more['marks'][:len(alone['marks'])] == alone['marks']


def test_an_old_copy_does_not_return_with_follow_drone():
    """The line moved 6 in onto its paint. The raw trace's second reading still lies where the line was, and there is paint there too."""
    old, new = np.array([[10, 6], [10, 34.]]), np.array([[10.5, 10], [10.5, 28.]])
    out = refine(dict(marks=[mark('moved', new)]), Lot().paint(old).paint(new).decide(), drone=[raw('old copy', old), raw('its stroke', new)])
    beside = [m for m in out['marks'][1:] if 11 < np.mean(np.array(m['ground_ft'])[:, 1]) < 27]
    assert not beside and out['line_keep']['placement_misses'][0]['id'] == 'old copy'


@pytest.mark.parametrize('off_in', [3, 5, 6.5, 9])
def test_a_refused_copy_is_not_joined_back_from_its_two_ends(off_in):
    x = 10+off_in/12
    out = refine(dict(marks=[mark('placed', [[10, 17], [10, 24]])]), Lot().paint([[x, 8], [x, 34]]).decide(), drone=[raw('long', [[x, 8], [x, 34]])])
    for m in out['marks'][1:]:
        y = np.array(m['ground_ft'])[:, 1]
        assert min(y.max(), 24)-max(y.min(), 17) < .1


@pytest.mark.parametrize('off_in', [0, 9])
def test_paint_past_a_corner_or_a_curve_is_a_line_of_its_own(off_in):
    corner = [[10, 10], [10, 28], [19, 28]]
    bow = [[10, 8], [10, 28], *[[18-8*np.cos(a), 28+8*np.sin(a)] for a in np.linspace(.15, np.pi/2, 9)]]
    border = [[10, 10], [10, 30], [22, 30], [22, 10], [10, 10]]
    x = 10-off_in/12
    for p, placed, least in ((corner, [[[x, 10], [x, 28]]], 8), (bow, [[[x, 8], [x, 28]]], 8), (border, [[[x, 10], [x, 30]], [[10, 30], [22, 30]]], 28)):
        out = refine(dict(marks=[mark(f'p{i}', q) for i, q in enumerate(placed)]), Lot().paint(p).decide(), drone=[raw('d', p, kind='zone_edge')])
        assert sum(length(m['ground_ft']) for m in out['marks'][len(placed):]) > least


def chair(at=(0, 0), ids='pqr', **more):
    return [raw(i, np.asarray(p)+at, kind='symbol', group=more.get('group', 'chair')) for i, p in zip(ids, CHAIR)]


def test_a_symbol_is_kept_whole():
    lot = Lot()
    for p in CHAIR:
        lot.paint(p, (200, 90, 30), .4)
    out = refine(dict(marks=[mark('a', [[10, 10], [10, 28]])]), lot.decide(), symbols=chair())
    assert [m['sources'][0]['id'] for m in kept(out, 'arrow or symbol')] == ['p', 'q', 'r']
    assert out['line_keep']['drone_symbols'][0]['verdict'] == 'kept'


def test_an_arrow_is_kept_on_uncertain_ground_and_its_ground_is_opened():
    lot = Lot()
    lot.cls[:, 500:] = GROUND['conditional']
    arrow = [[30, 20], [36, 20], [36, 19], [38, 20.5], [36, 22], [36, 21], [30, 21], [30, 20]]
    cv.fillPoly(lot.im, [np.rint(np.array(arrow)*PX).astype(np.int32)], (225, 225, 225))
    d = lot.decide()
    out = refine(dict(marks=[]), d, symbols=[raw('arrow', arrow, kind='arrow')])
    assert len(out['marks']) == 1 and d.allowed[int(20.5*PX), int(33*PX)] and not d.allowed[int(26*PX), int(33*PX)]


@pytest.mark.parametrize('at, verdict', [((0, 0), 'already placed'), ((2, 2), 'already placed'), ((0, 8), 'already placed, further off')])
def test_a_placed_symbol_is_not_doubled(at, verdict):
    lot = Lot()
    for p in CHAIR:
        lot.paint(p, (200, 90, 30), .4)
    placed = [mark(f'placed{i}', np.asarray(p)+at, 'symbol', layer='aerial') for i, p in enumerate(CHAIR)]
    out = refine(dict(marks=placed), lot.decide(), symbols=chair())
    assert len(out['marks']) == 3 and out['line_keep']['drone_symbols'][0]['verdict'] == verdict


def test_two_symbols_side_by_side_with_one_placed_give_the_other_back():
    lot = Lot()
    for dx in (0, 9):
        for p in CHAIR:
            lot.paint(np.asarray(p)+[dx, 0], (200, 90, 30), .4)
    placed = [mark(f'placed{i}', p, 'symbol', layer='aerial') for i, p in enumerate(CHAIR)]
    out = refine(dict(marks=placed), lot.decide(), symbols=chair()+chair((9, 0), 'xyz', group='next'))
    assert [m['sources'][0]['id'] for m in out['marks'][3:]] == ['x', 'y', 'z']


def look_alike(kind):
    lot, d = Lot(), dict(p=[[30, 20], [33, 20.8], [30, 21.6], [33, 22.4]])
    if kind == 'crack':
        lot.paint(d['p'], (40, 40, 40), .2)
    if kind == 'shadow':
        cv.fillPoly(lot.im, [np.rint(np.array([[29.5, 19.5], [33.5, 19.5], [33.5, 23], [29.5, 23]])*PX).astype(np.int32)], (62, 52, 45))
    if kind == 'curb':                      # light, thin and beside grass
        lot.im[int(21*PX):] = (40, 110, 60)
        d['p'] = [[30, 20.9], [34, 20.9], [34, 21.1], [38, 21.1], [38, 19.9]]
        lot.paint([[20, 21], [50, 21]], (215, 215, 215), .5)
    if kind == 'wheel stop':
        d['p'] = [[30, 20], [36, 20], [36, 20.5], [30, 20.5], [30, 20]]
        lot.paint([[30, 20.25], [36, 20.25]], (80, 200, 235), .5)
    if kind == 'wheel stop on the map':
        lot.paint(d['p'], (80, 200, 235), .4)
        lot.hard[int(19.5*PX):int(23*PX), int(29.5*PX):int(33.5*PX)] = 255
    if kind == 'sign':
        lot.paint(d['p'], (235, 235, 235), .4)
        lot.objects[int(19.5*PX):int(23*PX), int(29.5*PX):int(33.5*PX)] = 255
    if kind == 'grass':
        lot.paint(d['p'], (235, 235, 235), .4)
        lot.cls[:, 500:], lot.lot[:, 500:] = 0, 0
    return lot, [raw('x', d['p'], kind='symbol')]


@pytest.mark.parametrize('kind', ['bare', 'crack', 'shadow', 'curb', 'wheel stop', 'wheel stop on the map', 'sign', 'grass'])
def test_look_alikes_are_refused(kind):
    lot, strokes = look_alike(kind)
    out = refine(dict(marks=[]), lot.decide(), symbols=strokes)
    assert not out['marks'] and out['line_keep']['drone_symbols'][0]['verdict'].startswith('refused')


def test_strokes_of_one_symbol_are_one_unit_and_a_second_reading_is_dropped():
    a, far = chair(), chair((9, 0), 'xyz')
    again = [raw('p2', np.asarray(CHAIR[0])+.05, kind='symbol', group='other tile')]
    assert sorted(sorted(m['id'] for m in u) for u in units(a+far+again)) in ([['p', 'q', 'r'], ['x', 'y', 'z']], [['p2', 'q', 'r'], ['x', 'y', 'z']])


def test_the_copy_test_reads_distance_across_the_line():
    own, off = Copies([mark('a', [[0, 0], [0, 10]])]).read(np.array([[.9, 5], [1.3, 5], [0, 10.5], [0, 11]]), np.array([[1., 0]]*4))
    assert own.tolist() == [0, -1, 0, -1] and off[0] == pytest.approx(.9, abs=.01) and off[2] < .01


def test_dark_blue_paint_is_paint_and_a_closed_wheel_is_a_line():
    ring = [[31.5+1.2*np.cos(a), 21.5+1.2*np.sin(a)] for a in np.linspace(0, 2*np.pi, 25)]
    lot = Lot()
    for p in (ring, *CHAIR[1:]):
        lot.paint(p, (150, 70, 20), .4)
    strokes = [raw(i, p, kind='symbol', group='chair') for i, p in zip('pqr', (ring, *CHAIR[1:]))]
    strokes[0]['ground_ft'][-1] = strokes[0]['ground_ft'][0]
    assert len(refine(dict(marks=[]), lot.decide(), symbols=strokes)['marks']) == 3


def test_a_solid_head_is_compared_with_the_pavement_outside_it():
    lot, k = Lot(), 2.                                              # the same arrow, twice as large in the photo
    solid = np.array([[30, 20.8], [34, 20.8], [34, 20], [36.5, 21.4], [34, 22.8], [34, 22], [30, 22]])
    cv.fillPoly(lot.im, [np.rint((solid-[30, 21.4])*k*PX+[400, 500]).astype(np.int32)], (225, 225, 225))
    path = (np.array([[30.2, 21.4], [36.3, 21.4], [34.2, 20.3], [36.3, 21.4], [34.2, 22.5]])-[30, 21.4])*k+[20, 25]
    assert len(refine(dict(marks=[]), lot.decide(), symbols=[raw('arrow', path, kind='arrow')])['marks']) == 1


def test_one_for_one_leaves_an_exact_pair_alone():
    lot = Lot()
    for dx in (0, 9):
        for p in CHAIR:
            lot.paint(np.asarray(p)+[dx, 0], (200, 90, 30), .4)
    placed = [mark(f'{c}{i}', np.asarray(p)+[dx, 0], 'symbol', group=c, layer='aerial') for c, dx in (('B', 9), ('C', 18)) for i, p in enumerate(CHAIR)]
    out = refine(dict(marks=placed), lot.decide(), symbols=chair()+chair((9, 0), 'xyz', group='next'))
    assert [m['sources'][0]['id'] for m in out['marks'][6:]] == ['p', 'q', 'r']


def test_a_wheel_stop_seen_at_a_flat_angle_is_still_too_narrow():
    lot, box = Lot(), [[30, 20], [36, 20], [36, 21.3], [30, 21.3], [30, 20]]
    cv.fillPoly(lot.im, [np.rint(np.array(box)*PX).astype(np.int32)], (80, 200, 235))
    flat = lambda q: np.full(len(q), 1/np.tan(np.radians(25)))
    out = refine(dict(marks=[]), lot.decide(), symbols=[raw('x', box, kind='symbol')], lean=flat)
    assert not out['marks'] and 'narrow' in out['line_keep']['drone_symbols'][0]['verdict']
    for p in CHAIR:
        lot.paint(np.asarray(p)+[0, 10], (200, 90, 30), .4)
    assert len(refine(dict(marks=[]), lot.decide(), symbols=chair((0, 10)), lean=flat)['marks']) == 3         # a compact figure is no stop


def test_a_placed_arrow_line_keep_refused_does_not_stand_in_the_way():
    lot, arrow = Lot(), np.array([[30, 20], [36, 20], [36, 19], [38, 20.5], [36, 22], [36, 21], [30, 21], [30, 20.]])
    lot.cls[:, 500:] = GROUND['conditional']
    cv.fillPoly(lot.im, [np.rint(arrow*PX).astype(np.int32)], (225, 225, 225))
    out = refine(dict(marks=[mark('aerial', arrow+[0, 5], 'arrow', layer='drone')]), lot.decide(), symbols=[raw('seen', arrow, kind='arrow')])
    assert [m['sources'][0]['id'] for m in out['marks']] == ['seen'] or {m['sources'][0]['id'] for m in out['marks']} == {'aerial', 'seen'}
    out = refine(dict(marks=[mark('aerial', arrow+[0, 2.9], 'arrow', layer='drone')]), lot.decide(), symbols=[raw('seen', arrow, kind='arrow')])
    assert [m['sources'][0]['id'] for m in out['marks']] == ['seen']


def test_a_loose_shaft_and_its_head_are_one_arrow_and_a_second_reading_is_dropped():
    shaft, head = [[30, 20], [34, 20]], [[34.8, 18.8], [36.8, 20], [34.8, 21.2]]
    lot = Lot().paint(shaft, (225, 225, 225), .5).paint(head, (225, 225, 225), .5)
    strokes = [raw('shaft', shaft, kind='arrow', group='shaft'), raw('head', head, kind='arrow', group='head')]
    assert len(refine(dict(marks=[]), lot.decide(), symbols=strokes)['marks']) == 2
    again = [raw(m['id']+'2', np.array(m['ground_ft'])+[.2, .2], kind='arrow', group=m['id']+'2') for m in strokes]
    assert len(refine(dict(marks=[]), lot.decide(), symbols=strokes+again)['marks']) == 2


def test_a_kept_symbol_may_be_painted_as_a_full_figure_on_uncertain_ground():
    lot = Lot()
    lot.cls[:, 500:] = GROUND['conditional']
    for p in CHAIR:
        lot.paint(p, (200, 90, 30), .4)
    d = lot.decide()
    refine(dict(marks=[]), d, symbols=chair())
    assert d.allowed[int(20.2*PX):int(22.8*PX), int(31*PX):int(32*PX)].all() and not d.allowed[int(26*PX), int(31*PX)]


@pytest.mark.parametrize('off_in, turn', [(4, 12), (9, 12), (9, 18)])
def test_paint_past_a_gentle_bend_is_a_line_of_its_own(off_in, turn):
    far = [10+14*np.sin(np.radians(turn)), 32+14*np.cos(np.radians(turn))]
    p = [[10, 10], [10, 32], far]
    out = refine(dict(marks=[mark('placed', [[10-off_in/12, 10], [10-off_in/12, 32]])]), Lot().paint(p).decide(), drone=[raw('d', p)])
    assert sum(length(m['ground_ft']) for m in out['marks'][1:]) > 9
    assert not [m for m in out['marks'][1:] if np.mean(np.array(m['ground_ft'])[:, 1]) < 31]


def test_an_arrow_read_twice_under_two_names_is_drawn_once():
    lot, arrow = Lot(), np.array([[30, 20], [36, 20], [36, 19], [38, 20.5], [36, 22], [36, 21], [30, 21], [30, 20.]])
    cv.fillPoly(lot.im, [np.rint(arrow*PX).astype(np.int32)], (225, 225, 225))
    other = [raw('named otherwise', arrow+.1, kind='symbol', group='t2'), raw('centre', [[30.5, 20.5], [37, 20.5]], kind='arrow', group='t3')]
    out = refine(dict(marks=[]), lot.decide(), symbols=[raw('arrow', arrow, kind='arrow', group='t1')]+other)
    assert [m['sources'][0]['id'] for m in out['marks']] == ['arrow']


@pytest.mark.parametrize('off', [.2, .3, .45])
def test_a_symbol_read_twice_is_drawn_once(off):
    lot = Lot()
    for p in CHAIR:
        lot.paint(p, (200, 90, 30), .4)
    assert len(refine(dict(marks=[]), lot.decide(), symbols=chair()+chair((off, 0), 'xyz', group='t2'))['marks']) == 3


def test_a_placed_arrow_that_is_mostly_painted_is_not_removed_for_a_new_symbol():
    lot, arrow = Lot(), np.array([[22, 20], [27, 20], [27, 19], [29, 20.5], [27, 22], [27, 21], [22, 21], [22, 20.]])
    lot.cls[:, 565:] = GROUND['conditional']
    for p in CHAIR:
        lot.paint(np.asarray(p)+[1, 0], (200, 90, 30), .4)
    placed = dict(marks=[mark('worn', arrow, 'arrow')])
    assert any(m['sources'][0]['id'] == 'worn' for m in refine(placed, lot.decide(), symbols=chair((1, 0)))['marks'])


def test_yellow_paint_on_pale_concrete_is_paint():
    lot = Lot()
    lot.im = np.clip(lot.im.astype(int)+90, 0, 255).astype(np.uint8)
    for p in CHAIR:
        lot.paint(p, (60, 180, 215), .4)
    assert len(refine(dict(marks=[]), lot.decide(), symbols=chair())['marks']) == 3
