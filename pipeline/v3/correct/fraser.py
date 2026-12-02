"""Fraser native-frame inputs and independently picked V1 stripe anchors."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .checks import dilate, sl

SHARED = Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals')
FRAME = (3956, 5280)
V1 = Path(__file__).resolve().parents[3] / 'review/RE-002/V1.png'


def read(path, gray=False):
    im = cv.imread(str(path), cv.IMREAD_GRAYSCALE if gray else cv.IMREAD_COLOR)
    if im is None:
        raise ValueError(f'Could not read {path}')
    return im


def data(path):
    return json.loads(path.read_text())


def bounds(mask, pad=0):
    x, y, w, h = cv.boundingRect(mask.astype(np.uint8))
    if not w:
        raise ValueError('Empty mask')
    return max(0, x-pad), max(0, y-pad), min(mask.shape[1], x+w+pad), min(mask.shape[0], y+h+pad)


def polygon(canvas, points):
    cv.fillPoly(canvas, [np.rint(points).astype(np.int32)], 255)


def inherited_masks(shared, plan):
    """Replay RE-024's keep/fixture adjustments from the archived inputs."""
    folder = shared/'RE-023/masks'
    hard, lot, active, observed = (read(folder/f'{k}.png',True) for k in ('hard','lot','active','observed'))
    initial = hard.copy()
    margin = np.zeros(FRAME,np.uint8)
    for tree in [[(1460,2650),(2298,2901),(2960,3095),(4150,3570),(5279,3857)],
                 [(1460,2672),(2323,2936),(2990,3133),(4150,3628),(5279,3904)]]:
        cv.polylines(margin,[np.int32(tree)],False,255,3)
    s = sl((2210,2785,2775,3025)); hard[s][margin[s]!=0] = 0
    x,y = plan['groups']['truck']['box'][:2]
    hard[y+220:y+609,x+728:x+820] = 0
    for group, polys in [('truck',[[(758,219),(768,218),(778,589),(773,595)],
                                   [(724,208),(742,202),(764,201),(771,207),(770,216),(760,219),(749,212),(723,217)]]),
                         ('foreground',[[(696,444),(716,442),(676,1084),(651,1084)]])]:
        origin = plan['groups'][group]['box'][:2]
        for poly in polys:
            polygon(hard,np.add(poly,origin))
    active[(initial!=0)&(hard==0)&dilate(active,20)] = 255
    scene = shared/'v3/fraser'
    coverage = []
    kept = np.zeros(FRAME,np.uint8)
    for row in data(scene/'round3/decisions.json')['items']:
        i = row['id']
        if str(i) in plan['targets']:
            continue
        mask = read(scene/'round2/lane1'/row['mask'],True)
        if i==70:
            polygon(mask,np.add([(307,185),(310,173),(322,159),(347,147),(366,141),
                (415,139),(440,144),(477,150),(492,157),(500,167),(499,190),
                (491,206),(483,215),(469,219),(456,219),(430,227),(417,231),
                (394,226),(378,218),(350,212),(327,204)],[4760,2510]))
        kept |= mask
        coverage.append(dict(id=i,pixels=cv.countNonZero(mask)))
    active[(hard|kept)!=0] = 0
    return hard,lot,active,observed,kept,coverage


def scene(shared, base):
    a = shared/'RE-023'
    plan = data(a/'plan.json')
    hard, lot, active, observed, kept, coverage = inherited_masks(shared,plan)
    raw = np.zeros(FRAME, np.uint8)
    for k, item in plan['targets'].items():
        raw[sl(item['box'])] |= read(a/f'masks/{k}.png', True)
    # Explicitly preserve the real foreground pole shaft where it crosses #74.
    # Elsewhere the existing fixture outline mask and 31 inventory contours apply.
    foreground = np.zeros(FRAME, np.uint8)
    polygon(foreground, np.array([(232,71),(248,77),(217,505),(201,505)])+[3850,3000])
    # RE-024's source-picked outline covers the front/lower-left corner that
    # the old active mask clipped at the coarse pole/curb protection envelope.
    suv = np.zeros(FRAME, np.uint8)
    polygon(suv, np.array([(824,247),(857,245),(889,248),(912,258),(922,275),
        (915,298),(903,324),(886,348),(866,362),(824,368),(791,353),(793,327),
        (805,295),(813,271)])*2150/1200+[2550,2770])
    suv = dilate(suv, 13)
    hard[suv & (foreground == 0)] = 0
    before = kept != 0
    keep = (hard | kept | foreground) != 0
    # RE-023's raw masks include generous empty fringes. The final active mask
    # is its observed removal support, excluding source-visible fixture pixels.
    hole = ((active != 0) | suv) & ~keep
    rim = dilate((raw != 0) | hole, 14)
    paint = (observed != 0) & ~hole
    # Preserve intact V1 from the box; dry cutout is optional and outside holes.
    wet = np.zeros(FRAME, np.uint8)
    for points in [[(468,194),(512,190),(533,204),(534,218),(507,224),(474,216)],
                   [(541,247),(579,233),(586,219),(650,209),(699,223),(758,239),(832,252),
                    (837,304),(807,322),(741,317),(699,315),(642,306),(590,303),(543,283)],
                   [(906,299),(975,312),(1014,320),(1082,328),(1106,348),(1108,379),
                    (1076,399),(1025,376),(994,370),(943,352),(901,331)]]:
        polygon(wet, np.array(points)*2150/1200+[2550,2770])
    # Dry variant is bounded to measured wet regions; actual overlap with #74 is held.
    wet = (wet != 0) & ~dilate(hole, 4) & ~keep
    road = np.zeros(FRAME, np.uint8)
    polygon(road, [(3150,3060),(4890,3470),(4860,3550),(3030,3200)])
    return dict(plan=plan, keep=keep, keep_inventory=coverage, kept_body_pixels=int(before.sum()),
                hole=hole, rim=rim, paint=paint, wet=wet, pavement=(lot | road) != 0)


def starter_marks():
    c = dict(center_rows=(2080,2080,2970,2750),truck_hatch=(2180,2660,2900,3140),
             puddle=(3330,3040,4120,3385),right_white_car=(4760,2510,5280,2820),
             left_patch_blocks=(170,2100,810,2580),top_patch_blocks=(1230,2050,2180,2290))
    return [
        dict(id='center-row', box=c['center_rows'], note='Faint or missing stalls; soft or blotchy pavement and dark spots.'),
        dict(id='truck-hatch', box=c['truck_hatch'], note='Patchy hatch and smeared displaced paint.'),
        dict(id='savvy-74', box=(3951, 3121, 4276, 3512), note='Red/dark remnants, gray patch, curb and wire discontinuities, smooth asphalt.'),
        dict(id='wet-pavement', box=c['puddle'], note='Keep wet pavement in default; dry alternative is refresh-only.'),
        dict(id='white-70', box=c['right_white_car'], note='Compare full removal against keeping #70 with its occluded corner reconstructed.'),
        dict(id='blue-halo', box=(2340, 2345, 2610, 2485), note='Blue pickup halo; keep real pole and any retained vehicle pixels.'),
        dict(id='cart-corrals', box=(2900, 2080, 4130, 2700), note='Ghosted cart corrals; restore fixed fixtures and inspect removal remnants.'),
        dict(id='left-blocks', box=c['left_patch_blocks'], note='Light rectangular patch blocks on left.'),
        dict(id='top-blocks', box=c['top_patch_blocks'], note='Light rectangular patch blocks near the lot top.')]


def lines():
    # Endpoints and clean donor intervals were picked on the native V1 crops.
    # These are deliberately local; do not import the rejected aerial fit.
    specs = [
        ('center-west-1', (2080,2080), (305,299),(489,275), (.04,.32)),
        ('center-west-2', (2080,2080), (294,405),(487,378), (.02,.30)),
        ('center-west-3', (2080,2080), (277,443),(485,413), (.05,.32)),
        ('center-west-4', (2080,2080), (268,482),(482,449), (.08,.31)),
        ('center-east-1', (2080,2080), (497,227),(674,194), (.37,.72)),
        ('center-east-2', (2080,2080), (493,257),(674,219), (.66,.91)),
        ('center-east-3', (2080,2080), (486,385),(688,336), (.72,.94)),
        ('center-east-4', (2080,2080), (481,417),(689,369), (.68,.94)),
        ('hatch-top', (2180,2660), (100,272),(608,223), (.03,.16)),
        ('hatch-left-arm', (2180,2660), (101,271),(607,223), (.02,.15)),
    ]
    # Only the source-observed left arm is used; a shared endpoints assumption
    # across the obscured hatch is not reliable. Do not fabricate the apex.
    return [dict(id=k, a=np.add(o,a).tolist(), b=np.add(o,b).tolist(), donor=t)
            for k,o,a,b,t in specs if not k.startswith('hatch')]
