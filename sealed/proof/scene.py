"""A made-up parking lot, drawn from numbers: two cars, a pole, a sign and a few lines. No client photo is involved.

    .venv/bin/python sealed/proof/scene.py OUT
Writes scene.jpg and scene.png plus the truth the tool checks use: camera, masks, marks, outline, color map.
"""
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, F = 2400, 1600, 1900.
EYE, PITCH = np.array([100., -30., 62.]), np.radians(24)
RIGHT, FORWARD = np.array([1., 0, 0]), np.array([0, np.cos(PITCH), -np.sin(PITCH)])
DOWN = np.cross(FORWARD, RIGHT)


def at(p):
    d = np.asarray(p, float).reshape(-1, 3) - EYE
    z = d @ FORWARD
    return np.c_[W / 2 + F * (d @ RIGHT) / z, H * .5 + F * (d @ DOWN) / z]


def flat(p):
    p = np.asarray(p, float).reshape(-1, 2)
    return at(np.c_[p, np.zeros(len(p))])


def poly(im, pts, color, alpha=1.):
    layer = im.copy()
    cv.fillPoly(layer, [np.round(np.asarray(pts) * 16).astype(np.int32)], color, cv.LINE_AA, 4)
    im[:] = layer if alpha >= 1 else cv.addWeighted(layer, alpha, im, 1 - alpha, 0)


def stroke(a, b, width=1 / 3):
    a, b = np.array(a, float), np.array(b, float)
    n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a) * width / 2
    return flat([a + n, b + n, b - n, a - n])


def box(x, y, w, d, z0, z1, top_in=0.):
    lo = [(x, y, z0), (x + w, y, z0), (x + w, y + d, z0), (x, y + d, z0)]
    hi = [(x + top_in * .2, y + top_in, z1), (x + w - top_in * .2, y + top_in, z1), (x + w - top_in * .2, y + d - top_in, z1), (x + top_in * .2, y + d - top_in, z1)]
    return at(lo), at(hi)


def car(im, body, x, y, color):
    dark = tuple(int(c * .55) for c in color)
    for z0, z1, inset, c1, c2 in ((.8, 3., 0., color, dark), (3., 4.9, 3.4, tuple(int(c * .85) for c in color), (60, 52, 46))):
        lo, hi = box(x + (0 if z0 < 2 else .5), y + (0 if z0 < 2 else 1.5), 6.2 - (0 if z0 < 2 else 1.), 15. - (0 if z0 < 2 else 3.), z0, z1, inset if z0 > 2 else 0)
        for i, j in ((3, 0), (1, 2), (0, 1)):
            face = np.array([lo[i], lo[j], hi[j], hi[i]])
            poly(im, face, c2)
            poly(body, face, 255)
        poly(im, hi, c1)
        poly(body, hi, 255)
    for wx in (x + .1, x + 5.3):
        p = at([(wx, y - .02, 0), (wx + .8, y - .02, 0), (wx + .8, y - .02, 2.1), (wx, y - .02, 2.1)])
        poly(im, p, (22, 22, 22))
        poly(body, p, 255)
    lights = at([(x + .5, y - .01, 2.), (x + 1.6, y - .01, 2.), (x + 1.6, y - .01, 2.6), (x + .5, y - .01, 2.6)])
    poly(im, lights, (60, 60, 210))


def draw(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12)
    im = np.zeros((H, W, 3), np.uint8)
    hz = int(at([[100, 1e6, 0]])[0, 1])
    t = np.linspace(0, 1, max(hz, 1))[:, None, None] if hz > 0 else np.zeros((0, 1, 1))
    im[:max(hz, 0)] = (np.array([150, 105, 88]) * (1 - t) + np.array([120, 160, 226]) * t)
    im[max(hz, 0):] = (58, 104, 82)
    ground = flat([(-400, 172), (600, 172), (600, 1e5), (-400, 1e5)])
    poly(im, np.clip(ground, -1e4, 1e4), (70, 92, 84))
    lot = np.zeros((H, W), np.uint8)
    lot_ft = [(20, 12), (180, 12), (180, 132), (20, 132)]
    poly(im, flat([(12, 4), (188, 4), (188, 140), (12, 140)]), (168, 172, 174))                      # concrete edge
    poly(im, flat(lot_ft), (92, 92, 92))
    poly(lot, flat(lot_ft), 255)
    lot = np.where(lot > 127, 255, 0).astype(np.uint8)
    coarse = cv.resize(rng.normal(0, 1, (H // 40, W // 40)).astype(np.float32), (W, H), interpolation=cv.INTER_CUBIC)
    grain = rng.normal(0, 5, (H, W)).astype(np.float32) + 5 * coarse
    im = np.where((lot > 0)[..., None], np.clip(im + grain[..., None], 0, 255), np.clip(im + .4 * grain[..., None], 0, 255)).astype(np.uint8)
    for start in ((40, 30), (120, 60), (150, 110)):                                                     # cracks
        p = np.array(start, float)
        way = [p.copy()]
        for _ in range(26):
            p += rng.normal((1.1, .5), 1.)
            way.append(p.copy())
        cv.polylines(im, [np.round(flat(np.clip(way, (21, 13), (179, 131)))).astype(np.int32)], False, (62, 62, 62), 2, cv.LINE_AA)
    poly(im, flat([(96, 22), (102, 22), (102, 27), (96, 27)]), (74, 74, 76))                            # an old patch
    marks, paint = [], np.zeros((H, W), np.uint8)
    yellow, blue = (92, 176, 206), (160, 104, 52)

    def mark(name, a, b, color, bgr, group):
        marks.append(dict(id=name, kind='line', color=color, pts=[list(map(float, a)), list(map(float, b))], group=group))
        poly(im, stroke(a, b), bgr, .82)
        poly(paint, stroke(a, b), 255)
    for i in range(14):
        mark(f'n{i}', (34 + 9 * i, 100), (34 + 9 * i, 118), 'yellow', yellow, 'north')
    for i in range(12):
        mark(f's{i}', (43 + 9 * i, 40), (43 + 9 * i, 58), 'yellow', yellow, 'south')
    for k in range(6):                                                                                  # one striped aisle
        mark(f'h{k}', (151, 102 + 2.8 * k), (157, 105 + 2.8 * k), 'blue', blue, 'aisle')
    for a, b, n in (((151, 100), (151, 118), 'e0'), ((157, 100), (157, 118), 'e1')):
        mark(n, a, b, 'blue', blue, 'aisle')
    building = np.zeros((H, W), np.uint8)
    lo, hi = box(30, 142, 140, 30, 0, 17)
    for face, color in ((np.array([lo[0], lo[1], hi[1], hi[0]]), (128, 150, 176)), (hi, (112, 116, 120))):
        poly(im, face, color)
        poly(building, face, 255)
    for i in range(9):
        x = 36 + i * 15
        for x0, x1, z0, z1, c in ((x, x + 10, 1.5, 9.5, (96, 186, 236)), (x + 4.9, x + 5.1, 1.5, 9.5, (52, 52, 54))):
            poly(im, at([(x0, 141.9, z0), (x1, 141.9, z0), (x1, 141.9, z1), (x0, 141.9, z1)]), c)
    sign = Image.fromarray(im[..., ::-1].copy())
    d = ImageDraw.Draw(sign)
    a, b = at([(78, 141.8, 15.5)])[0], at([(122, 141.8, 11)])[0]
    d.rectangle([*a, *b], fill=(140, 34, 30))
    d.text(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), 'CORNER MARKET', fill=(250, 236, 200), anchor='mm', font=ImageFont.load_default(34))
    im = np.asarray(sign)[..., ::-1].copy()
    body, shadows, fixed = (np.zeros((H, W), np.uint8) for _ in range(3))
    for x, y in ((62.5, 41.5), (98.5, 101)):
        s = flat([(x - .5, y - .5), (x + 6.4, y - .5), (x + 10.5, y + 2), (x + 10.5, y + 16), (x + 4, y + 16)])
        poly(im, s, (34, 32, 34), .6)
        poly(shadows, s, 255)
    s = flat([(130, 76), (131, 76), (152, 88), (151, 89)])
    poly(im, s, (40, 38, 40), .5)
    car(im, body, 98.5, 101, (48, 52, 178))
    car(im, body, 62.5, 41.5, (196, 190, 184))
    for pts, c in ((np.array(box(129.2, 75.2, 2.6, 2.6, 0, 2.4)[0]), (160, 164, 166)), ):
        poly(im, pts, c)
    base_lo, base_hi = box(129.2, 75.2, 2.6, 2.6, 0, 2.4)
    for face in (np.array([base_lo[0], base_lo[1], base_hi[1], base_hi[0]]), base_hi):
        poly(im, face, (158, 162, 166))
        poly(fixed, face, 255)
    p, q = at([(130.5, 76.5, 2.4)])[0], at([(130.5, 76.5, 27)])[0]
    for target, color in ((im, (70, 72, 76)), (fixed, 255)):
        cv.line(target, tuple(np.round(p).astype(int).tolist()), tuple(np.round(q).astype(int).tolist()), color, 9, cv.LINE_AA)
        cv.line(target, tuple(np.round(q).astype(int).tolist()), tuple(np.round(q + [46, 5]).astype(int).tolist()), color, 9, cv.LINE_AA)
    glow = np.zeros((H, W), np.float32)
    cv.circle(glow, tuple(np.round(q + [46, 8]).astype(int).tolist()), 16, 1., -1)
    lit = np.zeros((H, W), np.float32)
    cv.fillPoly(lit, [np.round(flat([(130 + 17 * np.cos(v), 74 + 17 * np.sin(v)) for v in np.linspace(0, 6.28, 50)])).astype(np.int32)], 1.)
    light = cv.GaussianBlur(glow, (0, 0), 5) * 1.6 + .42 * cv.GaussianBlur(lit, (0, 0), 60)
    im = np.clip(im * np.array([.84, .78, .74]) + light[..., None] * np.array([70, 150, 215]), 0, 255)
    im = cv.GaussianBlur(np.clip(im + rng.normal(0, 1.6, im.shape), 0, 255).astype(np.uint8), (0, 0), .7)
    binary = lambda m: np.where(m > 127, 255, 0).astype(np.uint8)
    body, shadows, fixed, building, paint = map(binary, (body, shadows, fixed, building, paint))
    cv.imwrite(str(out / 'scene.png'), im)
    cv.imwrite(str(out / 'scene.jpg'), im, [cv.IMWRITE_JPEG_QUALITY, 96])
    colors = np.zeros((H, W, 3), np.uint8)
    grass = im.shape and np.ones((H, W), bool)
    colors[grass] = (0, 255, 0)
    colors[:max(hz, 0)] = 0
    ring = np.zeros((H, W), np.uint8)
    poly(ring, flat([(12, 4), (188, 4), (188, 140), (12, 140)]), 255)
    colors[ring > 127] = (255, 255, 0)
    colors[lot > 0] = (255, 0, 255)
    colors[building > 0] = (0, 255, 255)
    for name, m in dict(lot=np.where(building > 0, 0, lot).astype(np.uint8), cars=body, shadows=shadows, fixed=fixed, building=building, paint=paint, colors=colors,
                        gone=cv.dilate(body | shadows, np.ones((15, 15), np.uint8))).items():
        cv.imwrite(str(out / f'{name}.png'), m)
    pts = np.array([(20, 12), (180, 12), (180, 132), (20, 132)], np.float32)
    ground_to_photo = cv.getPerspectiveTransform(pts, flat(pts).astype(np.float32)).tolist()
    (out / 'camera.json').write_text(json.dumps(dict(placement=dict(ground_to_photo=ground_to_photo, camera=dict(focal_px=F, pitch_deg=-24., roll_deg=0., height_ft=62.)))))
    (out / 'marks.json').write_text(json.dumps(dict(frame='ground feet', ground_to_photo=ground_to_photo, marks=marks), indent=1))


if __name__ == '__main__':
    draw(Path(sys.argv[1]))
