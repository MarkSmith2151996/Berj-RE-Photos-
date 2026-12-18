"""Finder tests on a drawn scene (no photo, no detector, no OCR: detections and words are given).

    PYTHONPATH=. .venv/bin/python -m unittest pipeline.v3.finder.test_finder -v
"""
from __future__ import annotations

import unittest

import cv2 as cv
import numpy as np

from .analyze import analyze
from .common import grow_box
from .plant import _brick
from .scene import Pair
from .settings import load

W, H = 1536, 1024
WALL = (260, 560)          # facade rows
LAMP = (1065, 380)         # lamp head centre (in front of the wall, between two windows)
POLE_X = 1065
BOX = (300, 500, 352, 560)  # a vending box against the wall
CAR = (620, 700, 860, 820)
SIGN = (560, 266, 980, 322)
WORD = 'MARKET'


def _noise(seed: int, sigma: float) -> np.ndarray:
    g = np.random.default_rng(seed).normal(0, 1, (H, W)).astype(np.float32)
    return cv.GaussianBlur(g, (0, 0), sigma)


def scene(daylight: bool, car: bool = True, lamp: bool = True) -> tuple[np.ndarray, dict]:
    """A small plaza: sky, a brick facade with windows and a lit sign, a lamp on a pole, a vending
    box, open pavement and (optionally) a parked car. The same layout lit as dusk or daylight."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:WALL[0]] = (235, 200, 150)
    # facade: brick courses
    img[WALL[0]:WALL[1]] = _brick(WALL[1] - WALL[0], W, 1.6, 1.0)
    for x in range(80, W - 120, 260):          # windows with a light frame
        img[336:456, x - 4:x + 154] = (150, 150, 150)
        img[340:452, x:x + 150] = (45, 42, 40) if daylight else (120, 200, 250)   # lit glass at dusk is warm
        img[340:452, x + 73:x + 77] = (150, 150, 150)
    # sign fascia with white letters
    img[SIGN[1]:SIGN[3], SIGN[0]:SIGN[2]] = (50, 50, 50)
    cv.putText(img, WORD, (SIGN[0] + 22, SIGN[3] - 10), cv.FONT_HERSHEY_SIMPLEX, 1.6, (245, 245, 245), 5, cv.LINE_AA)
    # pavement with grain
    pav = np.clip(120 + 10 * _noise(3, 1.2)[WALL[1]:], 0, 255).astype(np.uint8)
    img[WALL[1]:] = pav[..., None]
    img[WALL[1]:WALL[1] + 30] = (175, 178, 182)       # sidewalk
    # vending box
    x0, y0, x1, y1 = BOX
    img[y0:y1, x0:x1] = (200, 120, 30)
    img[y0 + 10:y1 - 20, x0 + 8:x1 - 8] = (235, 235, 235)
    # pole and lamp head
    cv.line(img, (POLE_X, LAMP[1]), (POLE_X, 760), (35, 35, 35), 7)
    if lamp:
        cv.rectangle(img, (LAMP[0] - 14, LAMP[1] - 8), (LAMP[0] + 14, LAMP[1] + 4), (60, 60, 60), -1)
        if not daylight:
            cv.circle(img, (LAMP[0], LAMP[1] + 4), 7, (255, 255, 255), -1)
    # car
    if car:
        x0, y0, x1, y1 = CAR
        cv.rectangle(img, (x0, y0 + 30), (x1, y1 - 20), (40, 40, 160), -1)
        cv.rectangle(img, (x0 + 50, y0), (x1 - 50, y0 + 40), (60, 60, 60), -1)
        for cx in (x0 + 45, x1 - 45):
            cv.circle(img, (cx, y1 - 20), 18, (20, 20, 20), -1)
    img = np.clip(img.astype(np.float32) + 3 * _noise(7, 0.8)[..., None], 0, 255)
    if not daylight:   # dusk: darker and warmer, lights stay bright
        lin = (img / 255) ** 2.2 * np.array([0.25, 0.3, 0.45])
        dusk = (lin ** (1 / 2.2)) * 255
        lit = (img.max(axis=2) >= 244)
        dusk[lit] = img[lit]
        win = np.zeros((H, W), bool)
        for x in range(80, W - 120, 260):
            win[340:452, x:x + 150] = True
        dusk[win] = img[win]
        img = dusk
    det = dict(cls='car', conf=0.9, box=list(CAR),
               polygon=[[CAR[0], CAR[1]], [CAR[2], CAR[1]], [CAR[2], CAR[3]], [CAR[0], CAR[3]]])
    return np.clip(img, 0, 255).astype(np.uint8), det


def words() -> list[dict]:
    (tw, th), _ = cv.getTextSize(WORD, cv.FONT_HERSHEY_SIMPLEX, 1.6, 5)
    return [dict(text=WORD, conf=95.0, box=[SIGN[0] + 20, SIGN[3] - 12 - th, SIGN[0] + 24 + tw, SIGN[3] - 6])]


def run(O, F, det_o=(), det_f=(), wo=(), wf=()) -> dict:
    s = load(None)
    pair = Pair(O, F, np.ones(O.shape[:2], bool), s)
    return analyze(pair, list(det_o), list(det_f), list(wo), list(wf))


def on(findings, box, classes=None, pad=6):
    b = grow_box(box, pad, (H, W))
    hit = [f for f in findings if not (f['box'][2] <= b[0] or b[2] <= f['box'][0] or f['box'][3] <= b[1] or b[3] <= f['box'][1])]
    return [f for f in hit if classes is None or f['cls'] in classes]


class FinderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.O, cls.det = scene(daylight=False)
        cls.F, _ = scene(daylight=True, car=False)       # the wanted edit: relit, car removed cleanly
        cls.base = run(cls.O, cls.F, [cls.det], [], words(), words())

    def test_clean_car_removal_not_flagged(self):
        self.assertEqual(on(self.base['findings'], CAR), [], 'a cleanly removed car must not be a finding')
        self.assertTrue(any(o['cls'] == 'car' for o in self.base['intended']['removed']),
                        'the removed car is listed as an intended change')

    def test_relighting_alone_not_flagged(self):
        F, _ = scene(daylight=True, car=True)
        res = run(self.O, F, [self.det], [self.det], words(), words())
        damage = [f for f in res['findings'] if f['severity'] in ('high', 'medium')]
        self.assertEqual(damage, [], f'relighting alone gave {[(f["cls"], f["kind"], f["box"]) for f in damage]}')

    def test_lost_lamp_head_found(self):
        F = self.F.copy()
        x, y = LAMP
        F[y - 16:y + 12, x - 22:x + 22] = cv.inpaint(F, np.pad(np.ones((28, 44), np.uint8),
                                                                ((y - 16, H - y - 12), (x - 22, W - x - 22))), 5,
                                                     cv.INPAINT_TELEA)[y - 16:y + 12, x - 22:x + 22]
        res = run(self.O, F, [self.det], [], words(), words())
        self.assertTrue(on(res['findings'], (x - 14, y - 8, x + 14, y + 8), {'lost'}), 'erased lamp head not found')

    def test_brick_patch_flagged_invented(self):
        F = self.F.copy()
        x0, y0, x1, y1 = BOX
        F[y0 - 8:y1, x0 - 10:x1 + 10] = _brick(y1 - y0 + 8, x1 - x0 + 20, 0.75, 1.0)
        res = run(self.O, F, [self.det], [], words(), words())
        self.assertTrue(on(res['findings'], BOX, {'invented'}), 'brick pasted over the box is not flagged as invented')

    def test_changed_letter_flagged(self):
        F, _ = scene(daylight=True, car=False)
        wb = words()[0]['box']
        gw = (wb[2] - wb[0]) / len(WORD)
        g = [int(wb[0] + 2 * gw), wb[1], int(wb[0] + 3 * gw), wb[3]]      # the R
        F[g[1]:g[3], g[0]:g[2]] = (50, 50, 50)
        cv.putText(F, 'X', (g[0] + 2, SIGN[3] - 10), cv.FONT_HERSHEY_SIMPLEX, 1.6, (245, 245, 245), 5, cv.LINE_AA)
        res = run(self.O, F, [self.det], [], words(), words())
        hits = on(res['findings'], g, {'invented'})
        self.assertTrue(hits, 'changed letter not flagged')


if __name__ == '__main__':
    unittest.main()
