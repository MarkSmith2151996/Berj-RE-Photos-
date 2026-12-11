"""Standalone screenshot-space renderer: no property-specific decisions."""
import argparse
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

COLORS = {'white': (235, 245, 255), 'yellow': (25, 222, 255), 'blue': (255, 205, 45)}


def clip(zone):
    p = Polygon(zone['polygon'], zone.get('holes', []))
    if not p.is_valid or p.is_empty:
        raise ValueError(f"Invalid polygon: {zone['id']}")
    return p


def stripes(poly, grid):
    """Clip n·p = phase + k*pitch, for d=(cos angle,sin angle), n=(-dy,dx)."""
    angle, pitch, phase = (float(grid[k]) for k in ('angle_deg', 'pitch_px', 'phase_px'))
    if not all(map(math.isfinite, (angle, pitch, phase))) or pitch <= 0:
        raise ValueError('Invalid grid')
    d = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    n = np.array([-d[1], d[0]])
    x, y, X, Y = poly.bounds
    corners = np.array([[x,y],[x,Y],[X,y],[X,Y]])
    u, v = corners @ d, corners @ n
    lo, hi = math.ceil((v.min()-phase)/pitch), math.floor((v.max()-phase)/pitch)
    if hi-lo > 10000:
        raise ValueError('Grid too dense')
    for k in range(lo, hi+1):
        o = n*(phase+k*pitch)
        hit = poly.intersection(LineString([o+d*(u.min()-1), o+d*(u.max()+1)]))
        for line in getattr(hit, 'geoms', (hit,)):
            if line.geom_type == 'LineString' and line.length > 0:
                yield list(line.coords)


def paint(geometry):
    """Return explicit strokes, then generated stripe centrelines and owning zone IDs."""
    zones = {z['id']: z for z in geometry.get('zones', [])}
    for stroke in geometry.get('lines', []):
        yield ('stripes' if stroke.get('kind') == 'stripe' else 'lines'), stroke.get('color','white'), stroke['points'], stroke.get('zone')
    for grid in geometry.get('grids', []):
        selected = [zones[name] for name in grid['zones']]
        # A grid clips against the union exactly once; shared polygon boundaries are not paint.
        if selected:
            for line in stripes(unary_union([clip(z) for z in selected]), grid):
                yield 'stripes', grid.get('color', selected[0].get('color','blue')), line, selected[0]['id']


def boost(image):
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    hsv[:,:,1] = np.clip(hsv[:,:,1].astype(float)*2.6, 0, 255).astype(np.uint8)
    return cv.cvtColor(hsv, cv.COLOR_HSV2BGR)


def render(image, geometry, view='full', vectors=False):
    canvas = np.full_like(image, 36) if vectors else image.copy()

    def draw(points, color, closed=False):
        pts = np.round(np.asarray(points, dtype=float)*16).astype(np.int32)
        cv.polylines(canvas,[pts],closed,COLORS.get(color,COLORS['white']),1,cv.LINE_AA,4)

    if view == 'shapes':
        for z in geometry.get('zones', []):
            clip(z)
            for ring in [z['polygon'], *z.get('holes', [])]:
                draw(ring,z.get('color','blue'),True)
    else:
        # Preserve full-composite order regardless of how views separate physical stripes.
        for layer, color, points, _ in paint(geometry):
            if view in ('full', layer):
                draw(points,color)
    return canvas


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('geometry', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--view', choices=['full','shapes','lines','stripes'], default='full')
    parser.add_argument('--vectors', action='store_true')
    args = parser.parse_args()
    if not cv.imwrite(str(args.out), render(cv.imread(str(args.image)), json.loads(args.geometry.read_text()), args.view, args.vectors)):
        raise SystemExit('Could not write render')
