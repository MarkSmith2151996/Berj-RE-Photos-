"""Temporary overhead capture. Pixels live only in a caller-owned temp folder."""
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np

from .site import photo_to_ground, tf

COUNTY = 'https://gis.macombgov.org/arcgis1/rest/services/FLEX2'


def lot_footprint(site, margin_ft=60., cap_ft=650.):
    """A square around the camera GPS that reaches the far lot edge in every direction.

    The recorded compass heading can be tens of degrees off, so the footprint does not
    trust it: only the distance to the far lot edge (from pitch and height) is used.
    """
    g = photo_to_ground(site.base.shape, site.cam)
    cs, _ = cv.findContours(site.lot.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    q = tf(g, np.concatenate(cs)[:, 0])
    q = q[np.isfinite(q).all(axis=1)]
    # Past this distance a stall (18 ft deep) is under a dozen pixels tall in the photo and cannot be
    # checked, so a low or level camera does not ask for an overhead of the whole neighbourhood.
    resolved = float(np.sqrt(site.cam['focal_px'] * site.cam['height_ft'] * 18. / 12.))
    reach = min(cap_ft, resolved + margin_ft, float(np.percentile(np.linalg.norm(q, axis=1), 97)) + margin_ft)
    return [2 * reach, 2 * reach], [0., 0.]


def usable(ref, max_ft=.6, max_blank=.2):
    """Refuse an overhead that cannot show stall lines: outside a county's coverage the tile service
    still answers, with a coarse and mostly empty picture."""
    if ref.ft > max_ft:
        raise ValueError(f'too coarse to see stall lines ({ref.ft:.1f} ft per pixel): outside this source\'s coverage')
    blank = float((ref.image.max(axis=2) < 8).mean())
    if blank > max_blank:
        raise ValueError(f'{round(100 * blank)}% of the picture is empty: outside this source\'s coverage')


def capture(site, work, county_directory=COUNTY):
    """County aerial first, managed-Chrome Google satellite as the backup.

    Writes `overhead.png` and `overhead.json` (to_feet: pixel -> east/north ft from the
    camera GPS) into `work`, which the caller deletes after the run.
    """
    from ..reference import county
    from ..trace.capture import county_large, google_large
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    if site.cam.get('lat') is None:
        raise ValueError('photo has no GPS; pass --center LAT LON')
    size, offset = lot_footprint(site)
    errors = []
    ref = None
    for name in ('county', 'google'):
        try:
            if name == 'county':
                usable(county(county_directory, site.cam['lat'], site.cam['lon'], 60., 60.))   # quick coverage check first
                ref = county_large(county_directory, site.cam['lat'], site.cam['lon'], *size, area_offset_ft=offset)
            else:
                cdp = os.environ.get('LINES_CHROME_CDP')
                if not cdp:
                    raise ValueError('no managed Chrome endpoint (LINES_CHROME_CDP)')
                ref = google_large(cdp, site.cam['lat'], site.cam['lon'], *size, area_offset_ft=offset,
                                   temporary_dir=work / 'subcaptures')
            usable(ref)
            break
        except Exception as exc:  # each source failure is recorded, then the backup is tried
            ref = None
            errors.append(f'{name}: {type(exc).__name__}: {exc}')
    if ref is None:
        raise RuntimeError('no overhead source: ' + '; '.join(errors))
    cv.imwrite(str(work / 'overhead.png'), ref.image)
    meta = dict(to_feet=ref.to_feet.tolist(), pixel_ft=ref.ft, size=list(ref.image.shape[1::-1]),
                source=ref.info.get('source'), footprint_ft=size, offset_ft=offset, errors=errors)
    (work / 'overhead.json').write_text(json.dumps(meta, indent=1))
    return meta
