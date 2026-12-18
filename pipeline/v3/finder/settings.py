"""Every threshold the finder uses, in one place.

Spatial settings are in units (one unit = one pixel of a photo whose long side is 2048 px), so a
setting means the same thing on every photo. Contrast settings are in natural-log luminance
(0.1 is about a 10% brightness step). No setting names a photo, a place, a coordinate or a count.

``CALIBRATION`` records how the values marked "calibrated" were set (RE-091 planted faults on
the practice photos only); they were frozen before any held-out photo ran.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULTS: dict[str, float] = dict(
    # photometry
    log_floor=0.02,            # linear-luminance floor of the log transform
    blind_bright=250,          # max channel at or above this: the original shows no detail (glare)
    blind_dark=10,             # max channel at or below this: the original shows no detail (black)
    # registration
    aligned_shift_px=0.75,     # median tile shift below this: the final is used as is (no resampling)
    # wanted changes (detector on the original)
    detect_tile=1536,
    kept_corr=0.55,            # structure correlation inside an object outline: kept at or above
    removed_corr=0.25,         # removed at or below (between: partly removed)
    envelope_pad=3.0,          # units, plus 12% of the object's size
    shadow_drop=0.25,          # shadow: this much darker (log) than the ground around the object
    # sky (final): blue or white, smooth, connected to the top edge
    sky_smooth=0.0006,
    # edges (lost and invented structure)
    edge_min_len=10.0,         # units
    edge_min_contrast=0.12,    # log step across the edge in the image it comes from
    edge_side=2.0,             # units: side samples for the step
    edge_search=2.0,           # units: how far the matching edge may sit
    edge_keep=0.30,            # calibrated: matched when step >= this * expected step
    edge_gap=6.0,              # units: shortest unsupported run that counts
    edge_cluster=6.0,          # units: runs closer than this are one finding
    edge_in_zone=0.7,          # an edge this much inside a removal zone belongs to the removed object
    # compact objects (lamp heads, drains, vents, posts seen end-on)
    blob_sigmas='1.5,2.5,4,6.5',
    blob_min=0.10,             # log DoG response in the image it comes from
    blob_salience=2.5,         # x the local median response at the same scale
    blob_keep=0.30,            # calibrated
    blob_sharp=0.35,           # edge sharpness: soft blobs (stains, glows, shadows) are not objects
    lamp_present=0.10,         # a lamp head still shows when its box differs this much from its ring
    # detail (smear and invented texture), per tile
    tile=24.0,                 # units
    tile_region=15,            # tiles: window of the regional median ratio
    detail_min=0.0008,         # band energy an original tile needs before its loss can count
    smear_lines=0.03,          # tile share on the original's strong straight edges that makes it structured
    smear_medium=0.004,        # or medium-band energy at least this
    smear_ratio=0.35,          # calibrated: normalised final/original energy below this is smeared
    replace_corr=0.15,         # calibrated: tile structure correlation below this with detail in both: replaced
    redraw_corr=0.85,          # calibrated: small-detail correlation below this (and far below the region) is redrawn
    redraw_corr_lit=0.30,      # calibrated: the same near lit glass and lit walls (darkened glass keeps 0.35+)
    redraw_factor=4.0,         # calibrated: the tile's correlation deficit must exceed the region's by this factor
    drawn_energy=0.25,         # calibrated: a lost object's place keeps at least this share of its texture energy...
    drawn_corr=0.30,           # calibrated: ...in detail that does not follow the original: drawn over (invented)
    ghost_energy=0.25,         # calibrated: a partly removed object keeps this share of its detail energy...
    ghost_tone=0.4,            # calibrated: ...and this share of its tone against the ground: a fragment left behind
    vehicle_conf=0.5,          # calibrated: detector confidence for a kept vehicle among removed ones (else low severity)
    person_conf=0.25,          # calibrated: detector confidence for a person left behind
    invent_ratio=3.0,          # calibrated: normalised ratio above this is invented texture
    invent_min=0.006,          # calibrated: and the final tile's energy must be at least this
    # removal fills
    fill_busy=2.5,             # fill energy over ring energy above this: something was drawn in
    fill_flat=0.35,            # below this (with a textured ring): a flat patch
    ghost_drop=0.12,           # fill this much darker than its ring: a ghost shadow
    ghost_corr=0.35,           # the object's own structure still correlates this much: a ghost
    green_gain=0.12,           # fill this much greener than its ring: grass drawn in
    # seams
    seam_min_len=20.0,         # units
    seam_max_contrast=0.18,    # a seam is a low step between two smooth sides
    seam_smooth=0.0012,
    # text
    text_conf=55,
    text_glyph_iou=0.75,
    text_glyph_drop=0.15,       # calibrated: a glyph below this (with the word otherwise matched) changed
    text_word_iou=0.55,
    # halo
    halo_glow=0.10,            # calibrated: near ring brighter than the far ring by this (log)
    halo_lamp=0.45,            # a lamp still this much brighter than its surroundings is lit
    # ranking
    severity_high=2.0,         # rank score from which a finding is high severity
    severity_medium=1.0,       # and medium (below: low, kept in the list as information)
    review_top=6,
    sheet_top=20,
)

CALIBRATION: dict = dict(
    frozen='2026-12-17 02:05 (RE-091), before any held-out photo ran',
    photos='three practice photos (named in the record file below, not here)',   # planted faults on their real finals
    planted=20, caught=17,
    caught_by_kind={'cut pole': '3/3', 'brick over a box': '2/3 (third found as lost + smeared)',
                    'changed letter': '1/1', 'smeared patch': '3/3', 'added glow': '3/3',
                    'car left behind': '3/3', 'square seam': '2/3 (missed on ribbed siding)',
                    'erased lamp head': '0/1 (the plant landed on a ground speck, not a lamp)',
                    'removed post': 'no site passed the site rules on these photos'},
    harmless=29, harmless_flagged_medium_or_high=5, harmless_flagged_any=7,   # 5: corrected after the freeze (was miscounted as 4); no value changed
    record='/mnt/e/RE-091-private/calibF/plant/calibration.json (outside the repository: client photos)',
    note='Values marked "calibrated" were set from these runs and the earlier trials on the same three photos.',
)


def load(path: Path | None = None) -> dict:
    s = dict(DEFAULTS)
    if path:
        s.update(json.loads(Path(path).read_text()))
    return s
