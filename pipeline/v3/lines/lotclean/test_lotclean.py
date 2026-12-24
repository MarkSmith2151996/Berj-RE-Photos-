"""The four RE-120 rules on small made-up scenes, and the module's own checks. No client pixels."""
from __future__ import annotations

from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'steps'))
import keep  # noqa: E402

from pipeline.v3.lines.lotclean import __main__ as lotclean  # noqa: E402

H, W = 420, 700


def noise(level, seed=1, shape=(H, W)):
    return np.clip(np.random.default_rng(seed).normal(level, 3, shape), 0, 255)


def test_only_a_vehicle_on_a_building_is_left_alone():
    item = dict(decision='remove', ground='building')
    assert keep.stands(dict(item, kind='vehicle'), True)
    for kind in ('person', 'object', '', None):
        assert not keep.stands(dict(item, kind=kind), True)
    assert not keep.stands(item, True)                                     # no kind recorded: a removal
    assert not keep.stands(dict(item, kind='vehicle', ground='lot'), True)
    assert keep.stands(dict(item, kind='person'), None)                    # switch off: the old rule


def wall_scene(door=None):
    """a wall of the lot's own brightness above a lot, and a car that hides where they meet"""
    lab = np.zeros((H, W, 3), np.float32)
    lab[..., 0], lab[..., 1:] = noise(110), 128
    lab[:200, :, 1], lab[:200, :, 2] = 145, 142                            # brick: same brightness, other colour
    if door:
        lab[90:200, 300:380] = door
    picture = cv.cvtColor(lab.clip(0, 255).astype(np.uint8), cv.COLOR_LAB2BGR)
    lot, body = np.zeros((H, W), bool), np.zeros((H, W), bool)
    lot[200:] = True
    body[120:300, 220:480] = True
    lot |= body                                                            # the outline runs round the car
    return picture, lot, body


def test_ground_behind_a_car_is_split_by_colour_not_brightness():
    picture, lot, body = wall_scene()
    out = keep.behind(picture, lot, np.zeros_like(lot), body, np.zeros_like(lot))
    assert out[130:195, 230:470].mean() > .97 and out[206:295, 230:470].mean() < .03


def test_a_door_seen_only_behind_the_car_is_not_lot():
    picture, lot, body = wall_scene(door=(60, 128, 126))
    out = keep.behind(picture, lot, np.zeros_like(lot), body, np.zeros_like(lot))
    assert out[130:195, 305:375].mean() > .95 and out[210:295, 230:470].mean() < .05


def test_half_width_survives_a_sparse_layer():
    layer = np.zeros((1440, 300), bool)
    assert np.isfinite(keep.halfwidth(layer, 1440)).all()
    for y in range(20, 1440, 60):
        layer[y:y+3, 40:49] = True
    assert np.isfinite(keep.halfwidth(layer, 1440)).all()


def stop_scene():
    gb = np.random.default_rng(2).normal(0, 1, (H, W)).astype(np.float32)
    stop = np.zeros((H, W), bool)
    stop[100:124, 150:450] = True
    line, layer = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    cv.line(line, (200, 128), (420, 340), 1, 7)
    cv.line(layer, (190, 118), (420, 340), 1, 7)                           # the layer reaches onto the stop
    gb[stop | (line > 0)] += 30
    return gb, stop, line > 0, layer > 0


def test_line_ends_go_and_the_stop_stays_whole():
    gb, stop, line, layer = stop_scene()
    fix = np.zeros((H, W), bool)
    fix[90:200, 140:460] = True                                            # the named box holds the stop and the line's end
    no, hw = np.zeros((H, W), bool), keep.halfwidth(layer, H)
    seen = keep.strokes(np.zeros_like(gb), gb, 6., 1.5, layer, hw, layer & (gb > 5), no)
    solid, stroke, _ = keep.fixture_or_paint(gb > 9, seen, layer, fix, no, hw, ~no)
    end = line & fix & ~keep.dil(stop, 4)
    assert solid[stop].mean() > .97 and not (stroke & keep.ero(stop, 2)).any() and stroke[end].mean() > .95


def shadow_scene():
    dl = np.random.default_rng(3).normal(0, 1.5, (H, W)).astype(np.float32)
    body, shadow = np.zeros((H, W), bool), np.zeros((H, W), bool)
    body[120:220, 100:300] = True
    shadow[150:230, 290:380] = True
    dl[shadow] -= 30
    return dl, body, shadow


def test_the_end_of_a_car_shadow_is_taken():
    dl, body, shadow = shadow_scene()
    end = cv.fillPoly(np.zeros((H, W), np.uint8), [np.array([[380, 160], [380, 225], [440, 200]])], 1) > 0
    dl[end & ~shadow] -= 30
    out = keep.tip(dl, 3., shadow, body, np.zeros_like(body), np.zeros_like(body))
    assert out[end & ~shadow].mean() > .85


@pytest.mark.parametrize('what', ['stain with a gap', 'pole shadow', 'black drain'])
def test_other_dark_things_stay(what):
    dl, body, shadow = shadow_scene()
    if what == 'stain with a gap':
        dl[170:200, 387:430] -= 25
    elif what == 'pole shadow':
        dl[175:199, 380:640] -= 30
    else:
        dl[170:200, 380:430] -= 70
    assert not keep.tip(dl, 3., shadow, body, np.zeros_like(body), np.zeros_like(body)).any()


def test_only_changed_pixels_come_back_at_the_photos_size():
    day = np.random.default_rng(4).integers(0, 255, (100, 160, 3), dtype=np.uint8)
    big = cv.resize(day, (400, 250), interpolation=cv.INTER_CUBIC)
    new = big.copy()
    new[100:150, 200:260] = 90
    out = lotclean.own_size(new, big, day)
    same = np.ones((100, 160), bool)
    same[39:61, 79:105] = False
    assert (out[same] == day[same]).all() and (out[42:58, 82:102] == 90).all()


def test_a_missing_input_stops_with_its_name(tmp_path, capsys):
    run = tmp_path / 'run'
    run.mkdir()
    args = ['--front', str(run), '--wires', 'w', '--paint', 'p', '--names', 'n', '--out', str(tmp_path / 'out')]
    assert lotclean.main(args) == 1 and 'source.png' in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()
