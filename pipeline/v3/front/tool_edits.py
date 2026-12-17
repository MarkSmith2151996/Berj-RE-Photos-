"""Opt-in masked edits shared by the front and downstream cleanup routes."""
from pathlib import Path

import cv2 as cv
import numpy as np
from ..toolbox.editor import Editor
from . import protect
from .common import dump, mask, px, write, write_mask


def heal(folder, frame, target, donors, ring):
    """Return BGR trial; retain a replayable, bounded scratch recipe and its inputs."""
    if not target.any():
        raise ValueError('empty heal target')
    folder.mkdir(parents=True, exist_ok=True)
    x, y, w, h = cv.boundingRect(target.astype('uint8'))
    cut = np.s_[max(0, y-ring):y+h+ring, max(0, x-ring):x+w+ring]
    paths = {name: folder / f'{name}.png' for name in ('base', 'target', 'donors', 'trial')}
    write(paths['base'], frame[cut])
    write_mask(paths['target'], target[cut])
    write_mask(paths['donors'], (donors & ~target)[cut])
    editor = Editor(paths['base'], folder / 'recipe.jsonl')
    editor.apply('select', mask=paths['target'])
    receipt = editor.apply('heal', same_surface=True, surface_mask=paths['donors'], ring=ring)
    editor.apply('export', output=paths['trial'])
    trial = frame.copy()
    trial[cut] = editor.render()[..., ::-1]
    return trial, receipt['changed']


def surface(frame_masks, hole, blocked, ring):
    """Infer a single surface only if its clean perimeter has unambiguous support."""
    names = ('building', 'water', 'grass', 'concrete', 'street', 'lot')
    labels = np.zeros(hole.shape, np.uint8)
    for i in reversed(range(len(names))):
        labels[frame_masks[names[i]]] = i + 1
    if not hole.any():
        raise ValueError('empty surface probe')
    dist = cv.distanceTransform((~hole).astype('uint8'), cv.DIST_L2, 5)
    clean = ~blocked & (labels != 0)
    belt = clean & (dist > 0) & (dist <= max(3, ring // 4))
    count = np.bincount(labels[belt], minlength=len(names)+1)
    i = int(count.argmax())
    if not i or count[i] < 24 or count[i] < .90 * belt.sum() or names[i-1] not in ('lot', 'street', 'grass'):
        raise ValueError('nearby surface is ambiguous or needs a separately traced donor mask')
    return clean & (labels == i), names[i-1]


def decor_mask(protected, removal, paint):
    return protected & ~removal & ~paint


def restore(run, folder, stack, base, protected, removed, paint):
    """Compare inside protected outlines; never copy daylight within removal or paint."""
    root = folder / 'fixture-toolbox'
    root.mkdir(exist_ok=True)
    allowed = decor_mask(protected, removed, paint)
    selection = protect.damaged(stack.frame, base, allowed, shift=0)
    # Keep a separate count of overlap damage; the original there is not a safe donor.
    overlap = protect.damaged(stack.frame, base, protected & removed, shift=0)
    info = dict(restored_pixels=int(selection.sum()), removed_overlap_held=int(overlap.sum()))
    if selection.any():
        write(root / 'base.png', stack.frame)
        write_mask(root / 'selection.png', selection)
        ed = Editor(root / 'base.png', root / 'recipe.jsonl')
        ed.apply('add', path=run.base, reference=True, name='daylight')
        ed.apply('select', mask=root / 'selection.png')
        ed.apply('history_brush', source='daylight', name='Verified fixture outline')
        ed.apply('export', output=root / 'trial.png')
        stack.add('Toolbox - daylight fixture repair', ed.render()[..., ::-1], selection.astype('uint8') * 255)
    write_mask(root / 'held-overlap.png', overlap)
    dump(root / 'restore.json', info)
    return info


def trash_heal(a, row, folder, current, occupied, allowed, locked):
    """Require a traced full-frame same-material mask for copy replacements."""
    entry = row.get('surface_mask')
    if not entry:
        raise ValueError('heal copy route requires a target surface_mask')
    material = mask(Path(a.targets).parent / entry)
    if material.shape != allowed.shape:
        raise ValueError('surface_mask differs from registered image frame')
    l, t, r, b = row['box']
    target = np.zeros(allowed.shape, bool)
    target[t:b, l:r] = allowed[t:b, l:r] & material[t:b, l:r]
    ring = max(2 * max(r-l, b-t), px(32, current.shape[1] / 5280, 12))
    trial, changed = heal(folder / 'toolbox', current, target, material & ~occupied & ~locked, ring)
    return trial[t:b, l:r], dict(method='heal', recipe=str(folder / 'toolbox' / 'recipe.jsonl'),
                                proposed_pixels=changed)
