"""Stages 1-2: record the photo, then the V1 daylight recipe on it.

One generation, registration, Lab detail transfer and the sky blend, all through the
existing tools. Without a per-property look reference the 35% colour push is left out
and the reference image is used for the sky only.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import shutil

import cv2 as cv
from PIL import Image, ImageOps
from PIL.ExifTags import TAGS

from pipeline.codex_images import RECIPE_GENERAL, RECIPE_GENERAL_LIGHTS, call
from pipeline.finish_v2 import finish, grid_regions, quality
from pipeline.process_outputs import register

from .common import Run, SKY_REFERENCE, StageError, dump, image, load, px, session_dir, sha, write


@contextlib.contextmanager
def working_directory(path: Path):
    """Run a block from another directory (the image tool starts its session in the current one)."""
    before = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(before)


def photo(run: Run) -> dict:
    """Copy the photo into the run, decode it once to a lossless upright PNG and record what it is."""
    folder = run.dir('photo')
    copy = folder / ('original' + run.photo.suffix.lower())
    if not copy.exists():
        shutil.copy2(run.photo, copy)
    with Image.open(copy) as im:
        tags = im.getexif()
        exif = {TAGS.get(k, str(k)): str(v)[:200] for k, v in tags.items()}
        try:
            detail = {TAGS.get(k, str(k)): str(v)[:200] for k, v in tags.get_ifd(0x8769).items()}
            gps = bool(tags.get_ifd(0x8825))
        except Exception:  # no Exif sub-directories
            detail, gps = {}, False
        orientation = int(tags.get(0x0112, 1) or 1)
        upright = ImageOps.exif_transpose(im).convert('RGB')
        upright.save(run.source, compress_level=3)
        generator_input = copy
        if orientation != 1:    # the generator must see the frame the pipeline works in
            generator_input = folder / 'upright.jpg'
            upright.save(generator_input, quality=97, subsampling=0)
        info = dict(file=run.photo.name, bytes=copy.stat().st_size, sha256=sha(copy), width=upright.width, height=upright.height,
                    stored_size=list(im.size), orientation=orientation, format=im.format, mode=im.mode,
                    exif={**exif, **detail}, has_gps=gps, generator_input=generator_input.name)
    dump(folder / 'photo.json', info)
    return dict(width=info['width'], height=info['height'], sha256=info['sha256'], orientation=orientation)


RECIPES = dict(general=RECIPE_GENERAL, lights=RECIPE_GENERAL_LIGHTS)


def daylight(run: Run, prompt: str | None = None, reference: Path = SKY_REFERENCE) -> dict:
    folder = run.dir('daylight')
    reference = Path(run.options.get('sky_reference', reference)).resolve()
    if not reference.is_file():
        raise StageError(f'Sky reference missing: {reference}; pass --option sky_reference=/private/reference.jpg')
    name = str(run.options.get('daylight_recipe', 'general'))
    if prompt is None:
        if name not in RECIPES:
            raise StageError(f'daylight_recipe must be one of {sorted(RECIPES)}')
        prompt = RECIPES[name]
    info = load(run.dir('photo') / 'photo.json')
    raw = folder / 'generation' / 'raw.png'
    raw.parent.mkdir(parents=True, exist_ok=True)
    if run.reuse.get('daylight_raw'):
        shutil.copy2(run.reuse['daylight_raw'], raw)
        receipt = dict(accepted=True, replayed=str(run.reuse['daylight_raw']))
    else:
        record = raw.with_suffix('.receipt.json')
        cached = raw.exists() and record.exists() and load(record).get('accepted')
        if not cached and run.left('generation') < 1:      # anything but an accepted receipt launches a session
            raise StageError('generation budget used')
        (raw.parent / 'prompt.txt').write_text(prompt)
        with working_directory(session_dir()):
            receipt = call([run.dir('photo') / info['generator_input'], Path(reference).resolve()], prompt, raw)
        if not receipt['accepted']:
            raise StageError(f'daylight generation not accepted: see {record}')
    with Image.open(raw) as im:
        generated = list(im.size)
    h, w = run.shape
    stretch = (generated[0] / generated[1]) / (w / h)
    registered = folder / 'registered.png'
    # The warp rarely reaches every edge pixel; extend the generation there instead of leaving it black.
    fit = register(run.source, raw, registered, border_mode=cv.BORDER_CONSTANT if run.flag('legacy_border') else cv.BORDER_REPLICATE)
    s = run.s
    radius, sky_sigma = px(17, s, 3), max(2.0, 9 * s)
    # grade_strength 0: the reference supplies the sky only, never a colour target.
    # Branches, wires and spire tips against the sky come from the original, not the generation's soft copy.
    result = finish(run.source, registered, reference, run.base, grade_strength=0.0,
                    radius=radius, sky_sigma=sky_sigma, sky_structure=not run.flag('legacy_sky'),
                    # RE-082 Fix 3 (the sky decided from the original photo) is an option, not the default: after two
                    # rework passes it still left sign halos and treeline rims on photos it was not tuned on.
                    sky_from=str(run.options.get('sky_from', 'generation')))
    original, candidate = image(run.source), image(run.base)
    measured = quality(original, candidate, grid_regions(original.shape))
    report = dict(prompt=prompt, recipe=name, sky_reference=str(reference), colour_push=0.0, generated_size=generated,
                  upscale=w / generated[0], aspect_stretch=round(stretch, 4), registration=fit, finish=result,
                  quality=measured, source_sharpness=float(cv.Laplacian(cv.cvtColor(original, cv.COLOR_BGR2GRAY), cv.CV_64F).var()),
                  receipt={k: receipt.get(k) for k in ('accepted', 'session_id', 'seconds', 'replayed')})
    dump(folder / 'daylight.json', report)
    write(folder / 'generated_upscaled.png', cv.resize(image(raw), (w, h), interpolation=cv.INTER_CUBIC))
    if abs(stretch - 1) > .03 and not run.flag('daylight_accept_aspect'):
        raise StageError(f'the generation came back {generated[0]}x{generated[1]}, a different shape from the photo '
                         f'({w}x{h}); it was registered and written, but part of the frame may be cropped. Look at '
                         '01-daylight/daylight.png, then continue with --option daylight_accept_aspect=1 or regenerate')
    return dict(upscale=round(report['upscale'], 3), inlier_fraction=round(fit['inlier_fraction'], 3),
                uncovered_fraction=round(fit['uncovered_fraction'], 5),
                aspect_stretch=report['aspect_stretch'], full=measured['full_image'], radius=radius)
