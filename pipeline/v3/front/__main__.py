"""Front half for any property photo: daylight, lot outline, masks, clear, condition, self-inspection.

    python -m pipeline.v3.front --photo /private/photo.jpg --out /private/run

A thin runner: it calls the existing stage tools in order and adds no method of its own.
Every output is written under --out (lossless PNG, the photo's own pixel frame); --out
must be outside the repository. Stages resume from ``state.json``; see TOOLS.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback

from .common import LIMITS, STAGES, Run, StageError, capped, count_calls, load, ml_python, session_dir


OUTLINE_FILES = ('sector-judge/lot.png', 'lot.png', 'corrected-map.png', 'raw-color-map.png', 'summary.json')


def outline_replay(run: Run, source: Path) -> dict:
    """Replay an earlier run's finished outline (lot mask and colour map) instead of tracing again.

    Only valid on the same daylight frame: the earlier run's ``state.json`` must record the same
    photo, and its daylight image must have the same bytes as this run's. Its receipts are not
    copied, so the earlier sessions are not spent again here; the replay is recorded with its source.
    """
    import hashlib
    import shutil

    folder = run.dir('outline')
    earlier = source.parent
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    theirs = earlier / '01-daylight' / 'daylight.png'
    if not theirs.exists() or digest(theirs) != digest(run.base):
        if not run.flag('outline_any_frame'):
            raise StageError(f'--outline-from: {theirs} is not this run\'s daylight frame; continue with '
                             '--option outline_any_frame=1 only when the frames differ in the sky alone')
    copied = []
    for name in OUTLINE_FILES:
        if (source / name).exists():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, folder / name)
            copied.append(name)
    lot = next((name for name in OUTLINE_FILES[:2] if name in copied), None)
    if lot is None or not {'corrected-map.png', 'raw-color-map.png'} & set(copied):
        raise StageError(f'--outline-from: {source} has no lot.png / colour map')
    (folder / 'replayed-from.json').write_text(json.dumps(dict(source=str(source), files=copied,
                                                               same_frame=digest(theirs) == digest(run.base)), indent=2))
    summary = load(folder / 'summary.json') if (folder / 'summary.json').exists() else {}
    return dict(exit=0, lot=f'02-outline/{lot}', judge=lot.startswith('sector-judge'), replayed_from=str(source),
                preset=summary.get('trace_preset'), coverage=summary.get('trace_sample_coverage'))


def outline(run: Run) -> dict:
    """The existing outline tool and sector judge, as one bounded subprocess."""
    folder = run.dir('outline')
    if run.reuse.get('outline_from'):
        return outline_replay(run, run.reuse['outline_from'])
    option = lambda name, default: int(run.options.get(name, default))
    caps = dict(trace=option('outline_trace_cap', 10), meaning=option('outline_meaning_cap', 2),
                checker=option('outline_checker_cap', 3), judge_vision=option('outline_judge_cap', 9),
                judge_generation=option('outline_judge_generations', 1))
    presets = str(run.options.get('outline_presets', 'wide'))
    judge = not run.flag('skip_sector_judge')
    # Each tracer preset runs once, and the chosen one again if the meaning patches change the map.
    ceiling = (caps['trace'] * (len(presets.split(',')) + 1) + caps['meaning'] + caps['checker']
               + (caps['judge_vision'] if judge else 0))
    if run.left('vision') < ceiling:
        raise StageError(f'outline can use up to {ceiling} vision sessions; {run.left("vision")} left. Lower the '
                         'outline_*_cap options to fit')
    command = [ml_python(), '-m', 'pipeline.v3.outline', '--image', str(run.base), '--out', str(folder),
               '--cars', str(run.dir('masks') / 'bodies_all.png'), '--workers', '3', '--presets', presets]
    for name, value in caps.items():
        command += [f'--cap-{name.replace("_", "-")}', str(value)]
    colormap = run.reuse.get('colormap')
    own, receipt = folder / 'raw-color-map.png', folder / 'raw-color-map.receipt.json'
    if not colormap and own.exists() and receipt.exists() and load(receipt).get('accepted'):
        colormap = own                                  # an audited map from an earlier run of this stage
    if colormap:
        command += ['--colormap', str(colormap)]
    elif run.left('generation') < 1:
        raise StageError('generation budget used before the colour map')
    if not judge:
        command += ['--skip-sector-judge']
    # A lot mask from an earlier run must not stand in for this one.
    stale = [p for p in (folder / 'lot.png', folder / 'sector-judge' / 'lot.png', folder / 'summary.json') if p.exists()]
    if stale:
        aside = folder / f'previous-{time.strftime("%H%M%S")}'
        for path in stale:
            target = aside / path.relative_to(folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)
    # The tool's colour-map session starts in the working directory: a private one, never the repository.
    code = capped(command, folder / 'outline.log', cwd=session_dir())
    candidates = ((folder / 'sector-judge' / 'lot.png',) if judge else ()) + (folder / 'lot.png',)
    lot = next((p for p in candidates if p.exists()), None)
    if lot is None:
        raise StageError(f'outline tool exited {code} without a lot mask; see {folder / "outline.log"}')
    summary = load(folder / 'summary.json') if (folder / 'summary.json').exists() else {}
    if code and not run.flag('outline_accept_partial'):
        # The judge failed after the chooser wrote lot.png: usable, but never passed silently.
        raise StageError(f'outline tool exited {code}; {lot.relative_to(run.out)} exists from the chooser. See '
                         f'{folder / "outline.log"}; continue with --option outline_accept_partial=1')
    return dict(exit=code, lot=str(lot.relative_to(run.out)), judge=lot.parent.name == 'sector-judge',
                preset=summary.get('trace_preset'), coverage=summary.get('trace_sample_coverage'), caps=caps)


def stages() -> dict:
    from . import clear, daylight, handoff, masks, selfcheck
    from ..slab.spotfix import stage as spotfix
    return dict(photo=daylight.photo, daylight=daylight.daylight, detect=masks.detect, outline=outline,
                 masks=masks.masks, clear=clear.clear, spotfix=spotfix, condition=clear.condition, inspect=selfcheck.inspect,
                 handoff=handoff.stage)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--photo', type=Path, required=True, help='The client photo (any size)')
    p.add_argument('--out', type=Path, required=True, help='Private run folder outside the repository')
    p.add_argument('--stages', default='all', help=f'Comma list from: {",".join(STAGES)} (default all)')
    p.add_argument('--redo', default='', help='Comma list of stages to run again; every later stage reruns too')
    p.add_argument('--keep', default='', help='Comma list of later stages to leave as they are after a --redo '
                                              '(e.g. outline, when only the tone of the base changed)')
    p.add_argument('--review', help='Run the independent reviewer on a stage (daylight, outline, masks, clear, condition)')
    p.add_argument('--round', type=int, default=1, help='Review round number')
    p.add_argument('--pairs', type=int, default=12, help='Most full-size pairs a review shows (six per session)')
    p.add_argument('--only', action='append', default=[], metavar='X0,Y0,X1,Y1',
                   help='Review only this photo box (repeatable), for a round after a fix')
    p.add_argument('--budget', action='store_true', help='Print generation and vision sessions used in --out and exit')
    p.add_argument('--legacy-thresholds', action='store_true',
                   help='Use the 5280-tuned pixel presets unchanged (diagnostic for the size check)')
    p.add_argument('--generation-limit', type=int, default=LIMITS['generation'])
    p.add_argument('--vision-limit', type=int, default=LIMITS['vision'])
    p.add_argument('--daylight-raw', type=Path, help='Replay an existing daylight generation instead of calling the image tool')
    p.add_argument('--colormap', type=Path, help='Replay an existing colour map')
    p.add_argument('--outline-from', type=Path, help="Replay an earlier run's finished 02-outline folder (same daylight frame)")
    p.add_argument('--plate', type=Path, help='Replay only: an existing cleared plate in the photo frame, cut into tiles')
    p.add_argument('--scene-plan', type=Path, help='Reuse pass B judge.json bound to this raw photo and daylight frame')
    p.add_argument('--spot-evidence', type=Path, help='Photo-bound spot evidence and optional deliberate promotions')
    p.add_argument('--spot-review', type=Path, help='Optional crop review: reject listed spot attempt IDs')
    p.add_argument('--option', action='append', default=[], metavar='NAME=VALUE',
                   help='Stage option, e.g. clear_zoom=1.2, clear_max_tiles=4, outline_presets=fine,wide, detect_zoom=2')
    a = p.parse_args()
    reuse = {k: v.resolve() for k, v in (('daylight_raw', a.daylight_raw), ('colormap', a.colormap), ('plate', a.plate),
                                          ('scene_plan', a.scene_plan), ('spot_evidence', a.spot_evidence),
                                          ('spot_review', a.spot_review), ('outline_from', a.outline_from)) if v}
    if any('=' not in item for item in a.option):
        p.error('--option takes NAME=VALUE')
    options = dict(item.split('=', 1) for item in a.option)
    run = Run(a.photo, a.out, relative=not a.legacy_thresholds,
              limits=dict(generation=a.generation_limit, vision=a.vision_limit), reuse=reuse, options=options)
    if a.budget:
        print(json.dumps(count_calls(run.out), indent=2))
        return 0
    if a.review:
        from .review import review
        only = [tuple(int(v) for v in box.split(',')) for box in a.only]
        print(json.dumps(review(run, a.review, a.round, pairs=a.pairs, only=only or None), indent=2))
        return 0
    chosen = STAGES if a.stages == 'all' else tuple(s for s in a.stages.split(',') if s)
    redo = {s for s in a.redo.split(',') if s}
    keep = {s for s in a.keep.split(',') if s}
    unknown = (set(chosen) | redo | keep) - set(STAGES)
    if unknown:
        p.error(f'unknown stage(s): {sorted(unknown)}')
    table = stages()
    changed = False          # an earlier stage ran in this invocation, so later results are out of date
    for stage in STAGES:
        stale = changed and stage not in keep
        if stage not in chosen:
            if stale and run.done(stage):
                run.mark(stage, 'stale', note='an earlier stage was rerun')
            continue
        if run.done(stage) and stage not in redo and not stale:
            run.log(f'{stage}: already done, skipped')
            continue
        run.mark(stage, 'running')
        try:
            info = table[stage](run)
        except StageError as error:
            run.mark(stage, 'blocked', error=str(error), calls=run.spent())
            return 1
        except Exception as error:  # record and stop: later stages need this one's output
            (run.out / f'{stage}.traceback.txt').write_text(traceback.format_exc())
            run.mark(stage, 'failed', error=f'{type(error).__name__}: {error}', calls=run.spent())
            return 1
        run.mark(stage, 'done', **info, calls=run.spent())
        changed = True
    return 0


if __name__ == '__main__':
    sys.exit(main())
