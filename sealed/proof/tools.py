"""Run each kit tool once on the made-up scene, inside the container and outside, and compare every file they write.

    prep  SCENE SHARED                      shared inputs (outside, once)
    run   SHARED OUT NAME                   one tool; PYTHONPATH says which code: the kit inside, the live pipeline outside
    compare INSIDE OUTSIDE                  pictures must have the same pixels, text and JSON the same content (paths and times aside)
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

PY = sys.executable
ML = os.environ['FRONT_ML_PYTHON'] if 'FRONT_ML_PYTHON' in os.environ else PY
WEIGHTS = next((p for p in ('/opt/models/yolo11x-seg.pt', '/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/RE-028/yolo11x-seg.pt') if Path(p).is_file()), '')


def prep(scene: Path, shared: Path):
    import cv2 as cv
    import numpy as np
    shutil.copytree(scene, shared, dirs_exist_ok=True)
    im = cv.imread(str(shared / 'scene.png'))
    gone, paint, lot = (cv.imread(str(shared / f'{n}.png'), 0) for n in ('gone', 'paint', 'lot'))
    small = cv.resize(im, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    hole = cv.resize(cv.dilate(gone | paint, np.ones((9, 9), np.uint8)), small.shape[1::-1], interpolation=cv.INTER_NEAREST)
    plate = cv.resize(cv.inpaint(small, hole, 5, cv.INPAINT_TELEA), im.shape[1::-1], interpolation=cv.INTER_CUBIC)
    mix = cv.GaussianBlur((cv.dilate(gone | paint, np.ones((9, 9), np.uint8)) > 0).astype(np.float32), (0, 0), 2)[..., None]
    cv.imwrite(str(shared / 'plate.png'), (plate * mix + im * (1 - mix)).astype(np.uint8))
    day = np.clip(im.astype(np.float32) * [1.5, 1.6, 1.62] + 14, 0, 255).astype(np.uint8)                # stands in for a generated picture
    shift = np.float32([[1.002, .001, 2.5], [-.001, 1.001, -1.5]])
    cv.imwrite(str(shared / 'generated.png'), cv.resize(cv.warpAffine(day, shift, im.shape[1::-1], borderMode=cv.BORDER_REPLICATE), (1536, 1024), interpolation=cv.INTER_AREA))
    o = shared / 'outline'
    o.mkdir(exist_ok=True)
    cv.imwrite(str(o / 'lot.png'), lot)
    cv.imwrite(str(o / 'raw-color-map.png'), cv.imread(str(shared / 'colors.png')))
    (shared / '01-daylight').mkdir(exist_ok=True)
    shutil.copyfile(shared / 'scene.png', shared / '01-daylight/daylight.png')
    doc = json.loads((shared / 'marks.json').read_text())
    H = np.asarray(doc['ground_to_photo'])
    photo = lambda p: cv.perspectiveTransform(np.float64([p]), H)[0].tolist()
    kind = lambda m: 'stripe' if m['id'][0] == 'h' else 'zone_edge' if m['id'][0] == 'e' else 'stall_line'
    lines = [dict(id=m['id'], type=kind(m), color=m['color'], group=m['group'], zone='aisle' if m['group'] == 'aisle' else None, row=m['group'], visibility='visible') for m in doc['marks']]
    feet = [np.asarray(m['pts']) for m in doc['marks']]
    rng = np.random.default_rng(3)
    (shared / 'drone.json').write_text(json.dumps(dict(marks=[dict(r, ground_ft=(f + rng.normal(0, .06, f.shape)).tolist()) for r, f in zip(lines, feet)])))
    (shared / 'overhead.json').write_text(json.dumps(dict(marks=[dict(r, id='a-' + r['id'], ground_ft=(f + [.5, -.3]).tolist()) for r, f in zip(lines, feet)])))
    row = lambda k, y0, y1: dict(id=k, kind='single', color='yellow', stall_lines=[f.tolist() for r, f in zip(lines, feet) if r['group'] == k], stall_count=sum(r['group'] == k for r in lines) - 1,
                                 divider=[[min(f[0, 0] for r, f in zip(lines, feet) if r['group'] == k), y1], [max(f[0, 0] for r, f in zip(lines, feet) if r['group'] == k), y1]])
    points = [(20, 12), (180, 12), (180, 132), (20, 132), (34, 100), (151, 100), (43, 40), (142, 58), (96, 22)]
    (shared / 'trace.json').write_text(json.dumps(dict(overhead=dict(to_feet=np.eye(3).tolist(), feet_per_pixel=1., width=200, height=150), rows=[row('north', 100, 118), row('south', 40, 58)],
        zones=[dict(id='aisle', type='access_aisle', row='north', end='end', color='blue', outline=[[151, 100], [157, 100], [157, 118], [151, 118]], stripe_angle_deg=26.6, stripe_spacing_px=2.8,
                    edges=[dict(painted=False, against=None), dict(painted=True, against=None), dict(painted=False, against=None), dict(painted=True, against=None)])],
        matches=[dict(name=f'p{i}', aerial_px=list(q), photo_px=photo([q])[0], kind='corner') for i, q in enumerate(points)])))
    from PIL import Image
    tags = Image.Exif()
    tags.get_ifd(0x8769)[41989] = 34
    note = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" '
            'drone-dji:GpsLatitude="+0.5" drone-dji:GpsLongitude="+0.5" drone-dji:RelativeAltitude="+18.9" drone-dji:GimbalYawDegree="+0.0" drone-dji:GimbalPitchDegree="-24.0" '
            'drone-dji:GimbalRollDegree="+0.0"/></rdf:RDF></x:xmpmeta>')
    Image.open(shared / 'scene.png').save(shared / 'drone-photo.jpg', quality=96, exif=tags, xmp=note.encode())
    (shared / 'aerial.json').write_text('{"marks": []}')
    (shared / 'photo-marks.json').write_text(json.dumps(dict(marks=[dict(id=m['id'], kind='line', ends=photo(m['pts']), color=m['color'], group=m['group'], type='stall') for m in doc['marks']])))
    rows = [dict(src=s, type=t, name=n, conf=.9, box=b) for s in ('a', 'b') for t, n, b in (('lamp_base', 'lamp base', [1645, 960, 1707, 1022]), ('pole', 'lamp pole', [1665, 600, 1800, 980]))]
    (shared / 'names.json').write_text(json.dumps(rows))


def sh(*cmd, cwd):
    done = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    (Path(cwd) / f'log-{len(list(Path(cwd).glob("log-*")))}.txt').write_text(done.stdout[-6000:] + done.stderr[-6000:] + f'\nexit {done.returncode}\n')
    if done.returncode:
        raise SystemExit(f'{" ".join(map(str, cmd[1:4]))}: exit {done.returncode}: {(done.stderr or done.stdout).strip()[-700:]}')


# ---------------------------------------------------------------- the tools
def toolbox(s, o):
    t = [PY, '-m', 'pipeline.v3.toolbox']
    sh(*t, 'init', o / 'r.jsonl', s / 'scene.png', cwd=o)
    steps = [('select', dict(polygons=[[[390, 1130], [630, 1130], [720, 1180], [650, 1400], [390, 1400]]], feather=1.2)), ('heal', dict(ring=60)),
             ('select', dict(box=[1180, 730, 1330, 860], feather=1)), ('clone', dict(offset=[-220, 60], name='patch')),
             ('select', dict(box=[500, 560, 1950, 660], color=dict(space='hsv', low=[10, 60, 90], high=[40, 255, 255]))), ('adjust', dict(kind='hue_saturation', saturation=-.7, lightness=-.4)),
             ('export', dict(output=str(o / 'final.png')))]
    for name, settings in steps:
        sh(*t, 'apply', o / 'r.jsonl', name, json.dumps(settings), cwd=o)
    sh(*t, 'replay', o / 'r.jsonl', o / 'again.png', cwd=o)
    assert (o / 'final.png').read_bytes() == (o / 'again.png').read_bytes()


def front(s, o):
    """photo, light, vehicles, masks, clearing, condition, self-check and hand-off, on replayed pictures"""
    sh(PY, '-m', 'pipeline.v3.front', '--photo', s / 'scene.jpg', '--out', o / 'run', '--daylight-raw', s / 'generated.png', '--outline-from', s / 'outline', '--plate', s / 'plate.png',
       '--vision-limit', 0, '--generation-limit', 0, '--option', f'sky_reference={s / "scene.jpg"}', '--option', 'judge=0', '--option', 'outline_any_frame=1',
       '--option', 'skip_vision=1', '--option', 'clear_allow_gaps=1', '--stages', 'photo,daylight,detect,outline,masks,clear,condition,inspect,handoff', cwd=o)


def detect(s, o):
    sh(PY, '-m', 'pipeline.v3.inspect.run', 'detect', s / 'scene.png', o / 'found.json', '--weights', WEIGHTS, '--edit', s / 'lot.png', cwd=o)


def outline(s, o):
    sh(ML, '-m', 'pipeline.v3.outline.lot_outline_lines', '--image', s / 'scene.png', '--colormap', s / 'colors.png', '--cars', s / 'cars.png', '--out', o / 'lot.png', cwd=o)


def wipe(s, o):
    import cv2 as cv
    from pipeline.v3.lines.wipe import wipe as call
    im, lot, paint, cars = cv.imread(str(s / 'scene.png')), *(cv.imread(str(s / f'{n}.png'), 0) > 0 for n in ('lot', 'paint', 'gone'))
    got = call(im, lot & ~cars, paint, paint & False)
    for i, a in enumerate(got if isinstance(got, tuple) else (got,)):
        if getattr(a, 'ndim', 0) >= 2:
            cv.imwrite(str(o / f'part-{i}.png'), a.astype('uint8') * (255 if a.dtype == bool else 1))


N = [PY, '-m', 'pipeline.v3.lines.natural']


def paint(s, o):
    sh(*N, 'convert', s / 'photo-marks.json', '--camera', s / 'camera.json', '--out', o / 'marks.json', cwd=o)
    for preset in ('fresh', 'worn'):
        sh(*N, 'render', '--marks', o / 'marks.json', '--slab', s / 'plate.png', '--photo', s / 'scene.png', '--camera', s / 'camera.json', '--lot', s / 'lot.png', '--hard', s / 'fixed.png',
           '--preset', preset, '--out', o / preset, cwd=o)


def topdown(s, o):
    sh(*N, 'topdown', '--photo', s / 'scene.png', '--camera', s / 'camera.json', '--lot', s / 'lot.png', '--out', o / 'td', cwd=o)
    sh(*N, 'lengths', '--td', o / 'td', '--marks', s / 'marks.json', '--out', o / 'lengths.json', cwd=o)


def autotrace(s, o):
    sh(PY, '-m', 'pipeline.v3.lines.autotrace', '--box', 146, 96, 162, 122, '--photo', s / 'scene.png', '--camera', s / 'camera.json', '--lot', s / 'lot.png', '--rounds', 2, '--out', o / 'zone', cwd=o)


def magnet(s, o):
    sh(PY, '-m', 'pipeline.v3.lines.magnet', '--photo', s / 'scene.png', '--camera', s / 'camera.json', '--drone', s / 'drone.json', '--aerial', s / 'aerial.json', '--lot', s / 'lot.png', '--out', o / 'placed', cwd=o)


def realcar(s, o):
    """The detector on a photo it can find things in: the sample street picture that comes with the detector's own package"""
    import cv2 as cv
    import numpy as np
    import ultralytics
    im = cv.resize(cv.imread(str(Path(ultralytics.__file__).parent / 'assets/bus.jpg')), None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)
    cv.imwrite(str(o / 'street.png'), im)
    cv.imwrite(str(o / 'all.png'), np.full(im.shape[:2], 255, np.uint8))
    sh(PY, '-m', 'pipeline.v3.inspect.run', 'detect', o / 'street.png', o / 'found.json', '--weights', WEIGHTS, '--edit', o / 'all.png', cwd=o)
    assert len(json.loads((o / 'found.json').read_text())['detections']) >= 4


def onetoone(s, o):
    sh(PY, '-m', 'pipeline.v3.lines.magnet', '--photo', s / 'scene.png', '--camera', s / 'camera.json', '--drone', s / 'drone.json', '--aerial', s / 'overhead.json', '--lot', s / 'lot.png', '--out', o / 'placed', cwd=o)
    sh(PY, '-m', 'pipeline.v3.lines.magnet', '--photo', s / 'scene.png', '--camera', s / 'camera.json', '--drone', s / 'drone.json', '--aerial', s / 'overhead.json', '--lot', s / 'lot.png', '--hard', s / 'fixed.png',
       '--prior', o / 'placed/result.json', '--aerial-first', s / 'overhead.json', '--out', o / 'groups', cwd=o)


def loop(s, o):
    sh(PY, '-m', 'pipeline.v3.lines.loop.run', '--photo', s / 'drone-photo.jpg', '--trace', s / 'trace.json', '--lot', s / 'lot.png', '--cars', s / 'cars.png', '--vision-limit', 0, '--out', o / 'laid', cwd=o)


def finish(s, o):
    sh(PY, '-m', 'pipeline.v3.lines.finish.run', '--photo', s / 'drone-photo.jpg', '--slab', s / 'plate.png', '--trace', s / 'trace.json', '--lot', s / 'lot.png', '--cars', s / 'cars.png', '--calls', 0, '--rounds', 1,
       '--no-aerial-cards', '--out', o / 'done', cwd=o)


def handoff(s, o):
    """from the front half's hand-off to painted lines, then the lot cleaner; needs the front case first"""
    run = o.parent / 'front/run'
    sh(PY, '-m', 'pipeline.v3.lines.from_front', '--handoff', run / '07-handoff', '--camera', s / 'camera.json', '--drone', s / 'drone.json', '--aerial', s / 'aerial.json', '--neutral-paint', '--line-keep', '--out', o / 'lines', cwd=o)
    layer = next((o / 'lines').glob('*_paint_layer.png'))
    sh(PY, '-m', 'pipeline.v3.lines.lotclean', '--front', run, '--wires', run / '07-handoff/wires.png', '--paint', layer, '--names', s / 'names.json', '--out', o / 'clean', cwd=o)


def slab(s, o):
    sh(PY, '-m', 'pipeline.v3.slab', '--original', s / 'scene.png', '--daylight', s / 'scene.png', '--lot', s / 'lot.png', '--vehicle-weights', WEIGHTS, '--workers', 2, '--threads', 4, '--stage', 'detect', '--out', o / 'slab', cwd=o)
    sh(PY, '-m', 'pipeline.v3.slab', '--original', s / 'scene.png', '--daylight', s / 'scene.png', '--lot', s / 'lot.png', '--vehicle-weights', WEIGHTS, '--workers', 2, '--threads', 4, '--stage', 'map', '--out', o / 'slab', cwd=o)


def gptcalls(s, o):
    """Inside only: every way a tool asks GPT goes through the desk. A stand-in answers here, so no real call is made."""
    import threading
    import time
    os.environ['SEALED_REQUESTS'] = str(o / 'requests')
    stop, seen = threading.Event(), []

    def answer():
        while not stop.is_set():
            for r in (o / 'requests').glob('*/*/request.json'):
                f = r.parent
                if (f / 'receipt.json').exists():
                    continue
                ask = json.loads(r.read_text())
                seen.append(ask['kind'])
                got = dict(ok=True, id=f.name)
                if ask['kind'] == 'picture':
                    shutil.copyfile(f / ask['images'][0], f / 'picture.png')
                    got['file'] = 'picture.png'
                elif ask['kind'] == 'look':
                    (f / 'answer.txt').write_text('{"pass": true, "defects": []}')
                    got['answer_file'] = 'answer.txt'
                else:
                    got = dict(ok=False, error='not available for this job')
                (f / 'part').write_text(json.dumps(got))
                (f / 'part').rename(f / 'receipt.json')
            time.sleep(.1)
    threading.Thread(target=answer, daemon=True).start()
    from pipeline import codex_images, desk
    from pipeline.v3.cleanslate import concrete, whole_lot
    from pipeline.v3.judge.codex import Codex
    from pipeline.v3.lines.reference import county
    from pipeline.v3.outline import vision
    from pipeline.v3.slab import review
    pic = s / 'plate.png'
    a = codex_images.call([pic], 'make it day', o / 'c/day.png')
    b = codex_images.call([pic], 'what is it', o / 'c/says.txt', vision=True)
    c = Codex(o / 'j')
    value, _ = c.vision(o / 'j/one', [pic], 'judge')
    painted, audit = c.repaint(o / 'j/two', pic, 'fix')
    (o / 'w').mkdir()
    whole_lot.codex(o / 'w', [pic], 'look', vision=True)
    (o / 'job').mkdir()
    shutil.copyfile(pic, o / 'job/input.png')
    concrete.generate(o / 'job', 'first')
    (o / 'r').mkdir()
    record = review.codex(o / 'r', [pic], 'review')
    refused = ''
    try:
        county(None, 0, 0, 1, 1)
    except RuntimeError as e:
        refused = str(e)
    checks = dict(call_picture=a['accepted'] and (o / 'c/day.png').is_file(), call_look=b['accepted'], codex_vision=value.get('pass') is True, codex_repaint=audit['accepted'] and painted.is_file(),
                  outline_ask=vision.ask(o / 'v', [pic], 'trace').get('pass') is True, whole_lot=(o / 'w/message.txt').is_file(), concrete=json.loads((o / 'job/first/receipt.json').read_text())['accepted'],
                  slab_review=record['exit'] == 0, overhead=refused == 'not available for this job')
    stop.set()
    print(json.dumps(checks), sorted(seen))
    assert all(checks.values())


def kitcheck(s, o):
    """The checking tools, start to finish, in a small job folder of their own."""
    kit = Path(os.environ['KIT_CHECK'])
    job = o / 'job'
    job.mkdir()
    shutil.copyfile(s / 'scene.png', job / 'original.png')
    os.environ['SEALED_JOB'] = str(job)
    c = [PY, kit]
    sh(*c, 'tiles', cwd=job)
    sh(*c, 'save', s / 'plate.png', 'emptied', '--accept', cwd=job)
    sh(*c, 'removed', 'cars', s / 'gone.png', 'versions/001.png', cwd=job)
    sh(*c, 'card', '380,1100,740,1400', '--before', 'versions/001.png', '--after', 'versions/001.png', cwd=job)
    sh(*c, 'pass', 'versions/001.png', s / 'gone.png', cwd=job)
    says = {}
    for name, args in dict(came_back=('returned', s / 'scene.png'), outside=('outside', s / 'scene.png', s / 'plate.png', s / 'cars.png'), blank=('finish', '--no-replay')).items():
        p = subprocess.run([str(x) for x in (*c, *args)], cwd=job, capture_output=True, text=True)
        assert p.returncode == 1, (name, p.stdout, p.stderr)
        says[name] = p.stdout
    sh(*c, 'mark', 'all', 'all', 'fine', cwd=job)
    shutil.copyfile(job / 'versions/001.png', job / 'final.png')
    from PIL import Image
    Image.open(job / 'final.png').save(job / 'final.jpg', quality=95)
    (job / 'replay.sh').write_text('cp versions/001.png "$1"\n')
    for n in ('changes.md', 'inferred.md', 'unresolved.md'):
        (job / n).write_text('nothing\n')
    sh(*c, 'finish', cwd=job)
    says['handover'] = json.loads((job / 'handover.json').read_text())['replay']
    (o / 'says.json').write_text(json.dumps(says, indent=1))


CASES = dict(toolbox=toolbox, front=front, detect=detect, outline=outline, wipe=wipe, paint=paint, topdown=topdown, autotrace=autotrace, magnet=magnet, kitcheck=kitcheck, realcar=realcar,
             onetoone=onetoone, loop=loop, finish=finish, handoff=handoff, slab=slab)
INSIDE_ONLY = dict(gptcalls=gptcalls)


# ---------------------------------------------------------------- comparing
# Differences made on purpose: the sky picture and its sentence are gone, one key was renamed, and code that
# quoted its own (removed) notes in its output now writes an empty text.
MEANT = re.compile(r'daylight\.json\.(prompt|sky_reference)|berj_call|check_call|handoff\.json\.inputs\./|\.\w+_rule:')
NOISE = re.compile(r'(seconds|time|date|started|finished|elapsed|path|sha256|file|version|_ms$|^at$|threads|code|hash|weights|source|log|command)', re.I)


def same(a, b, where=''):
    """Differences between two JSON values, leaving out paths, times and file hashes (the files themselves are compared)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if NOISE.search(k):
                continue
            out += same(a[k], b[k], f'{where}.{k}') if k in a and k in b else [f'{where}.{k}: only on one side']
        return out
    if isinstance(a, list) and isinstance(b, list):
        return [f'{where}: {len(a)} and {len(b)} entries'] if len(a) != len(b) else [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f'{where}[{i}]')]
    if isinstance(a, float) or isinstance(b, float):
        try:
            return [] if abs(a - b) <= 1e-9 * max(1, abs(a), abs(b)) else [f'{where}: {a} and {b}']
        except TypeError:
            return [f'{where}: {a} and {b}']
    return [] if a == b or (isinstance(a, str) and '/' in a) else [f'{where}: {str(a)[:80]} and {str(b)[:80]}']


def compare(inside: Path, outside: Path) -> int:
    import cv2 as cv
    import numpy as np
    bad = 0
    for name in CASES:
        ok = [(d / name / 'ok').is_file() for d in (inside, outside)]
        files = {str(p.relative_to(inside / name)) for p in (inside / name).rglob('*') if p.is_file()} & {str(p.relative_to(outside / name)) for p in (outside / name).rglob('*') if p.is_file()}
        every = {str(p.relative_to(d / name)) for d in (inside, outside) for p in (d / name).rglob('*') if p.is_file()}
        pics, texts, wrong = 0, 0, []
        for f in sorted(files):
            a, b = inside / name / f, outside / name / f
            if f.endswith(('.png', '.jpg')):
                x, y = (cv.imread(str(p), cv.IMREAD_UNCHANGED) for p in (a, b))
                pics += 1
                if x is None or y is None or x.shape != y.shape:
                    wrong.append(f'{f}: different size')
                elif not np.array_equal(x, y):
                    d = cv.absdiff(x, y)
                    wrong.append(f'{f}: {int((d.reshape(d.shape[0], d.shape[1], -1).max(2) > 0).sum())} pixels differ, by at most {int(d.max())}')
            elif f.endswith('.npz'):
                x, y = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
                texts += 1
                wrong += [f'{f}:{k}' for k in x.files if not np.array_equal(x[k], y[k])]
            elif f.endswith('.json'):
                texts += 1
                wrong += [f'{f}{d}' for d in same(json.loads(a.read_text()), json.loads(b.read_text())) if not MEANT.search(f + d)][:4]
        lone = sorted(f for f in every - files if not f.startswith('log-'))
        state = 'SAME' if all(ok) and not wrong and pics + texts else 'DIFFERENT'
        bad += state != 'SAME'
        print(f'{state:10} {name:10} finished inside {ok[0]}, outside {ok[1]}; {pics} pictures and {texts} data files compared' + (f'; only on one side: {lone[:6]}' if lone else ''))
        for w in wrong[:12]:
            print('            ', w)
    return bad


if __name__ == '__main__':
    mode, *rest = sys.argv[1:]
    if mode == 'prep':
        prep(*map(Path, rest))
    elif mode == 'compare':
        raise SystemExit(compare(*map(Path, rest)))
    else:
        shared, out = map(Path, rest[:2])
        out = out / rest[2]
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        {**CASES, **INSIDE_ONLY}[rest[2]](shared, out)
        (out / 'ok').write_text('ok')
        print(rest[2], 'ok')
