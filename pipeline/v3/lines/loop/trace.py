"""One Codex tracing session per property: typed rows and zones in overhead pixels."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np


def agent_session(folder, images, prompt, effort='high', timeout=5400):
    """One Codex session (ChatGPT login) that can write only inside `folder`.

    Same launcher as `lines/trace/session.py`, with the system temp folders taken out of the
    sandbox's writable roots: an earlier session left overhead crops in /tmp, where the run's
    clean-up could not find them. Its own temp files go to `folder/tmp`.
    """
    folder = Path(folder).resolve(); (folder / 'tmp').mkdir(parents=True, exist_ok=True)
    answer, events, error = (folder / name for name in ('answer.txt', 'events.jsonl', 'stderr.txt'))
    cmd = ['codex', 'exec', '--ignore-user-config', '--ignore-rules', '--skip-git-repo-check',
           '--ephemeral', '--json', '--color', 'never', '-C', str(folder), '-o', str(answer),
           '--disable', 'image_generation', '-s', 'workspace-write',
           '-c', 'sandbox_workspace_write.exclude_slash_tmp=true',
           '-c', 'sandbox_workspace_write.exclude_tmpdir_env_var=true',
           '-c', f'model_reasoning_effort="{effort}"']
    for image in images:
        cmd.extend(['-i', str(Path(image).resolve())])
    env = {k: v for k, v in os.environ.items() if k not in ('OPENAI_API_KEY', 'CODEX_API_KEY')}
    env['TMPDIR'] = str(folder / 'tmp')
    start = time.monotonic()
    with events.open('wb') as out, error.open('wb') as err:
        try:
            code = subprocess.run(cmd + ['--', '-'], input=prompt.encode(), stdout=out, stderr=err, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = -1
        except OSError as exc:
            err.write(str(exc).encode()); code = -2
    return {'exit': code, 'seconds': round(time.monotonic() - start, 2),
            'error': error.read_text(errors='replace')[-1000:] if code else None}

ZONE_TYPES = ('band', 'end_triangle', 'small_v', 'access_aisle', 'curb_zone', 'island', 'crosswalk',
              'stop_bar', 'arrow', 'ada_symbol', 'unrecognised')

CARDS = r'''"""Coordinate cards for the tracer. Run: PYTHON cards.py crop x0 y0 x1 y1 [scale] | overlay x0 y0 x1 y1 [scale] | photo x0 y0 x1 y1 [scale]"""
import json, sys
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None

def card(path, box, scale):
    x0, y0, x1, y1 = box
    im = Image.open(path).convert('RGB').crop(box)
    im = im.resize((round((x1-x0)*scale), round((y1-y0)*scale)), Image.LANCZOS if scale < 1 else Image.NEAREST)
    d = ImageDraw.Draw(im)
    span = max(x1-x0, y1-y0)
    step = next(s for s in (10, 20, 50, 100, 200, 500, 1000, 2000) if span/s <= 14)
    for x in range((x0//step+1)*step, x1, step):
        u = (x-x0)*scale; d.line((u, 0, u, 14), fill=(255, 0, 255), width=1)
        d.text((u+2, 14), str(x), fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    for y in range((y0//step+1)*step, y1, step):
        v = (y-y0)*scale; d.line((0, v, 14, v), fill=(0, 255, 255), width=1)
        d.text((16, v-5), str(y), fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    return im, d

def main():
    mode = sys.argv[1]; box = tuple(int(float(v)) for v in sys.argv[2:6])
    scale = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
    src = 'photo.jpg' if mode == 'photo' else 'overhead.png'
    im, d = card(src, box, scale)
    if mode == 'overlay':
        lay = json.load(open('layout.json'))
        P = lambda p: ((p[0]-box[0])*scale, (p[1]-box[1])*scale)
        for r in lay.get('rows', []):
            if r.get('divider'): d.line([P(p) for p in r['divider']], fill=(255, 0, 255), width=1)
            for s in r.get('stall_lines', []): d.line([P(p) for p in s], fill=(255, 40, 40), width=1)
            if r.get('stall_lines'): d.text(P(r['stall_lines'][0][0]), r['id'], fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        for z in lay.get('zones', []):
            pts = [P(p) for p in z['outline']]; ed = z.get('edges') or []
            for k in range(len(pts)):   # an edge marked unpainted (curb, pad, building) shows grey
                e = ed[k] if k < len(ed) and isinstance(ed[k], dict) else {}
                d.line([pts[k], pts[(k+1) % len(pts)]], fill=(128, 128, 128) if e.get('painted') is False else (0, 255, 255) if z.get('color') == 'blue' else (255, 200, 0), width=1)
            d.text(pts[0], z['id']+':'+z['type'], fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        for m in lay.get('matches', []):
            x, y = P(m['aerial_px']); d.ellipse((x-4, y-4, x+4, y+4), outline=(0, 255, 0)); d.text((x+5, y), m['name'], fill=(0, 255, 0))
    out = f'card_{mode}_{box[0]}_{box[1]}_{box[2]}_{box[3]}.png'
    im.save(out); print(out, im.size)

if __name__ == '__main__':
    main()
'''

PROMPT = '''You are tracing the painted parking layout of ONE property from an overhead image, for a
drone photo of that property. Files in this folder:
- overhead.png: the overhead image ({W}x{H} px, {FT:.4f} ft per pixel, north up). survey.png (attached) is the
  same image shrunk by {SV:.4f}; multiply survey coordinates by {SVI:.3f} to get overhead pixels.
- photo.jpg: the drone photo ({PW}x{PH} px). photo_small.jpg (attached) is it shrunk by {PS:.4f}.
  The drone was above overhead pixel ({CX:.0f},{CY:.0f}). Its recorded compass heading ({YAW:.0f} deg) is
  unreliable (can be 60 deg off): decide where it looks from what the photo shows.
- cards.py: `{PY} cards.py crop x0 y0 x1 y1 scale` writes a crop of overhead.png with coordinate ticks in
  overhead pixels; `photo ...` does the same for photo.jpg in photo pixels; `overlay ...` draws your current
  layout.json on the overhead crop. View every card you make with your image viewer. Scale 3-4 on boxes
  about 300-400 px wide is the working zoom; never trust coordinates read from the survey alone.

JOB
1. Find the parking lot that the photo shows (the lot in front of the camera). Trace ONLY that property,
   but trace ALL of it that the photo can see, including side lots and rows beside small buildings.
2. Work through it in overlapping cards. For every parking row record:
   - kind: "double" (two rows of stalls back to back sharing a painted centre divider), or
     "single" (one row of stalls against a curb, building or edge; no divider).
   - divider: for a double row the painted centre line, end to end, [[x,y],[x,y]]. For a single row the
     line joining the CLOSED ends of the stalls (the curb side), end to end.
   - stall_lines: EVERY stall separator, in order along the row, each [[x,y],[x,y]] with its two true ends.
     In a double row whose two halves share one direction, one stroke crosses the divider: give it as one
     line from the open end of one half to the open end of the other. If the two halves have different
     directions (herringbone), give each half-line separately and set "herringbone": true.
     Include lines hidden under cars or trees when the visible lines on both sides fix the spacing; list the
     indices of such inferred lines in "inferred". Count carefully: stall_count is the number of stalls.
   - color: white, yellow or blue.
3. For every striped or special marking record a zone with a type:
   - band: a full-width striped band across a row end, both long edges parallel to the stall lines.
   - end_triangle: a big striped triangle at a row end whose long edge is the first/last stall line; the
     divider (or its extension) splits it.
   - small_v: a small striped triangle or V at a row end on one side only.
   - access_aisle: a blue (or accessible) striped aisle beside an accessible stall.
   - curb_zone: a striped zone that stops against a curb, island, pad or building (often curved). Its outline
     is still the PAINTED line only: a curb, island, pad or building edge is a limit of the zone, not a line.
   - island, crosswalk, stop_bar, arrow, ada_symbol: what they say.
   - unrecognised: anything painted that fits none of the above. Never force a shape into another type.
   For each zone give: outline (polygon of the zone, corners in order; where the zone stops at a curb, island,
   pad or building with no painted line, close it along that edge), edges (one entry per outline edge in
   outline order, edge k running from corner k to corner k+1 and the last back to corner 0:
   {{"painted": true|false, "against": "curb"|"pad"|"building"|"island"|null}}; painted is true only where a
   painted line runs along that edge, against names what the zone stops at there), row (id of the row it
   joins, or null), end ("start" = at stall_lines[0], "end" = at the last stall line, or null),
   stripe_angle_deg (direction of the stripes inside, image degrees: 0 = along +x, 90 = along +y, measured on
   the card), stripe_spacing_px (centre to centre, in overhead px), color, and for arrows a "points" path
   from tail to tip. Wedge corners that sit on a stall-line end or divider end must use the SAME
   coordinates as that line end. In note say plainly when any part of an outline is hidden, masked by cars,
   approximate or interpolated.
4. matches: at least 8 fixed GROUND-LEVEL points that you can identify in BOTH the overhead and the photo,
   spread over the whole lot, near and far: painted wedge corners, divider ends, curb or island tips,
   light-pole bases, manholes, building base corners at the pavement. Never roofs, cars or shadows. Use
   photo cards to read photo pixels. Each: {{"name", "aerial_px":[x,y], "photo_px":[x,y], "kind"}}.
5. lot_photo: the outline of this property's parking-lot pavement as it appears in the PHOTO, in
   full-resolution photo pixels: one or more polygons of 5 to 30 corners that follow the curbs and the
   feet of the buildings. Leave out the public street, sidewalks, grass, buildings and roofs; pavement
   hidden behind a building is not part of it. View a photo card with your polygon drawn to check it.
6. Check yourself: run the overlay on every part of the lot and view it. Fix lines that miss the paint,
   wrong counts and wedges that do not join their row. Stall lines in one row must be evenly spaced and
   parallel; if your trace is not, re-measure.

FILES: create every file inside this folder (temporary files in ./tmp). The rest of the disk is read-only.

OUTPUT: write layout.json in this folder (valid JSON, overhead pixel coordinates, floats allowed):
{{"lot_box":[x0,y0,x1,y1],
  "rows":[{{"id":"R1","kind":"double","divider":[[x,y],[x,y]],"stall_lines":[[[x,y],[x,y]],...],
           "stall_count":12,"herringbone":false,"inferred":[],"color":"white","note":""}}],
  "zones":[{{"id":"Z1","type":"end_triangle","row":"R1","end":"start","outline":[[x,y],...],
            "edges":[{{"painted":true,"against":null}},{{"painted":false,"against":"curb"}},...],
            "stripe_angle_deg":45,"stripe_spacing_px":11,"color":"yellow","note":""}}],
  "matches":[{{"name":"pole base by R1","aerial_px":[x,y],"photo_px":[x,y],"kind":"pole_base"}}],
  "lot_photo":[[[x,y],[x,y],[x,y],...]],
  "notes":"what you could not resolve"}}
Save layout.json early and update it as you go. Finish by printing a one-paragraph summary.
'''


def run(site, work, out, timeout=4200):
    """Run the tracing session inside `work` (temporary) and keep only vectors in `out`."""
    work = Path(work); out = Path(out)
    meta = json.loads((work / 'overhead.json').read_text())
    session = work / 'trace'
    if session.exists():
        shutil.rmtree(session)
    session.mkdir(parents=True)
    over = cv.imread(str(work / 'overhead.png'))
    h, w = over.shape[:2]
    sv = 2000 / max(h, w)
    cv.imwrite(str(session / 'overhead.png'), over)
    cv.imwrite(str(session / 'survey.png'), cv.resize(over, None, fx=sv, fy=sv, interpolation=cv.INTER_AREA))
    ph, pw = site.base.shape[:2]; ps = 1600 / pw
    cv.imwrite(str(session / 'photo.jpg'), site.base, [cv.IMWRITE_JPEG_QUALITY, 92])
    cv.imwrite(str(session / 'photo_small.jpg'), cv.resize(site.base, None, fx=ps, fy=ps, interpolation=cv.INTER_AREA))
    (session / 'cards.py').write_text(CARDS)
    cam = np.linalg.solve(np.asarray(meta['to_feet']), [0, 0, 1.])
    prompt = PROMPT.format(W=w, H=h, FT=meta['pixel_ft'], SV=sv, SVI=1 / sv, PW=pw, PH=ph, PS=ps,
                           CX=cam[0] / cam[2], CY=cam[1] / cam[2], YAW=site.cam['yaw_deg'], PY=sys.executable)
    receipt = agent_session(session, [session / 'survey.png', session / 'photo_small.jpg'], prompt,
                            effort='high', timeout=timeout)
    path = session / 'layout.json'
    if not path.exists():
        raise RuntimeError(f'trace session wrote no layout.json: {receipt}')
    layout = json.loads(path.read_text())
    layout['overhead'] = {k: meta[k] for k in ('to_feet', 'pixel_ft', 'size', 'source')}
    layout['session'] = receipt
    out.mkdir(parents=True, exist_ok=True)
    (out / 'trace.json').write_text(json.dumps(layout, indent=1))
    return layout
