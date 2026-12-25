"""What build_kit changes in the copied files. This file itself is not part of the kit.

DROP: top-level names taken out. FUNCTIONS: new bodies. EDITS: exact text swaps; each must still be found in the source.
"""
NO_SESSION = '''
def agent_session(folder, images, prompt, effort='high', timeout=5400, **_):
    """Long GPT working sessions do not exist in this workspace; use looks (kit/ask look) instead."""
    return {'exit': -2, 'seconds': 0, 'error': 'agent sessions are not available in this workspace'}
'''
OVERHEAD = '''
def {name}(*args, **kwargs):
    from pipeline import desk
    desk.overhead()
'''
LOT = 'pipeline/v3/cleanslate/whole_lot.py'

# Modules cut down to the parts other tools use; the rest was one photo's answers, graders, or needs a GPT working session.
L = 'pipeline/v3/lines/'
KEEP_ONLY = {
    'pipeline/process_outputs.py': ['register'],
    'pipeline/v3/lane1/models.py': ['detector'],
    L + 'aerial_export.py': ['BGR', 'TIERS'],
    L + 'grade/geometry.py': ['Settings'],
    L + 'grade/ballot.py': ['put', 'take'],
    L + 'lead/jobs.py': ['resolution'],
    L + 'anchored/finish.py': ['Settings', 'row_colours'],
}

# A helper the masks stage loads from a one-photo script.
ASSEMBLE = {'pipeline/v3/front/shadow.py': dict(head='import cv2\nimport numpy as np\n', **{'from': [
    ('pipeline/v3/lane1/find.py', 'kernel'), ('pipeline/v3/lane1/round2.py', 'shadow_mask')]})}

DROP = {
    LOT: ['P', 'SUFFIX', 'SIZE', 'NATIVE', 'lot_mask', 'detect', 'render', 'generate', 'main', '__main__'],
    'pipeline/codex_images.py': ['RECIPE_A', 'RECIPE_B', 'batch', 'accounting', '__main__'],
    'pipeline/finish_v2.py': ['main', '__main__'],
    'pipeline/v3/cleanslate/concrete.py': ['PROMPT'],
}

FUNCTIONS = {
    'pipeline/codex_images.py': {'call': '''
def call(images: list[Path], prompt: str, dest: Path, *, vision: bool = False, timeout: int = 900) -> dict:
    """One look or one generated picture through the picture desk. Same arguments and receipt as before."""
    from pipeline import desk
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    receipt = dest.with_suffix(".receipt.json")
    digest = hashlib.sha256((prompt + str([str(p.resolve()) for p in images])).encode()).hexdigest()
    if receipt.exists() and dest.exists():
        cached = json.loads(receipt.read_text())
        if cached.get("request_sha256") == digest and cached.get("accepted"):
            return cached
    started = time.time()
    if vision:
        text, got = desk.look(images, prompt, timeout, effort="medium")
        if got.get("ok"):
            dest.write_text(text)
    else:
        got = desk.picture(images, prompt, dest, timeout)
    ok = bool(got.get("ok")) and dest.exists()
    calls = [] if vision or not got.get("ok") else [{"prompt": prompt, "images": [str(p.resolve()) for p in images], "verbatim": True}]
    result = {"session_id": got.get("id"), "session_log": None, "request_sha256": digest, "seconds": time.time() - started,
              "exit_code": 0 if ok else 1, "tool_calls": calls, "accepted": ok, "error": got.get("error"), "output": str(dest)}
    receipt.write_text(json.dumps(result, indent=2))
    return result
'''},
    'pipeline/v3/judge/codex.py': {
        'image_tool_calls': '',
        'Codex.execute': '''
def execute(self, folder, images, prompt, kind):
    from pipeline import desk
    folder.mkdir(parents=True, exist_ok=True)
    receipt, out = folder/'receipt.json', folder/'answer.txt'
    key = kind+str(self.model)+prompt
    if self.reasoning_effort != 'low':
        key += '\\0reasoning_effort='+self.reasoning_effort
    token = hashlib.sha256(key.encode())
    for p in images:
        token.update(hashlib.sha256(p.read_bytes()).digest())
    request = token.hexdigest()
    if receipt.exists():
        result = json.loads(receipt.read_text())
        if result.get('request') == request:
            return out.read_text() if out.exists() else '', result
    error = self.reserve(folder, kind)
    if error:
        return '', {'error': error, 'exit': None}
    (folder/'prompt.txt').write_text(prompt)
    if kind == 'vision':
        text, got = desk.look(images, prompt, max(self.vision_timeout, 300), effort=self.reasoning_effort)
        if got.get('ok'):
            out.write_text(text)
    else:
        text, got = '', desk.picture(images, prompt, folder/'repaint.png')
    result = dict(exit=0 if got.get('ok') else 1, session=got.get('id'), request=request, error=got.get('error'))
    receipt.write_text(json.dumps(result))
    return text, result
''',
        'Codex.repaint': '''
def repaint(self, folder, image, category_prompt):
    path = folder/'repaint.png'
    _, result = self.execute(folder, [image], category_prompt, 'generation')
    accepted = result['exit'] == 0 and path.is_file()
    audit = dict(result, builtin_calls=int(accepted), accepted=accepted)
    (folder/'repaint-audit.json').write_text(json.dumps(audit))
    return path if accepted else None, audit
'''},
    'pipeline/v3/outline/vision.py': {'ask': '''
def ask(folder, images, prompt):
    from pipeline import desk
    folder.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(prompt.encode())
    for image in images:
        signature.update(image.read_bytes())
    request = signature.hexdigest()
    receipt, answer = folder / 'receipt.json', folder / 'answer.txt'
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if prior.get('request') == request and prior['exit'] == 0:
            return parse(answer.read_text()) if answer.exists() else {}
    (folder / 'prompt.txt').write_text(prompt)
    text, got = desk.look(images, prompt, 300)
    if got.get('ok'):
        answer.write_text(text)
    receipt.write_text(json.dumps({'exit': 0 if got.get('ok') else 1, 'request': request, 'images': [p.name for p in images], 'error': got.get('error')}))
    return parse(text) if got.get('ok') else {}
'''},
    LOT: {'codex': '''
def codex(loc, images, instruction, *, vision):
    from pipeline import desk
    start = time.monotonic()
    if not vision:
        raise ValueError('pictures go through pipeline.desk.picture')
    text, got = desk.look(images, instruction, 300)
    if got.get('ok'):
        (loc/'message.txt').write_text(text)
    (loc/'events.jsonl').write_text('')
    (loc/'stderr.txt').write_text(got.get('error') or '')
    dump(loc/'cli.json', {'session': got.get('id'), 'exit': 0 if got.get('ok') else 1, 'seconds': round(time.monotonic()-start, 2)})
'''},
    'pipeline/v3/cleanslate/concrete.py': {'generate': '''
def generate(job: Path, attempt: str, prompt: str = PROMPT_GENERAL, alternate: Path | None = None) -> None:
    from pipeline import desk
    source = (alternate or job/'input.png').resolve()
    dest = (job/attempt).resolve()
    dest.mkdir()
    raw = dest/'raw.png'
    dump(dest/'request.json', {'referenced_image_paths': [str(source)], 'prompt': prompt, 'input_sha256': [sha(source)]})
    got = desk.picture([source], prompt, raw)
    dump(dest/'cli.json', {'session': got.get('id'), 'exit': 0 if got.get('ok') else 1, 'seconds': got.get('seconds')})
    dump(dest/'receipt.json', dict(session=got.get('id'), accepted=raw.is_file(), error=got.get('error'), calls=[True] if raw.is_file() else [],
                                   output_sha256=sha(raw) if raw.is_file() else None))
'''},
    'pipeline/v3/slab/review.py': {'codex': '''
def codex(loc: Path, images, instruction: str, timeout: int = 600) -> dict:
    from pipeline import desk
    start = time.monotonic()
    text, got = desk.look(images, instruction, timeout, effort='medium')
    if got.get('ok'):
        (loc / 'message.txt').write_text(text)
    (loc / 'events.jsonl').write_text('')
    (loc / 'stderr.txt').write_text(got.get('error') or '')
    record = dict(session=got.get('id'), exit=0 if got.get('ok') else 1, seconds=round(time.monotonic() - start, 2))
    c.dump(loc / 'cli.json', record)
    return record
'''},
    'pipeline/v3/front/masks.py': {'_shadow_tool': '''
def _shadow_tool():
    from .shadow import shadow_mask
    return shadow_mask
'''},
    'pipeline/v3/lines/natural/marks.py': {'palette_color': '''
def palette_color(c):
    return c if c in ('blue', 'white') else 'yellow'
'''},
    'pipeline/v3/lines/trace/session.py': {'agent_session': NO_SESSION},
    'pipeline/v3/lines/loop/trace.py': {'agent_session': NO_SESSION},
    'pipeline/v3/lines/reference.py': {'location': '''
def location(original: Path, center=None, address=None, cdp=None):
    if center is not None:
        lat, lon = map(float, center)
    elif address:
        from pipeline import desk
        desk.overhead()
    else:
        md = camera_metadata(original)
        lat, lon = md['lat'], md['lon']
    if lat is None or lon is None or not (-85 < lat < 85 and -180 <= lon <= 180):
        raise ValueError('Provide valid photo GPS or center')
    return lat, lon
''', **{n: OVERHEAD.format(name=n) for n in ('_get', 'county', 'google')}},
    'pipeline/v3/lines/registration.py': {'download': OVERHEAD.format(name='download')},
    'pipeline/v3/lines/trace/capture.py': {n: OVERHEAD.format(name=n) for n in ('google_large', 'county_large')},
}

EDITS = {
    'pipeline/finish_v2.py': [('regions = {"pylon_sign": (1530,2030,2250,2910), "savvy_building": (3530,2780,w,h),\n'
                               '                   "parking_lot": (1700,2850,4600,3900), "school_field": (0,1000,3200,1950), "full_image": (0,0,w,h)}',
                               'regions = {"full_image": (0,0,w,h)}')],
    'pipeline/v3/front/daylight.py': [
        (', SKY_REFERENCE', ''), (', reference: Path = SKY_REFERENCE', ''),
        ("    reference = Path(run.options.get('sky_reference', reference)).resolve()\n    if not reference.is_file():\n"
         "        raise StageError(f'Sky reference missing: {reference}; pass --option sky_reference=/private/reference.jpg')\n", ''),
        ("call([run.dir('photo') / info['generator_input'], Path(reference).resolve()], prompt, raw)", "call([run.dir('photo') / info['generator_input']], prompt, raw)"),
        ('finish(run.source, registered, reference, run.base,', 'finish(run.source, registered, run.source, run.base,'),
        (', sky_reference=str(reference)', '')],
    'pipeline/v3/lines/placement_v2/deliver.py': [(",\n                dentist=dict(status=status['end_single'], measured=rs['rows']['end_single']['measured']) if 'end_single' in status else None)", ')')],
    'pipeline/codex_images.py': [(' Image 2 is a reference ONLY for blue sky and soft puffy cumulus; do not copy its physical features.', '')],
    'pipeline/v3/front/common.py': [("SKY_REFERENCE = REPO / 'input/fraser/berj_edit.jpg'\n", '')],
    'pipeline/v3/front/masks.py': [('berj_call', 'check_call'), ("WEIGHTS = (Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/RE-028/yolo11x-seg.pt'),\n           REPO / '.deps/yolo11m-seg.pt')",
                                    "WEIGHTS = (Path('/opt/models/yolo11x-seg.pt'),)")],
    'pipeline/v3/scene/__init__.py': [('berj_verdict', 'verdict'), ("CATALOG = Path('/mnt/c/Users/Big A/custodian-shared/ourlian-re-visuals/catalog')", "CATALOG = Path('/job/work/scene-notes')")],
    'pipeline/v3/lines/loop/aerial.py': [("COUNTY = 'https://gis.macombgov.org/arcgis1/rest/services/FLEX2'", 'COUNTY = None')],
}


WEIGHTS = '/opt/models/yolo11x-seg.pt'
JUDGE = ("run.options.get('judge', '1')", "run.options.get('judge', '0')")     # the judge needs a GPT working session
OLD_FILL = ('the same weathered gray tone and brightness, the same fine grain, the same soft uneven wear and mottling. It must look like a real '
            'photograph of an older empty lot, not freshly paved.')
NEW_FILL = ('exactly its tone, brightness and colour, its grain, its wear and mottling. Do not make the pavement lighter, grayer, older or newer '
            'than it is in image 1.')
MORE = {
    'pipeline/v3/cleanslate/concrete.py': [("assert 'garbage truck' not in PROMPT_GENERAL and 'weathered' not in PROMPT_GENERAL\n", ''), ('neighboring weathered pavement', 'neighboring pavement')],
    'pipeline/v3/slab/clear.py': [(OLD_FILL, NEW_FILL)],
    'pipeline/v3/slab/review.py': [('leaving plain weathered pavement', 'leaving the same plain pavement image 2 shows around it')],
    'pipeline/v3/slab/spotfix.py': [JUDGE, ('Continue the existing wall, joints, curb, sidewalk and grass edge \'\n        \'where hidden', 'Continue whatever wall, joints, curb, sidewalk or grass edge is visible around the hidden part\'\n        \''),
                                    ('stretch or multiply the wheel stops', 'stretch or multiply any fixture')],
    'pipeline/v3/slab/plan.py': [('(shutter|glass|', '(glass|')],
    'pipeline/v3/slab/__main__.py': [("default=Path(__file__).resolve().parents[3] / '.deps/yolo11m-seg.pt'", f"default=Path('{WEIGHTS}')")],
    'pipeline/v3/front/clear.py': [JUDGE],
    'pipeline/v3/front/masks.py': [JUDGE, ('(looked for yolo11x-seg.pt and .deps/yolo11m-seg.pt)', '(/opt/models)')],
    'pipeline/v3/front/common.py': [("    subprocess.run(['git', 'init', '-q', str(path)], check=True)\n", '')],
    'pipeline/v3/front/review.py': [('LEFT is the original dusk photo.', 'LEFT is the original photo.')],
    'pipeline/v3/front/zone2.py': [('The target is fresh rubber on the roadway. Preserve every line, joint and crack; \'\n                   \'remove the curved rubber only.',
                                    'The target is a mark on the pavement. Preserve every line, joint and crack; \'\n                   \'remove that mark only.'),
                                   ('connected tire trace can be one instance', 'connected mark can be one instance'), ('Match the concrete/brick grain', 'Match the surrounding surface grain'),
                                   ("if route not in ('trace', 'clone'):", "if route != 'clone':"),            # the other route held one road's angle
                                   ('--van-mask', '--reserved-mask'), ('a.van_mask', 'a.reserved_mask')],
    'pipeline/v3/judge/outline.py': [('Include the flush grass-side gutter.', 'Include any gutter level with the pavement.')],
    'pipeline/v3/outline/__main__.py': [('drivable asphalt and flush \'\n              \'concrete gutter at grass, including', 'drivable pavement and any gutter \'\n              \'level with it, including')],
    'pipeline/v3/outline/vision.py': [('Asphalt, flush gutter next to grass,', 'Pavement, any gutter level with it,'), ('including its light cap', 'including any edge trim')],
    'pipeline/v3/outline/meaning.py': [("Look closely at the storefront faces, signs and paved corners in these three '\n                    'overlapping panels.", "Look closely at these three '\n                    'overlapping panels.")],
    'pipeline/v3/inspect/run.py': [("'vision','score'", "'vision'"), ('    elif a.mode==\'vision\':', '    else:'), ("    else:\n        from .score import score\n        score(a.input,a.key,a.result,a.out)\n", '')],
    'pipeline/v3/lane1/models.py': [("Path(__file__).resolve().parents[3]/'.deps/yolo11m-seg.pt'", f"'{WEIGHTS}'"), ("os.getenv('RE011_MODELS', '/tmp/opencode/re011-models')", "'/opt/models'")],
    L + 'loop/inputs.py': [("Path(__file__).resolve().parents[4] / '.deps/yolo11m-seg.pt'", f"Path('{WEIGHTS}')"), ('(.deps/yolo11m-seg.pt)', '(/opt/models)')],
    L + 'loop/trace.py': [('is\n  unreliable (can be 60 deg off): decide where it looks from what the photo shows.', 'may\n  be wrong: decide where it looks from what the photo shows.'),
                          (', including side lots and rows beside small buildings.', '.')],
    L + 'loop/judge.py': [("It is older, slightly\n    misaligned and blurry:", "It may be older, slightly\n    misaligned or blurry:")],
    L + 'loop/run.py': [("prog='python -m pipeline.v3.lines loop'", "prog='python -m pipeline.v3.lines.loop.run'")],
    L + 'finish/run.py': [("prog='python -m pipeline.v3.lines finish'", "prog='python -m pipeline.v3.lines.finish.run'")],
    L + 'finish/review.py': [('It is older and blurrier and does not show the vehicles;', 'It may be older or blurrier and may show other vehicles;')],
    L + 'natural/zones.py': [('- "color": "yellow" or "blue".', '- "color": "yellow", "blue" or "white", as the photo shows it.'), ('"Z22,Z23;Z26,Z27,Z28"', '"A,B;C"'), ('"Z26,Z27,Z28;Z33"', '"A,B,C;D"'),
                             ("The blue paint is old and FADED: faint blue\nsmudges, short blue fragments and pale blue hatch strokes ARE the marking.", 'The paint may be fresh or\nfaded; report only what it shows.'),
                             ('its shapes are often WRONG; never copy them, measure the real paint in\nimage 1.', 'its shapes are only a rough guide; measure the real paint in\nimage 1.')],
    L + 'natural/ada.py': [('The blue paint is old and\nFADED.', 'Any blue paint may be\nfresh or faded.'), ('Ordinary stalls have yellow/white lines.', "Ordinary stalls have lines in the lot's normal paint colour.")],
    L + 'natural/review.py': [('colour is right (yellow; blue for handicap and sign zones)', 'each marking has the colour it has in the original photo')],
    L + 'natural/standing.py': [('light (lamp) poles with their concrete bases, the pylon sign post and its footing,', 'light poles and their bases, sign posts and their footings,'), ('the utility/transformer box', 'utility boxes')],
    L + 'autotrace/lot.py': [('dropped_from_re058=', 'replaced_marks=')],
    L + 'place2/__main__.py': [("['run-capped','4G','timeout',", "['timeout',")],
    L + 'placement_v2/chat.py': [("**metrics(rows, zones),\n                 center_s=statuses(rows, zones)[0].get('center_s'))", '**metrics(rows, zones))')],
    L + 'placement_v2/fable.py': [("r.get('pair', r['id'][:-2] if r['id'].endswith(('_n', '_s')) else r['id'])", "r.get('pair', r['id'])")],
    L + 'placement_v2/__main__.py': [("'--extra-paint', '--dusk'", "'--extra-paint'"), ('Optional archived joint camera six-vector (.npy)', 'Optional starting camera (.npy: heading, x, y, depression, roll, height in ft)'), ("starts['archive']", "starts['given']")],
}
for _file, _swaps in MORE.items():
    EDITS[_file] = EDITS.get(_file, []) + _swaps

# Reached by a starting folder but not wanted, and nothing in the kit needs them.
ALLOW_REFUSED = set()
ALLOWED = {}
