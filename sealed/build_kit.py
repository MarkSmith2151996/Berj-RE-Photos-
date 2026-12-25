"""Build the kit: a cleaned copy of the photo tools for a session that must not know any property we have worked on.

    .venv/bin/python -m sealed.build_kit --out /mnt/e/sealed-photo/kit [--names PRIVATE_NAMES.txt]

The live pipeline is only read. Every step is a rule, so a rebuild after a pipeline change is one command:

1. Start from ROOTS and follow the imports. Nothing else is copied, and LEFT_OUT may never be reached.
2. Take every comment and docstring out (they hold task numbers, property names and results). The program itself must stay
   the same: the syntax tree before and after is compared.
3. Swap in the picture desk (``kit_src/desk.py``) wherever a module started GPT itself, and apply EDITS.
4. Add ``kit_src`` (checking tools, TOOLS.md) and scan everything for names, task numbers, coordinates and host paths. Any
   finding stops the build.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tokenize

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SOURCE = HERE / 'kit_src'
V3 = 'pipeline.v3.'

ROOTS = [V3 + r for r in (
    'front', 'toolbox', 'outline', 'judge', 'slab', 'inspect.run', 'inspect.v3', 'lines.from_front', 'lines.finish', 'lines.natural',
    'lines.autotrace', 'lines.loop', 'lines.line_keep', 'lines.magnet', 'lines.anchored', 'lines.onetoone', 'lines.lotclean',
    'lines.placement_v2', 'lines.wipe', 'lines.camera')]
# Publishing, delivery, graders and anything written for one property.
LEFT_OUT = re.compile(r'(^|\.)(test_\w+|publish|deliver_\w+|fraser\w*|concrete_review|refine|operations|report|slab_review|slab_round2|layered\w*)$'
                      r'|placement_v2\.(review|calibration|vehicles|zones|fit)$|loop\.regress$|inspect\.score$|lead\.(?!jobs$|settings$)\w+$'
                      r'|\.lane[0-6]\.(?!models$)|\.lane[0-6]$|slab\.deliver$|inspect\.(deliver|report)|v3\.finder|\.yardstick|\.grade\.__main__')
KEEP_PACKAGES = {V3 + 'lane1'}        # an empty package that only carries the detector helper


# ------------------------------------------------------------------ which files
def modules() -> dict[str, Path]:
    found = {}
    for path in (REPO / 'pipeline').rglob('*.py'):
        if '__pycache__' not in path.parts:
            found['.'.join(path.relative_to(REPO).with_suffix('').parts).removesuffix('.__init__')] = path
    return found


def imports(name: str, path: Path, text: str, known: dict[str, Path]) -> set[str]:
    package = name if path.name == '__init__.py' else name.rpartition('.')[0]
    out = set()
    for node in ast.walk(ast.parse(text)):
        wanted = []
        if isinstance(node, ast.Import):
            wanted = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parts = package.split('.')
                base = '.'.join(parts[:len(parts) - node.level + 1] + ([node.module] if node.module else []))
            wanted = [base] + [f'{base}.{a.name}' for a in node.names]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith('pipeline.'):
            wanted = [node.value, node.value + '.__main__']
        for w in wanted:
            out |= {m for m in (w, 'pipeline.' + w) if m in known}
    return out


def closure(known: dict[str, Path], cleaned) -> tuple[dict[str, str], dict[str, list[str]]]:
    """The modules the kit needs, with their cleaned text: a cut-down module no longer pulls in what only the cut part used."""
    todo = [m for m in known if any(m == r or m.startswith(r + '.') for r in ROOTS)]
    chosen, refused = {}, {}
    todo = [(m, 'a starting point') for m in todo]
    while todo:
        name, why = todo.pop()
        if name in chosen or name not in known:
            continue
        if LEFT_OUT.search(name) and name not in KEEP_PACKAGES:
            refused.setdefault(name, []).append(why)
            continue
        chosen[name] = cleaned(name, known[name])
        todo += [(m, name) for m in imports(name, known[name], chosen[name], known)]
        parent = name.rpartition('.')[0]
        while parent:
            todo.append((parent, name))
            parent = parent.rpartition('.')[0]
    return chosen, refused


# ------------------------------------------------------------------ cleaning one file
class NoDoc(ast.NodeTransformer):
    """The same tree without docstrings, for the before-and-after comparison."""

    def strip(self, node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or ([] if isinstance(node, ast.Module) else [ast.Pass()])
        return node

    visit_Module = visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = strip


def tree(text: str) -> str:
    return ast.dump(NoDoc().visit(ast.parse(text)))


def bare(text: str) -> str:
    """Source without comments and docstrings, laid out as before."""
    lines = text.splitlines(keepends=True)
    drop: list[tuple[int, int, str]] = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and ast.get_docstring(node, clean=False) is not None:
            d = node.body[0]
            drop.append((d.lineno, d.end_lineno, '' if len(node.body) > 1 or isinstance(node, ast.Module) else 'pass'))
    for first, last, instead in drop:
        head = lines[first - 1]
        node_line = head[:len(head) - len(head.lstrip())]
        if head.lstrip()[:1] in '\'"rRbBuU' and (last == first or True) and re.match(r'\s*[rRuUbB]{0,2}["\']', head):
            tail = ''
            end = lines[last - 1]
            if last == first or True:
                quote = '"""' if '"""' in end else "'''" if "'''" in end else None
                if quote:
                    tail = end.rsplit(quote, 1)[1].strip().lstrip(';').strip()
            lines[first - 1] = f'{node_line}{instead or tail}\n' if (instead or tail) else '\n'
            for i in range(first, last):
                lines[i] = ''
        else:                                   # def f(): """..."""  on one line
            lines[first - 1] = re.sub(r'(:\s*)[rR]?("""|\'\'\').*?\2\s*;?', r'\1' + (instead or ''), head, count=1)
    text = ''.join(lines)
    out, rows = [], text.splitlines(keepends=True)
    cuts = {}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            cuts[tok.start[0]] = tok.start[1]
    for number, row in enumerate(rows, 1):
        if number in cuts:
            row = row[:cuts[number]].rstrip()
            if not row:
                continue
            row += '\n'
        out.append(row)
    return re.sub(r'\n{4,}', '\n\n\n', ''.join(out)).lstrip('\n')


def replace_function(text: str, name: str, new: str) -> str:
    """Swap one top-level function or method body for ``new`` (written at column 0)."""
    owner, _, method = name.rpartition('.')
    body = ast.parse(text).body
    if owner:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == owner).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == method)
    pad = ' ' * node.col_offset
    rows = text.splitlines(keepends=True)
    fresh = ''.join(pad + r if r.strip() else r for r in new.strip('\n').splitlines(keepends=True)) + '\n'
    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
    return ''.join(rows[:first - 1]) + fresh + ''.join(rows[node.end_lineno:])


def drop_name(text: str, name: str) -> str:
    """Take one top-level function, class or constant out; ``__main__`` means the last 'run as a script' block."""
    def owns(n):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            return n.name == name
        if isinstance(n, ast.Assign):
            return any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
        return name == '__main__' and isinstance(n, ast.If) and '__main__' in ast.dump(n.test)
    node = next(n for n in ast.parse(text).body if owns(n))
    rows = text.splitlines(keepends=True)
    first = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
    return ''.join(rows[:first - 1] + rows[node.end_lineno:])


def names_in(node) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {n.value.id for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}


def defined(node) -> set[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split('.')[0] for a in node.names}
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        return {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return set()


def keep_only(text: str, wanted: list[str]) -> tuple[str, list[str]]:
    """Cut a module down to some names and whatever they use, imports included. Returns the text and what went."""
    body = ast.parse(text).body
    owner = {n: i for i, node in enumerate(body) for n in defined(node)}
    missing = [w for w in wanted if w not in owner]
    if missing:
        raise SystemExit(f'not found to keep: {missing}')
    keep, todo = set(), [owner[w] for w in wanted]
    while todo:
        i = todo.pop()
        if i not in keep:
            keep.add(i)
            todo += [owner[n] for n in names_in(body[i]) if n in owner]
    rows, out, gone = text.splitlines(keepends=True), [], []
    for i, node in enumerate(body):
        first = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
        future = isinstance(node, ast.ImportFrom) and node.module == '__future__'
        if i in keep or future:
            piece = ''.join(rows[first - 1:node.end_lineno])
            if isinstance(node, ast.ImportFrom) and not future:        # only the imported names still in use
                used = set().union(*(names_in(body[k]) for k in keep)) | set(wanted)
                node.names = [a for a in node.names if (a.asname or a.name) in used]
                piece = ast.unparse(node) + '\n'
            out.append(piece + ('\n\n' if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else ''))
        else:
            gone += sorted(defined(node)) if not isinstance(node, (ast.Import, ast.ImportFrom)) else []
    return ''.join(out), gone


def take(text: str, name: str) -> str:
    rows = text.splitlines(keepends=True)
    node = next(n for n in ast.parse(text).body if name in defined(n))
    return ''.join(rows[node.lineno - 1:node.end_lineno]) + '\n'


def no_doc_use(text: str) -> str:
    """Code that quoted its own docstring gets an empty text instead."""
    return re.sub(r'(?:\b\w+\.)?__doc__(?:\.\w+\([^()]*\)|\[[^\]]*\])*', "''", text)


TASK = r'(?:RE|CT|II|EE)-\d{2,4}[a-z]?'


def no_task_numbers(text: str) -> str:
    """Help texts and notes name the task a rule came from; the number means nothing here."""
    text = re.sub(rf' ?\((?:{TASK})(?: [a-z][^()]*)?\)', '', text)
    text = re.sub(rf'(?:as in|at its|the|a|from) {TASK}\b(?=[;,.\'")])', 'the earlier way', text)
    text = re.sub(rf'{TASK} (?:rule|fix) (\d)', r'rule \1', text)
    text = re.sub(rf'{TASK}[ :]?', '', text)
    return re.sub(r'RE\d{3}_', 'KIT_', text)


# ------------------------------------------------------------------ build
def names_list(extra: Path | None) -> list[str]:
    """Property words. The private list stays outside the (public) repository."""
    words = ['fraser', 'baldwin', 'hillsdale']
    if extra:
        words += [w.strip().lower() for w in extra.read_text().splitlines() if w.strip() and not w.startswith('#')]
    return sorted(set(words))


def scan(root: Path, words: list[str], allowed: dict) -> list[dict]:
    rules = [('property name', re.compile('|'.join(r'(?<![a-z])' + re.escape(w) for w in words), re.I)),
             ('task number', re.compile(r'(?<![A-Za-z])(RE|CT|II|EE)[-_ ]?\d{2,4}(?!\d)')),
             ('host path', re.compile(r'/mnt/[a-z]/|/home/dev|custodian|ourlian|\.codex/|\.claude|\.secrets', re.I)),
             ('map position', re.compile(r'(?<![\d.])-?(?:4[1-7]|8[2-9])\.\d{3,}')),
             ('photo file', re.compile(r'\b(?:DJI|DSC|IMG)_?\d{3,}', re.I)),
             ('web address', re.compile(r'https?://(?!www\.w3\.org)[^\s"\']+'))]
    hits = []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.name == 'MANIFEST.json':
            continue
        try:
            rows = path.read_text().splitlines()
        except UnicodeDecodeError:
            hits.append(dict(file=str(path.relative_to(root)), line=0, kind='not text', text=''))
            continue
        for n, row in enumerate(rows, 1):
            for kind, rule in rules:
                for m in rule.finditer(row):
                    if not any(a in row for a in allowed.get(kind, ())):
                        hits.append(dict(file=str(path.relative_to(root)), line=n, kind=kind, text=row.strip()[:160]))
                        break
    return hits


def long_lists(root: Path) -> list[dict]:
    """Literal number tables: the shape a photo's coordinates would take. Reported for a person to look at."""
    found = []
    for path in sorted(root.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
                numbers = [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and type(n.value) in (int, float)]
                big = [v for v in numbers if abs(v) >= 300]
                if len(numbers) >= 8 or len(big) >= 4:
                    found.append(dict(file=str(path.relative_to(root)), line=node.lineno, numbers=len(numbers), over_300=len(big)))
    seen, out = set(), []
    for f in found:
        if (f['file'], f['line']) not in seen:
            seen.add((f['file'], f['line']))
            out.append(f)
    return out


def build(out: Path, names: Path | None, check_only: bool = False) -> dict:
    sys.path.insert(0, str(SOURCE))
    from rules import ALLOWED, ASSEMBLE, DROP, EDITS, FUNCTIONS, KEEP_ONLY, ALLOW_REFUSED          # noqa: E402
    known = modules()
    changed, used = {}, set()

    def cleaned(name: str, path: Path) -> str:
        rel = str(path.relative_to(REPO))
        text = path.read_text()
        if name in KEEP_PACKAGES:
            return ''
        clean = bare(text)
        if tree(text) != tree(clean):
            raise SystemExit(f'{rel}: taking the comments out changed the program')
        notes = changed.setdefault(rel, [])
        if rel in KEEP_ONLY:
            clean, gone = keep_only(clean, KEEP_ONLY[rel])
            notes.append(f'kept only {", ".join(KEEP_ONLY[rel])} and what they use; took out {", ".join(gone)}')
        for gone in DROP.get(rel, []):
            clean = drop_name(clean, gone)
            notes.append(f'took out {gone}')
        for function, new in FUNCTIONS.get(rel, {}).items():
            clean = replace_function(clean, function, new)
            notes.append(f'function {function}' + ('' if new.strip() else ' taken out'))
        for old, new in EDITS.get(rel, []):
            if old not in clean:
                raise SystemExit(f'{rel}: expected text is gone: {old[:90]!r}')
            clean = clean.replace(old, new)
            notes.append(f'{" ".join(old.split())[:70]!r} -> {" ".join(new.split())[:70]!r}')
        if not notes:
            del changed[rel]
        used.add(rel)
        clean = no_task_numbers(no_doc_use(clean))
        ast.parse(clean)
        return clean

    chosen, refused = closure(known, cleaned)
    stray = {m: why for m, why in refused.items() if m not in ALLOW_REFUSED and '.test_' not in m and any(w != 'a starting point' for w in why)}
    fresh = out.with_name(out.name + '.new')
    shutil.rmtree(fresh, ignore_errors=True)
    for name, text in sorted(chosen.items()):
        target = fresh / known[name].relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    for rel, parts in ASSEMBLE.items():                    # small helpers taken out of files that stay behind
        pieces = [take(bare((REPO / source).read_text()), name) for source, name in parts['from']]
        (fresh / rel).write_text(parts['head'] + '\n\n' + '\n\n'.join(pieces))
        changed[rel] = [f'assembled from {source}: {name}' for source, name in parts['from']]
    unused = (set(EDITS) | set(FUNCTIONS) | set(DROP) | set(KEEP_ONLY)) - used
    if unused:
        raise SystemExit(f'rules for files that are not in the kit: {sorted(unused)}')
    for path in SOURCE.rglob('*'):
        if path.is_file() and path.name != 'rules.py' and '__pycache__' not in path.parts:
            target = fresh / path.relative_to(SOURCE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            if path.read_bytes()[:2] == b'#!':
                target.chmod(0o755)
    hits = scan(fresh, names_list(names), ALLOWED)
    files = {str(p.relative_to(fresh)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(fresh.rglob('*')) if p.is_file()}
    left = sorted(str(p.relative_to(REPO)) for m, p in known.items() if m not in chosen)
    report = dict(files=len(files), modules=len(chosen), left_out=left, refused=refused, changed=changed, findings=hits, number_tables=long_lists(fresh))
    if stray:
        print('REACHED BUT LEFT OUT:', json.dumps(stray, indent=1))
    if hits or stray:
        for h in hits:
            print(f"{h['kind']:14} {h['file']}:{h['line']}  {h['text']}")
        print(f'{len(hits)} findings; the kit was not replaced. Look in {fresh}')
        report['ok'] = False
        return report
    (fresh / 'MANIFEST.json').write_text(json.dumps(files, indent=1))
    if not check_only:
        shutil.rmtree(out, ignore_errors=True)
        fresh.rename(out)
    report['ok'] = True
    print(f'kit: {len(files)} files, {len(chosen)} modules, {len(left)} left out, 0 findings')
    return report


def main() -> int:
    p = argparse.ArgumentParser(description='Build the cleaned kit for the sealed workspace')
    p.add_argument('--out', type=Path, default=Path('/mnt/e/sealed-photo/kit'))
    p.add_argument('--names', type=Path, default=Path('/mnt/e/sealed-photo/private/names.txt'), help='private list of property words, one per line')
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    report = build(a.out, a.names if a.names.is_file() else None)
    if a.report:
        a.report.write_text(json.dumps(report, indent=1))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
