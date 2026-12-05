"""ChatGPT-login backend with durable launch reservations and cached receipts."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from threading import Lock


def image_tool_calls(session):
    if not session:
        return []
    log = next((Path.home()/'.codex/sessions').rglob(f'*{session}.jsonl'),None)
    if log is None:
        return []
    found = []
    with log.open() as stream:
        for line in stream:
            try:
                event = json.loads(line).get('payload',{})
            except ValueError:
                continue
            if event.get('type') not in ('custom_tool_call','function_call'):
                continue
            raw = event.get('input',event.get('arguments',''))
            if event.get('name') in ('image_gen','imagegen','image_gen__imagegen') or re.search(r'\bimage_gen__imagegen\s*\(', raw):
                found.append(raw)
    return found


class Codex:
    def __init__(self, root: Path, vision_limit=300, generation_limit=8, model=None, ephemeral=False):
        self.root, self.model = root.resolve(), model
        self.ephemeral = ephemeral
        self.limits = {'vision':min(vision_limit,300),'generation':min(generation_limit,8)}
        self.lock = Lock()

    def reserve(self, folder, kind):
        with self.lock:
            ledger = self.root/'budget.jsonl'
            key = str(folder.resolve().relative_to(self.root))
            records = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
            if any(r['path']==key for r in records):
                return 'prior reserved launch has no matching complete receipt'
            if sum(r['kind']==kind for r in records) >= self.limits[kind]:
                return f'{kind} cap reached'
            with ledger.open('a') as f:
                f.write(json.dumps({'path':key,'kind':kind})+'\n')
            return None

    def execute(self, folder, images, prompt, kind):
        folder.mkdir(parents=True,exist_ok=True)
        receipt = folder/'receipt.json'
        out = folder/'answer.txt'
        env = {k:v for k,v in os.environ.items() if k not in ('OPENAI_API_KEY','CODEX_API_KEY')}
        token = hashlib.sha256((kind+str(self.model)+prompt).encode())
        for p in images:
            token.update(hashlib.sha256(p.read_bytes()).digest())
        request = token.hexdigest()
        if receipt.exists():
            result = json.loads(receipt.read_text())
            if result.get('request') == request:
                return out.read_text() if out.exists() else '', result
        error = self.reserve(folder,kind)
        if error:
            return '', {'error':error,'exit':None}
        (folder/'prompt.txt').write_text(prompt)
        cmd = ['codex','exec','--ignore-user-config','--ignore-rules','--skip-git-repo-check',
               '--json','--color','never','-C',str(folder.resolve()),'-o',str(out.resolve())]
        if self.ephemeral: cmd += ['--ephemeral']
        cmd += ['--disable','image_generation','-s','read-only'] if kind=='vision' else [
               '--enable','image_generation','-s','workspace-write']
        if self.model:
            cmd += ['-m',self.model]
        cmd += ['-c','model_reasoning_effort="low"']
        for image in images:
            cmd += ['-i',str(image.resolve())]
        try:
            run = subprocess.run(cmd+['--','-'],input=prompt.encode(),env=env,capture_output=True,
                                 timeout=105 if kind=='vision' else 250)
            code, stdout, stderr = run.returncode, run.stdout, run.stderr
        except subprocess.TimeoutExpired as exc:
            code, stdout, stderr = -1, exc.stdout or b'', b'Codex CLI timeout'
        except OSError as exc:
            code, stdout, stderr = -2, b'', str(exc).encode()
        (folder/'events.jsonl').write_bytes(stdout)
        (folder/'stderr.txt').write_bytes(stderr)
        session, errors = None, []
        for line in stdout.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            session = ev.get('thread_id',session)
            if ev.get('type') == 'error':
                errors.append(ev.get('message','Codex error'))
        result = dict(exit=code, session=session, request=request,
                      error=(errors[-1] if errors else stderr.decode(errors='replace').strip()[-500:]) if code else None)
        receipt.write_text(json.dumps(result))
        return out.read_text() if code==0 and out.exists() else '', result

    def vision(self, folder, images, prompt):
        text, result = self.execute(folder,images,prompt,'vision')
        try:
            value = json.loads(text[text.index('{'):text.rindex('}')+1])
            return value if isinstance(value,dict) else {}, result
        except ValueError:
            return {}, dict(result,error=result.get('error') or 'No valid JSON answer')

    def repaint(self, folder, image, category_prompt):
        path = folder/'repaint.png'
        args = json.dumps(dict(referenced_image_paths=[str(image.resolve())],prompt=category_prompt))
        prompt = ('Use the built-in image generation tool exactly once. Use exactly these JSON arguments; do '
                  'not alter or add to the image prompt: '+args+'. In the tool REPL this is '
                  '`await tools.image_gen__imagegen('+args+')`. Copy the returned PNG unchanged to '
                  +str(path.resolve())+'. Do not use an API, CLI fallback, or draw the image yourself. '
                  'Report the path and stop.')
        _, result = self.execute(folder,[image],prompt,'generation')
        raw = image_tool_calls(result.get('session'))
        accepted = (result['exit']==0 and path.is_file() and len(raw)==1 and
                    any((category_prompt in call or json.dumps(category_prompt)[1:-1] in call)
                        and str(image.resolve()) in call for call in raw))
        audit = dict(result,builtin_calls=len(raw),accepted=accepted,
                     error=None if accepted else result.get('error') or 'No verbatim one-call imagegen receipt/output')
        (folder/'repaint-audit.json').write_text(json.dumps(audit))
        return path if accepted else None, audit
