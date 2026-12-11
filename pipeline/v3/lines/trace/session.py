"""Single workspace-write Codex vision session with image generation disabled."""
import json
import os
from pathlib import Path
import subprocess
import time


def agent_session(folder, images, prompt, effort='high', timeout=5400, *, model=None):
    """Run one session, writing a streaming event/progress log inside its workspace."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if effort not in ('low', 'medium', 'high', 'xhigh') or timeout <= 0:
        raise ValueError('Invalid reasoning effort or timeout')
    answer, events, error = (folder/name for name in ('answer.txt','events.jsonl','stderr.txt'))
    cmd = ['codex','exec','--ignore-user-config','--ignore-rules','--skip-git-repo-check',
           '--ephemeral','--json','--color','never','-C',str(folder),'-o',str(answer),
           '--disable','image_generation','-s','workspace-write',
           '-c',f'model_reasoning_effort="{effort}"']
    if model is not None:
        cmd.extend(['--model', model])
    for image in images:
        cmd.extend(['-i',str(Path(image).resolve())])
    env = {k:v for k,v in os.environ.items() if k not in ('OPENAI_API_KEY','CODEX_API_KEY')}
    start = time.monotonic()
    with events.open('wb') as out, error.open('wb') as err:
        try:
            result = subprocess.run(cmd+['--','-'],input=prompt.encode(),stdout=out,stderr=err,
                                    env=env,timeout=timeout)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = -1
        except OSError as exc:
            err.write(str(exc).encode())
            code = -2
    receipt = {'exit':code,'seconds':round(time.monotonic()-start,2),
               'error':error.read_text(errors='replace')[-1000:] if code else None}
    (folder/'receipt.json').write_text(json.dumps(receipt,indent=2))
    return receipt
