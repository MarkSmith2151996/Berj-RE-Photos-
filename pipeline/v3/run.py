#!/usr/bin/env python3
"""Fraser v3. --standin is a separate no-GPT engineering run, never delivery approval."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lane5.common import CFG, ORIGINAL, X, digest, load, save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('original',type=Path);p.add_argument('--hands-off',action='store_true');p.add_argument('--standin',action='store_true')
    p.add_argument('--resume',action='store_true');p.add_argument('--run-number',type=int,default=1)
    p.add_argument('--stop-after',choices='0 1 1b 2 3 4 5 6 7 8 9 10'.split(),default='10')
    a=p.parse_args()
    if not a.standin: p.error('For current Fraser inputs use lane5/stages.py --round2 smoke or --round2 all')
    if a.original.resolve()!=ORIGINAL or a.run_number<1: p.error('Fraser source/run number mismatch')
    run=X/'lane5/standin-smoke' if a.standin else X/f'run-{a.run_number:02d}'
    run.mkdir(parents=True,exist_ok=True)
    with (run/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not a.standin:
            missing=[f'RE-{n:03}/report.md' for n in range(11,16) if not (X.parents[1]/f'RE-{n:03}/report.md').is_file()]
            if missing:
                save(X/'lane5/preflight.json',{'blocked':missing});sys.exit('Waiting for '+', '.join(missing))
        state=run/'stages.json'; rows=load(state) if state.exists() else {}
        if rows and not a.resume: p.error('existing run; use --resume')
        if not a.hands_off and not a.resume and input('Start Fraser run using Berj defaults? [y/N] ').lower()!='y':return
        env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':str(CFG['threads']),'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':str(CFG['threads'])}
        for stage in '0 1 1b 2 3 4 5 6 7 8 9 10'.split():
            row=rows.get(stage,{})
            if row.get('status')=='done':
                audit_only={X/'lane6/imagegen_receipts.json',X/'lane6/registration_metrics.json'} if stage=='0' else set()
                if any(not Path(path).is_file() or digest(Path(path))!=sha for path,sha in row['outputs'].items() if Path(path) not in audit_only):
                    raise ValueError(f'Cache changed at stage {stage}; use a new run number')
            else:
                cmd=[sys.executable,'-B',str(Path(__file__).with_name('lane5')/'stages.py'),str(run),stage]
                start=time.monotonic();rows[stage]={'status':'running','command':cmd};save(state,rows)
                with (run/f'stage-{stage}.log').open('a') as log:
                    code=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env).returncode
                rows[stage].update(seconds=time.monotonic()-start,status='failed' if code else 'done')
                if not code:
                    paths=load(run/f'outputs-{stage}.json');rows[stage]['outputs']={s:digest(Path(s)) for s in paths}
                save(state,rows)
                if code:sys.exit(f'Stage {stage} failed; see {run}/stage-{stage}.log')
            if stage==a.stop_after:break
        print(run)

if __name__=='__main__':main()
