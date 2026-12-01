"""Post-lock verification for a stand-in package built before publication of the checks."""
import subprocess
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lane5.common import CFG, ORIGINAL, V1, V3, X, image, save
import cv2


def main():
    cv2.setNumThreads(CFG['threads']);d=X/'lane5/verified-standin';run=X/'lane5/standin-smoke'
    subprocess.run([sys.executable,'-B',str(V3/'checks/verify_lock.py'),str(X/'checks.lock.json'),'--out-dir',str(d/'lock')],check=True)
    from checks.identity import check_identity
    from lane5.gates import score,global_metrics
    result=check_identity(image(V1),image(run/'assembled.png'),[image(run/'union.png',True)],image(X/'standin/keep_mask.png',True),d/'identity')
    cards={name:score(d,name,path) for name,path in [('original',ORIGINAL),('v1',V1),('base',run/'base.png'),('final',run/'grade-medium.png')]}
    summary={name:global_metrics(card) for name,card in cards.items()};save(d/'summary.json',{'global':summary,'identity':result,'scorecard_pass':{name:c['pass'] for name,c in cards.items()}})
    return int(not result['pass'] or not cards['final']['pass'] or summary['final']['mean_hsv_saturation']<summary['base']['mean_hsv_saturation'])

if __name__=='__main__':sys.exit(main())
