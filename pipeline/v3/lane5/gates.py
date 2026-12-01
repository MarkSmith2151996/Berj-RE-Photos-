"""Locked metrics screen candidates; only a blinded, independent verdict can select one."""
import json
import cv2
from .common import ORIGINAL, REF, V1, image, load, reserve, save


def score(run,name,path):
    from checks.scorecard import scorecard
    src=image(ORIGINAL);ref=cv2.resize(cv2.imread(str(REF)),src.shape[1::-1],interpolation=cv2.INTER_AREA)
    return scorecard(src,image(path),ref,run/'checks'/name,baseline=image(V1))


def global_metrics(card):return card['metrics']['zones']['global']


def judge(run,key,choices,boxes,question):
    from checks.blind_compare import blind_compare
    from codex_images import call
    dest=run/'checks'/key;keypath=run/'keys'/f'{key}.json';result=dest/'verdict.json'
    if result.exists():return load(result)['winner']
    if not reserve(run,'vision',key):return None
    blind_compare(choices,boxes,dest,keypath)
    answer=dest/'answer.txt';prompt=question+' Use only the attached blind sheet. Reply only with JSON {"choice":"A"}, B, or NONE. Choose NONE if neither is acceptable. Do not use tools or inspect any files.'
    rec=call([dest/'blind-100pct.png'],prompt,answer,vision=True,timeout=180);win=None
    if rec['accepted']:
        try:win=load(keypath)['labels'].get(json.loads(answer.read_text())['choice'])
        except (ValueError,KeyError,TypeError):pass
    save(result,{'winner':win,'session':rec['session_id']});return win


def base_gate(run,fresh):
    from checks.scorecard import ZONES
    old=score(run,'gate-v1',V1);new=score(run,'gate-fresh',fresh);a,b=global_metrics(old),global_metrics(new)
    win=judge(run,'base-blind',{'fresh':image(fresh),'V1':image(V1)},list(ZONES.values()),'Which version best preserves sharp text, natural color and daylight detail without structural changes?')
    if new['pass'] and win=='fresh' and all(b[k]>=a[k] for k in ('laplacian_variance','mean_lab_chroma','mean_hsv_saturation')):return fresh,'Scorecard and blind gate passed'
    return V1,'Fresh did not clear both the numeric and independent blind gates'
