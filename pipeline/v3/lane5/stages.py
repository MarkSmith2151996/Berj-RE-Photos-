"""Isolated stage processes. Only run.py owns the run lock and completion receipts."""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path[:0]=[str(Path(__file__).resolve().parents[i]) for i in (1,2,3)]
from lane5.common import CFG, ORIGINAL, REF, ROOT, V1, V3, X, digest, image, load, png, reserve, save
import cv2
import numpy as np

if len(sys.argv)>1 and sys.argv[1]=='--round2':
    from lane5.round2 import main
    main(sys.argv[2:]); sys.exit(0)

run=Path(sys.argv[1]);stage=sys.argv[2]; smoke=run.parent==X/'lane5'
cv2.setNumThreads(CFG['threads'])
invroot=X/('standin' if smoke else 'lane1');keep=X/('standin' if smoke else 'lane2')/'keep_mask.png'
inv=invroot/'inventory.json'; base=run/'base.png';window=run/'windows.png'; assembled=run/'assembled.png'
final=run/'grade-medium.png'; delivery=run/'delivery';outputs=[]


def lockcheck():
    dest=run/'checks/lock';dest.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,'-B',str(V3/'checks/verify_lock.py'),str(X/'checks.lock.json'),'--out-dir',str(dest)],check=True)


def execute():
    if stage=='0':
        sources=[ORIGINAL,V1,REF,inv,keep,V3/'config.yaml',ROOT/'pipeline/recipes/v1_base.md']
        sources += [invroot/i['mask'] for i in load(inv)['items'] if i.get('mask')]
        if not smoke:
            lockcheck();sources += [X/'checks.lock.json',X/'lane2/markings_map.json',X/'lane2/markings_label.png']
            sources += [p for folder in ('lane3','lane6') for p in (X/folder).glob('*.json')]
        for p in (ORIGINAL,V1): image(p)
        save(run/'provenance.json',{'mode':'standin' if smoke else 'live','inputs':{str(p):digest(p) for p in sources}})
        if not (run/'calls.json').exists():save(run/'calls.json',[])
        return [run/'provenance.json',*sources]
    if stage=='1':
        selected=V1;reason='Stand-in exercise; fresh generation disabled'
        if not smoke:
            from codex_images import call
            from process_outputs import register
            from lane5.color import daylight
            from lane5.gates import base_gate
            raw=run/'generations/raw.png'; receipt=raw.with_suffix('.receipt.json')
            prompt=next(s[2:] for s in (ROOT/'pipeline/recipes/v1_base.md').read_text().splitlines() if s.startswith('> '))
            try:
                if reserve(run,'base','daylight'): call([ORIGINAL,REF],prompt,raw)
                r=load(receipt)
                if not r['accepted'] or len(r['tool_calls'])!=1 or not r['tool_calls'][0]['verbatim']:raise ValueError('verbatim generation audit failed')
                reg=run/'generations/registered.png';save(run/'registration.json',register(ORIGINAL,raw,reg))
                fresh=run/'generations/fresh.png';daylight(ORIGINAL,reg,REF,fresh)
                selected,reason=base_gate(run,fresh)
            except (OSError,ValueError,RuntimeError,KeyError) as exc:reason=f'Fresh base not verified: {exc}'
        shutil.copyfile(selected,base);save(run/'base-gate.json',{'selected':str(selected),'reason':reason});return [base,run/'base-gate.json']
    if stage=='1b':
        d=run/'windows';d.mkdir(exist_ok=True);record=d/'window_changes.json'
        if smoke:
            shutil.copyfile(base,window);save(record,{'status':'standin; windows held'})
        else:
            from lane6.windows import fix_windows
            from checks.identity import check_identity
            for p in (X/'lane6').glob('*'):
                if p.name=='windows.json' or p.name.endswith('_mask.png') or (digest(base)==digest(V1) and p.name.endswith('_candidate.png')):shutil.copyfile(p,d/p.name)
            edited=fix_windows(base,d);masks=[image(d/f'{k}_mask.png',True) for k in ('windows','glass','lamps')]
            r=check_identity(image(base),image(edited),masks,image(keep,True),run/'checks/windows');
            if not r['pass']:raise ValueError('Window containment failed')
            shutil.copyfile(edited,window)
        return [record,window]
    items=load(inv)['items']
    if stage=='2':
        ids=[i['id'] for i in items];assert len(set(ids))==len(ids)
        for i in items:
            if i['decision'] not in ('remove','flag','keep'):raise ValueError(i)
        save(run/'inventory.json',load(inv));return [run/'inventory.json']
    if stage=='3':
        k=image(keep,True);paths=[]
        for i in items:
            if i['decision']=='remove' and not smoke:
                p=run/f"masks/{i['id']}.png";png(p,cv2.bitwise_and(image(invroot/i['mask'],True),cv2.bitwise_not(k)));paths.append(p)
        return paths
    if stage=='4':
        idx=X/'lane3/candidates.json';out=run/'candidate-index.json';save(out,load(idx) if not smoke and idx.exists() else {'crops':[]});return [out]
    if stage=='5':
        if not smoke: raise ValueError('Use stages.py --round2 all for current live assembly')
        rows=[]
        for i in items:
            path=run/f"items/{i['id']}/decision.json"
            if not path.exists():
                row={'id':i['id'],'reason':('stand-in: no authorized removals' if smoke else i.get('reason',i['decision']))}
                save(path,row)
            rows.append(load(path))
        save(run/'assembly.json',rows);return [run/'assembly.json',*[Path(c['path']) for r in rows for c in r.get('layers',[])]]
    if stage=='6':
        frame=image(window);union=np.zeros(frame.shape[:2],np.uint8)
        for row in load(run/'assembly.json'):
            for c in row.get('layers',[]):
                if c['name']!=row.get('winner'):continue
                x,y=c['origin'];a=cv2.imread(c['path'],-1);h,w=a.shape[:2];m=a[...,3];np.copyto(frame[y:y+h,x:x+w],a[...,:3],where=(m!=0)[...,None]);union[y:y+h,x:x+w]|=m
        png(run/'filled.png',frame);png(run/'union.png',union);return [run/'filled.png',run/'union.png']
    if stage=='7':
        frame=image(run/'filled.png');mask=image(run/'union.png',True);k=image(keep,True);changes=[];flags=[]
        if mask.any():
            from lane4.markings_repair import restore_markings
            mapping=load(X/'lane2/markings_map.json');labels=cv2.imread(str(X/'lane2/markings_label.png'),-1)
            if labels is None or labels.shape!=mask.shape:raise ValueError('Invalid markings labels')
            segments=[s for s in mapping.get('segments',[]) if 'strips' in s and 'homography' in s]
            repair={'source_image':image(window),'paint_mask':np.uint8(labels!=0)*255,'forbidden':k,'segments':segments,
                    'flags':([] if segments else ['No source-verified rectified paint strips; no lines reconstructed'])}
            repaired,changes,flags=restore_markings(frame.copy(),mask,repair)
            np.copyto(frame,repaired,where=(mask!=0)[...,None])
        np.copyto(frame,image(window),where=(k!=0)[...,None]);png(assembled,frame)
        if not smoke:
            from checks.identity import check_identity
            if not check_identity(image(window),frame,[mask],k,run/'checks/removal')['pass']:raise ValueError('Removal containment failed')
        save(run/'markings_changes.json',{'changes':changes,'flags':flags});return [assembled,run/'markings_changes.json']
    if stage=='8':
        from lane5.color import grade
        src=image(assembled); paths=[]
        for name,s in CFG['grade'].items():
            p=run/f'grade-{name}.png';png(p,grade(src,s));paths.append(p)
        return paths
    if stage=='9':
        from lane5.delivery import review
        review(run,items,base,final)
        if not smoke or (X/'checks.lock.json').exists():
            lockcheck();from lane5.gates import score
            cards={s:score(run,s,p) for s,p in [('original',ORIGINAL),('v1',V1),('base',base),('assembly',assembled),('final',final)]}
            from lane5.gates import global_metrics
            if global_metrics(cards['final'])['mean_hsv_saturation'] < global_metrics(cards['assembly'])['mean_hsv_saturation']:raise ValueError('Grade lowered saturation')
        else:cards={'blocked':'No verified checks available at stand-in run time'}
        save(delivery/'scorecard.json',cards);return list(p for p in delivery.rglob('*') if p.is_file())
    if stage=='10':
        from lane5.delivery import layered
        layered(run,base,window,final,keep);rows=load(run/'assembly.json');removed=[r['id'] for r in rows if r.get('winner')]
        changes={'base':load(run/'base-gate.json'),'windows':load(run/'windows/window_changes.json'),'markings':load(run/'markings_changes.json'),'removed':removed,'weather':'golden-hour medium','standin':smoke}
        save(delivery/'changes.json',changes);save(delivery/'needs_berj.json',{'base':changes['base'],'windows':changes['windows'],'grade':'medium by default','markings':changes['markings']['flags'],'items':[r for r in rows if not r.get('winner')]})
        (delivery/'disclosure.txt').write_text(('ENGINEERING STAND-IN — NOT A CLIENT DELIVERY\n' if smoke else '')+'Dusk converted to daylight. Weather enhancement: golden-hour grade.\nWindow/lamp changes: '+str(changes['windows'])+'\nRemoved temporary item IDs: '+(', '.join(map(str,removed)) or 'none')+'\n')
        return [delivery/n for n in ('Fraser.psd','changes.json','needs_berj.json','disclosure.txt')]
    raise ValueError(stage)

if __name__=='__main__':save(run/f'outputs-{stage}.json',[str(p) for p in execute()])
