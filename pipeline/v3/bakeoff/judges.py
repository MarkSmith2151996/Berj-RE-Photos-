"""RE-027 frozen judging protocol; the RE-026 implementation stays untouched."""
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..yardstick import fakehole as f, metrics as m

BLIND_PROMPT = """Judge the attached grid as an independent real-estate photo retoucher. Use only the attached image. Each tile shows the same scene; assess the central region, not the identical surroundings. IDs are anonymous. Rank every visible ID from most to least natural, with no ties. Look for (1) body/shadow ghosts, (2) visible patch boundaries, smoothing, seams, or repeated texture, (3) unnatural tone or invented cracks/stains, and (4) interrupted/duplicated paint or wires. Give an absolute pass only if no obvious edit is visible at the shown scale; zero passes is valid. Return only JSON with keys rank (all IDs exactly once, best first), pass (array of passing IDs), notes (object keyed by ID, brief worst visible issue or 'none'). Do not inspect any file or invoke tools."""


def yardstick(truth, result, case):
    """Use the frozen raw scores; waive paint only for a deliberately paint-free site."""
    h, tracks = case.hole, case.tracks
    if case.real:
        return m.real_score(result, h | case.shadow, h, case.keep, case.trace, tracks,
                            structure_known=case.structure_known)
    if case.kind not in ('plain', 'wire'):
        return m.fake_score(truth, result, h, tracks)
    expected = m.continuity(truth, h, tracks)
    actual = m.continuity(result, h, tracks)
    check = [{**a, 'truth_connected': e['connected']} for e, a in zip(expected, actual, strict=True)]
    vals = f.score(truth, result, h)
    certified = [a for a in check if a['truth_connected']]
    verdict = m.verdict({**vals, 'continuity': certified}, expect_paint=False,
                        structure_known=case.kind == 'plain' or bool(certified))
    return {**verdict, 'continuity': check, 'paint_applicable': False}


def copy_move(result, case):
    """Native high-pass 12px block search; independently spaced queries; two hits flag."""
    d = f.band(f.lab_l(result), .55, 1.9)
    h = case.hole
    size = 12
    query = h & ~f.dil(case.trace, 5)
    search = ~(case.keep | case.shadow | f.dil(case.trace, 3))

    def windows(mask):
        return cv2.boxFilter(mask.astype('float32'), -1, (size, size), normalize=False,
                             anchor=(0, 0))[:d.shape[0]-size+1, :d.shape[1]-size+1] >= size**2-.5

    q, s = windows(query), windows(search)
    hits, n = [], 0
    for y, x in np.argwhere(q & (np.arange(q.shape[0])[:, None] % 13 == 0)
                            & (np.arange(q.shape[1])[None, :] % 13 == 0)):
        tile = d[y:y+size, x:x+size]
        if tile.std() < .28:
            continue
        n += 1
        corr = cv2.matchTemplate(d, tile, cv2.TM_CCOEFF_NORMED)
        corr[~s] = -1
        corr[max(0,y-17):y+18, max(0,x-17):x+18] = -1
        for j, i in np.argwhere(corr >= .94):
            other = d[j:j+size, i:i+size]
            if .72 <= other.std()/tile.std() <= 1.4:
                hits.append({'query_xy': [int(x), int(y)], 'match_xy': [int(i), int(j)],
                             'correlation': float(corr[j, i])})
                break
    return {'pass': len(hits) < 2 if n >= 3 else None, 'queries': n, 'hits': len(hits), 'matches': hits[:32]}


def features(result, case):
    """Nonoverlapping native patches with guarded band statistics and absolute positions."""
    l = f.lab_l(result)
    block = 16
    yy, _ = np.where(case.hole)
    r = f.dil(case.hole, 120) & ~f.dil(case.hole | case.paint | case.keep | case.shadow | case.trace, 9)
    r &= (np.arange(l.shape[0])[:, None] >= yy.min()-12) & (np.arange(l.shape[0])[:, None] <= yy.max()+12)
    q = ~f.dil(~case.hole | case.trace, 4)
    rows = []
    for y in range((-case.y) % 20, l.shape[0]-block+1, 20):
        for x in range((-case.x) % 20, l.shape[1]-block+1, 20):
            sl = np.s_[y:y+block, x:x+block]
            label = 1 if q[sl].all() else 0 if r[sl].all() else None
            if label is None:
                continue
            surface = l[sl].copy()
            bands = [f.band(surface,a,b) for a,b in m.BANDS.values()]
            grad = np.hypot(cv2.Sobel(surface,cv2.CV_32F,1,0),cv2.Sobel(surface,cv2.CV_32F,0,1))
            v = []
            for t in [*bands,grad]:
                v.extend((float(t.std()), float(np.abs(t).mean()), float(np.abs(t).max())))
            v.append(float(l[sl].mean()))
            rows.append([x+case.x, y+case.y, label, v])
    return rows


def classifier(sites):
    """Per-photo, per-candidate spatial CV. Purge nearby training tiles and duplicates."""
    by_site = {k: [] for k in sites}
    for parity_y in range(2):
        for parity_x in range(2):
            test_tiles = lambda x, y: (x//60%2, y//60%2) == (parity_x, parity_y)
            test = [(k, x,y,c,v) for k, data in sites.items() for x,y,c,v in data if test_tiles(x,y)]
            if not test:
                continue
            pos = np.array([(x,y) for _,x,y,_,_ in test]); train = {}
            for data in sites.values():
                for x,y,c,v in data:
                    if not test_tiles(x,y) and np.min(np.max(np.abs(pos-(x,y)), axis=1)) >= 35:
                        train.setdefault((x,y), (c,v))
            if sum(c for c,_ in train.values()) < 4 or sum(1-c for c,_ in train.values()) < 4:
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=500))
            model.fit([v for _,v in train.values()], [c for c,_ in train.values()])
            for (k,_,_,c,_), p in zip(test, model.predict([v for *_,v in test]), strict=True):
                by_site[k].append((c, int(p)))
    out = {}
    for k, pairs in by_site.items():
        n = [sum(c == t for c,_ in pairs) for t in (0,1)]
        rates = [sum(c == t and c == p for c,p in pairs)/n[t] if n[t] else None for t in (0,1)]
        balanced = sum(rates)/2 if min(n) else None
        out[k] = {'pass': bool(.4 <= balanced <= .6) if min(n) >= 8 else None,
                  'balanced_accuracy': balanced, 'accuracy': sum(c==p for c,p in pairs)/len(pairs) if pairs else None,
                  'real_n': n[0], 'fill_n': n[1], 'class_recalls': rates}
    return out
