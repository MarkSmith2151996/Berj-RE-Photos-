"""Retain aligned zones as units and account for every input stroke."""
from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString, get_parts, polygonize, snap, unary_union

from .align import dens, groups, trees


def length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def trim_zones(lines, s):
    """Use closed outlines only; open outlines are not permission to invent a boundary."""
    parts, notes = {}, {}
    for ident, members in groups(lines, 'outline').items():
        if not ident:
            continue
        edges = [LineString(m.pts) for m in members if m.kind == 'zone_edge']
        if not edges:
            continue
        edges = unary_union(edges)
        network = unary_union(snap(edges,edges,s.outline_join_ft))
        polygon = unary_union(get_parts(polygonize(list(get_parts(network)))))
        for m in members:
            if m.kind != 'stripe':
                continue
            stroke = LineString(m.pts)
            if polygon.is_empty:
                notes[m.id] = 'outline open; stripe left unchanged'
            elif not polygon.covers(stroke):
                clipped = [p for p in get_parts(stroke.intersection(polygon)) if p.geom_type == 'LineString' and p.length > s.epsilon]
                parts[m.id] = [replace(m, id=m.id if len(clipped)==1 else f'{m.id}~clip{i}', pts=np.asarray(p.coords))
                               for i,p in enumerate(clipped)]
                notes[m.id] = 'stripe clipped to closed outline' if clipped else 'stripe wholly outside outline'
    return parts, notes


def samples(line, s):
    p = dens(line.pts, s.sample_ft)
    v = np.gradient(p, axis=0)
    return p, np.degrees(np.arctan2(v[:,1],v[:,0])) % 180


def direction_match(a,b,s):
    return abs((a-b+90)%180-90) < s.same_deg


def indexed(members, samples_by_line):
    p,t = zip(*(samples_by_line[m] for m in members))
    return cKDTree(np.vstack(p)), np.concatenate(t), np.repeat(np.arange(len(p)),[len(x) for x in p])


def runs(p, keep, s):
    breaks = np.flatnonzero(np.diff(np.r_[False, keep, False]))
    return [p[a:b] for a,b in zip(breaks[::2],breaks[1::2]) if b-a>=2 and (b-a)*s.sample_ft>=s.min_fill_ft]


def merge(drone, aerial, log, evidence, s):
    ledger = {f'{side}:{m.id}': dict(id=m.id, source=m.source, actions=[], outputs=[])
              for side, layer in [('drone',drone),('aerial',aerial)] for m in layer}
    outputs, fills, extensions, partners, parents = [], [], {}, defaultdict(list), {}

    def key(m):
        return parents.get(m, ('drone' if m.source in ('drone','native-strip') else 'aerial')+':'+m.id)

    def note(m,text):
        if text not in ledger[key(m)]['actions']:
            ledger[key(m)]['actions'].append(text)

    def emit(owner, path, tag, sources):
        rows = list(dict.fromkeys(key(m) for m in sources))
        result_id = f'line-{len(outputs)+1:04d}'
        for row in rows:
            ledger[row]['outputs'].append(result_id)
        group_ids = list(dict.fromkeys(m.group for m in sources if m.source not in ('drone','native-strip')))
        outputs.append(dict(id=result_id, kind=owner.kind, group=group_ids[0] if group_ids else owner.group,
                            group_move={g:log[g]['applied'] for g in group_ids if g in log}, tag=tag,
                            sources=[dict(id=ledger[r]['id'], layer=r.split(':',1)[0], source=ledger[r]['source']) for r in rows],
                            ground_ft=path.tolist()))

    parts, trimmed = trim_zones(aerial,s)
    assembled = []
    for m in aerial:
        if m.id in trimmed:
            note(m,trimmed[m.id])
        for part in parts.get(m.id,[m]):
            parents[part] = key(m)
            assembled.append(part)
    is_whole = lambda m: log.get(m.group,{}).get('whole_zone',False) and not m.glyph
    zone, remaining = [m for m in assembled if is_whole(m)], [m for m in assembled if not is_whole(m)]

    # Use the untrimmed fit to establish ownership, then draw the clipped stripes.
    zone_ref = groups([m for m in aerial if is_whole(m)],'kind')
    zone_indices = {k:(cKDTree(np.vstack([dens(m.pts,s.tree_step_ft) for m in v])),
                       np.repeat(np.arange(len(v)),[len(dens(m.pts,s.tree_step_ft)) for m in v]))
                    for k,v in zone_ref.items()}
    zone_support = defaultdict(list)
    dpool = []
    for d in drone:
        if d.kind in zone_indices and not d.glyph:
            tree, indices = zone_indices[d.kind]
            p = dens(d.pts,s.sample_ft)
            ds, jj = tree.query(p)
            covered = ds<s.same_ft
            if covered.mean()>=s.zone_overlap:
                hits = [zone_ref[d.kind][i] for i in sorted(set(indices[jj[covered]]))]
                for hit in hits:
                    zone_support[hit.group].append(d)
                note(d,'covered by snapped whole zone')
                for j,r in enumerate(runs(p,~covered,s)):
                    extra = replace(d,id=f'{d.id}~extra{j}',pts=r)
                    parents[extra] = key(d)
                    dpool.append(extra)
                continue
        dpool.append(d)
    for m in zone:
        note(m,'drawn with whole snapped zone')
        emit(m,m.pts,'both',[m,*zone_support[m.group]])

    caches = {m:samples(m,s) for m in [*dpool,*remaining] if not m.glyph}
    recorded, duplicates = defaultdict(list), defaultdict(list)
    kept = []
    for d in sorted(dpool,key=lambda m:-length(m.pts)):
        prev = recorded[d.kind]
        if prev and not d.glyph:
            p,t = caches[d]
            index, angles, owns = indexed(prev,caches)
            dist,j = index.query(p)
            cov = (dist<s.same_ft)&direction_match(t,angles[j],s)
            if cov.mean()>s.drone_duplicate:
                for i in set(owns[j[cov]]):
                    duplicates[prev[i]].append(d)
                note(d,'merged into an overlapping drone trace')
                continue
        if not d.glyph:
            prev.append(d)
        kept.append(d)
    kd = {k:indexed(v,caches) for k,v in recorded.items() if v}
    for a in remaining:
        if a.glyph or a.kind not in kd:
            fills.append((a,a.pts))
            continue
        p,t = caches[a]
        index,angles,owns = kd[a.kind]
        dist,j = index.query(p)
        cov = (dist<s.same_ft)&direction_match(t,angles[j],s)
        candidates = [recorded[a.kind][i] for i in sorted(set(owns[j[cov]]))]
        a_tree = cKDTree(p)
        good = []
        for d in candidates:
            q, angle = caches[d]
            dd, ii = a_tree.query(q)
            if ((dd<s.same_ft)&direction_match(angle,t[ii],s)).mean()>=s.drone_overlap:
                good.append(d)
        for d in good:
            partners[d].append(a)
        if cov.mean()>=s.aerial_overlap and len(a.pts)==2 and good:
            # One drone-position owner, even when several contiguous fragments support the line.
            existing = [m for m in good if m in extensions]
            free = [m for m in good if m not in extensions]
            if free and not existing:
                p0 = np.vstack([caches[d][0] for d in free]); c = p0.mean(0)
                axis = np.linalg.svd(p0-c,full_matrices=False)[2][0]
                t0 = (np.vstack([p0,a.pts])-c)@axis
                owner = max(free,key=lambda m:length(m.pts))
                extensions[owner] = (np.array([c+t0.min()*axis,c+t0.max()*axis]),free)
                for m in free:
                    if m is not owner:
                        extensions[m] = None
            note(a,'same line as drone; drawn once at drone position')
            continue
        # A nearby but wrong-direction line can never veto fill.
        fill = runs(p,~cov,s)
        fills.extend((a,q) for q in fill)
        note(a,'uncovered stretches offered as fill' if fill else 'covered by drone or below minimum fill length')

    def visibility(path):
        pavement,paint,lot = evidence.at(dens(path,s.tree_step_ft))
        return pavement.mean(),paint.mean(),(paint&pavement).sum()/max(1,pavement.sum()),lot.mean()

    for d in kept:
        owned = extensions.get(d,(d.pts,[d]))
        if owned is None:
            note(d,'combined with another fragment of the same line')
            continue
        path, bundle = owned
        air = [a for fragment in bundle for a in partners[fragment]]
        v, p, _, lot = visibility(path) if not air else (1.,1.,1.,1.)
        if not air and v<s.low_pavement and p<s.low_pavement and (not evidence.masked or lot<s.low_pavement):
            note(d,'dropped: off pavement'); continue
        note(d,'drawn with aerial' if air else 'drawn from drone')
        emit(d,path,'both' if air else 'drone-only',[*bundle,*air,*(b for a in bundle for b in duplicates[a])])
    for a,p in fills:
        v, bare, share, lot = visibility(p)
        if v<s.low_pavement and bare<s.low_pavement and (not evidence.masked or lot<s.low_pavement):
            note(a,'fill dropped: off pavement')
        elif v>s.clear_pavement and share<s.clear_no_paint:
            note(a,'fill dropped: clear pavement without paint')
        else:
            note(a,'kept as aerial fill')
            emit(a,p,'aerial-only',[a])
    for row in ledger.values():
        if not row['actions']:
            row['actions'].append('no retained stretch')
    return outputs, list(ledger.values()), assembled
