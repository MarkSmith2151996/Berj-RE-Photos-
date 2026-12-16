"""Retain aligned zones as units and account for every input stroke."""
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree
from shapely import LineString, get_parts, polygonize, snap, unary_union

from .align import Line, dens, groups, trees
from .rows import MOVES, decide, fine_tune, place as row_place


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


def straight_segments(pts, tol):
    """Vertex index pairs of a polyline's straight segments (Douglas-Peucker split points at `tol` ft)."""
    keep, stack = {0, len(pts)-1}, [(0, len(pts)-1)]
    while stack:
        i, j = stack.pop()
        if j-i < 2:
            continue
        chord, mid = pts[j]-pts[i], pts[i+1:j]-pts[i]
        size = np.linalg.norm(chord)
        off = np.abs(chord[0]*mid[:,1]-chord[1]*mid[:,0])/size if size > 0 else np.linalg.norm(mid,axis=1)
        k = int(np.argmax(off))
        if off[k] > tol:
            keep.add(i+1+k)
            stack += [(i,i+1+k),(i+1+k,j)]
    idx = sorted(keep)
    return list(zip(idx[:-1],idx[1:]))


def unit(v):
    return v/np.linalg.norm(v)


def heading(u):
    return np.degrees(np.arctan2(u[1],u[0])) % 180


def assign(a, segments, pieces, caches, s):
    """Per drone piece, the straight aerial segment each sample runs along (-1: none). Same distance and direction
    test as the same-line rule; the first and last segments also take samples past the aerial line's free ends."""
    out = {}
    for d in pieces:
        q, angles = caches[d]
        best, which = np.full(len(q),np.inf), np.full(len(q),-1)
        for k,(i,j) in enumerate(segments):
            p0, size = a.pts[i], np.linalg.norm(a.pts[j]-a.pts[i])
            u = unit(a.pts[j]-p0)
            t = np.clip((q-p0)@u, -np.inf if k == 0 else 0., np.inf if k == len(segments)-1 else size)
            dist = np.linalg.norm(q-p0-t[:,None]*u,axis=1)
            ok = (dist<s.same_ft) & direction_match(angles,heading(u),s) & (dist<best)
            best[ok], which[ok] = dist[ok], k
        out[d] = which
    return out


def weighted_fit(chunks):
    """Straight line through drone samples, each piece weighted by its length; `chunks` holds (samples, ft per sample)."""
    q = np.vstack([p for p,_ in chunks])
    w = np.concatenate([np.full(len(p),ft) for p,ft in chunks])
    c = (q*w[:,None]).sum(0)/w.sum()
    x = q-c
    return q, c, np.linalg.eigh((x*w[:,None]).T@x)[1][:,-1]


def spread_about(q, c, u):
    r = (q-c)@np.array([-u[1],u[0]])
    return float(r.max()-r.min())


def fit_check(chunks, chords, s):
    """Fit, then refuse when the pieces spread wider than same_ft or the fit turns more than max_angle_deg from any chord.
    The spread is taken about the fit and about a line along the pieces' own length-weighted direction, so parallel
    pieces offset from each other (which a tilted fit could bridge) count as disagreeing."""
    q, c, u = weighted_fit(chunks)
    if u@chords[0] < 0:
        u = -u
    own = np.zeros((2,2))
    for p,ft in chunks:
        if len(p) >= 2 and np.ptp(p,axis=0).any():
            v = np.linalg.eigh(np.cov((p-p.mean(0)).T))[1][:,-1]
            own += len(p)*ft*np.outer(v,v)
    spread = spread_about(q,c,u)
    if own.any():
        spread = max(spread,spread_about(q,c,np.linalg.eigh(own)[1][:,-1]))
    angle = max(float(np.degrees(np.arccos(min(1.,abs(u@v))))) for v in chords)
    why = (f'drone pieces disagree (spread {spread:.2f} ft > same_ft {s.same_ft} ft)' if spread > s.same_ft else
           f'fitted angle {angle:.1f} deg off the aerial (limit {s.max_angle_deg} deg)' if angle > s.max_angle_deg else '')
    return (c, u), dict(spread_ft=round(spread,3), angle_deg=round(angle,2)), why


def at_angle(chunks, v, p0):
    """Join angle 'row' (RE-087): the straight line at the fixed direction `v` through the drone samples' length-
    weighted centroid, which is the length-weighted least-squares offset across the line at that angle. `p0` is a point
    on the line's posed aerial segment, to report the offset. Returns ((c, v), receipt stats)."""
    q = np.vstack([p for p,_ in chunks])
    w = np.concatenate([np.full(len(p),ft) for p,ft in chunks])
    c = (q*w[:,None]).sum(0)/w.sum()
    n = np.array([-v[1],v[0]])
    return (c,v), dict(join_angle='row',row_offset_ft=round(float((c-p0)@n),3),
                       row_spread_ft=round(spread_about(q,c,v),3))


def row_direction(members, mates):
    """The row angle of a joined line made of aerial `members` (RE-087): the length-weighted mean chord direction of
    the members whose group has row-mates, oriented along the first member's chord; None when every member is alone in
    its group (that line keeps its drone angle)."""
    rowed = [m for m in members if mates.get(m.group,0) >= 2]
    if not rowed:
        return None
    own = np.zeros((2,2))
    for m in rowed:
        v = m.pts[-1]-m.pts[0]
        size = np.linalg.norm(v)
        if size > 0:
            own += size*np.outer(v/size,v/size)
    u = np.linalg.eigh(own)[1][:,-1]
    return -u if u@(members[0].pts[-1]-members[0].pts[0]) < 0 else u


def corner(first, second, vertex, s):
    """Shared vertex of two consecutive segment lines: their intersection when it lies within twice same_ft of the
    aerial corner; otherwise the midpoint of the corner's projections onto both lines."""
    (c1,u1),(c2,u2) = first, second
    try:
        x = c1+np.linalg.solve(np.column_stack([u1,-u2]),c2-c1)[0]*u1
        if np.linalg.norm(x-vertex) <= 2*s.same_ft:
            return x
    except np.linalg.LinAlgError:
        pass
    return (c1+((vertex-c1)@u1)*u1+c2+((vertex-c2)@u2)*u2)/2


def per_piece_ft(d, caches):
    return length(d.pts)/len(caches[d][0])


def segment_fits(a, segments, which, caches, s):
    """The join's evidence for one aerial line: for each straight segment carrying a drone piece of at least
    min_piece_ft, the length-weighted fit of its pieces (fit_check). Returns ([(k, chunks, line)], receipt, '') or
    (fits so far, receipt, reason) when a fit is refused or no segment is seen."""
    fits, receipt = [], []
    for k,(i,j) in enumerate(segments):
        chord = unit(a.pts[j]-a.pts[i])
        chunks = [(caches[d][0][w==k],per_piece_ft(d,caches)) for d,w in which.items() if (w==k).any()]
        longest = max((len(p)*ft for p,ft in chunks),default=0.)
        if longest >= s.min_piece_ft:
            line, stats, why = fit_check(chunks,[chord],s)
            receipt.append(dict(segment=k,drone_ft=round(sum(len(p)*ft for p,ft in chunks),2),**stats))
            if why:
                return fits, receipt, f'segment {k}: {why}' if len(segments) > 1 else why
            fits.append((k,chunks,line))
    if not fits:
        return fits, receipt, f'no straight segment has a drone piece of at least min_piece_ft ({s.min_piece_ft} ft)'
    return fits, receipt, ''


def place(a, segments, which, caches, s, anchored=False, fixed=False):
    """One aerial line drawn once on its drone pieces: each straight segment with a drone piece of at least
    min_piece_ft on it follows the pieces' length-weighted fit; segments the drone does not see keep the aerial
    position; consecutive segments share their corner; the ends reach the furthest end of either source.
    With `fixed` (join_angle 'row' and the line has row-mates, RE-087) a seen segment keeps its posed aerial direction
    and the pieces set only its offset (at_angle); the fit refusals are unchanged.
    In a row moved by row follow (`anchored`), a seen segment keeps its fit only within fine_tune_ft/fine_tune_deg
    of the row pose, and is otherwise drawn on the row pose. Returns (path, receipt, '') or (None, receipt, reason)."""
    fits, receipt, why = segment_fits(a,segments,which,caches,s)
    if why:
        return None, receipt, why
    lines, seen = [(a.pts[i],unit(a.pts[j]-a.pts[i])) for i,j in segments], {}
    for n,(k,chunks,line) in enumerate(fits):
        seen[k] = np.vstack([p for p,_ in chunks])
        if fixed:
            line, stats = at_angle(chunks,lines[k][1],lines[k][0])
            receipt[n].update(stats)
        if anchored:
            line, tune, kept = fine_tune(line,lines[k],[seen[k]],s)
            receipt[n].update(row_pose=kept,fine_tune=tune)
        lines[k] = line
    def end(k, vertex, pick):
        c, u = lines[k]
        t = [(vertex-c)@u, *(((seen[k]-c)@u).tolist() if k in seen else [])]
        return c+pick(t)*u
    path = [end(0,a.pts[0],min)]
    for k,(i,j) in enumerate(segments):
        if k:
            path.append(corner(lines[k-1],lines[k],a.pts[i],s))
        if k not in seen:
            path.extend(a.pts[i+1:j])
    path.append(end(len(segments)-1,a.pts[-1],max))
    return np.asarray(path), receipt, ''


def off_path(path, d, caches, s):
    """Samples of drone piece d that do not run along the drawn path (same distance and direction test)."""
    p, t = samples(Line('', '', '', path, ''), s)
    dist, j = cKDTree(p).query(caches[d][0])
    return ~((dist<s.same_ft) & direction_match(caches[d][1],t[j],s))


def straight_extent(c, u, points):
    t = (np.vstack(points)-c)@u
    return np.array([c+t.min()*u,c+t.max()*u])


FILL_NOTES = ('uncovered stretches offered as fill', 'covered by drone or below minimum fill length')


def link_and_fold(joins, plain, kept, extensions, partners, caches, evidence, ledger, key, note, linked_away, s,
                  anchors=frozenset(), direction=None):
    """Join rule, after every aerial line is placed. (1) Aerial breaks: a straight joined line and a collinear same-kind
    straight line (joined, or aerial with no same-line drone piece) within link_gap_ft become one line, unless the
    break is clear pavement without paint in the photo; stripes clipped from one outline stay apart. (2) Fragments:
    a drone piece with no aerial partner that runs along a straight joined line (same-line test against the joined
    position) is folded into it when the refit still passes. A refused link or fold is logged and changes nothing.
    With `direction` (join_angle 'row', RE-087), a refit that passes is redrawn at its members' row angle
    (row_direction), the pieces setting only the offset; members all alone in their groups keep the drone angle."""
    def clear(p0, p1):
        # Inside the break only: its two ends lie on the lines' own paint.
        inside = dens(np.array([p0,p1]),s.tree_step_ft)[1:-1]
        if not len(inside):
            return False
        pavement, paint, _ = evidence.at(inside)
        return pavement.mean()>s.clear_pavement and (paint&pavement).sum()/max(1,pavement.sum())<s.clear_no_paint

    def frame(J):
        return J['path'][0], unit(J['path'][-1]-J['path'][0])

    def chords(members):
        return [unit(m.pts[-1]-m.pts[0]) for m in members]

    def held(line, members, chunks, stats):
        if direction is not None:
            v = direction(members)
            if v is not None:
                line, more = at_angle(chunks,v,members[0].pts[0])
                stats.update(more)
        # A line in a moved row keeps a refit only within the fine-tune limits of its row pose.
        ref = next((m for m in members if m in anchors),None)
        if ref is None:
            return line
        line, tune, kept_on_row = fine_tune(line,(ref.pts[0],unit(ref.pts[-1]-ref.pts[0])),[p for p,_ in chunks],s)
        stats.update(row_pose=kept_on_row,fine_tune=tune)
        return line

    nodes = [('joined',J,J['path'],J['members']) for J in joins if J['straight']]
    nodes += [('plain',a,a.pts,[a]) for a,_ in plain if len(straight_segments(a.pts,s.straight_tol_ft))==1]
    root = list(range(len(nodes)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for i,(kind_i,_,px,mi) in enumerate(nodes):
        if kind_i != 'joined':
            continue
        c,u = frame(nodes[i][1])
        n = np.array([-u[1],u[0]])
        for j,(kind_j,_,py,mj) in enumerate(nodes):
            if j == i or (kind_j == 'joined' and j < i) or mj[0].kind != mi[0].kind:
                continue
            if {key(m) for m in mj} & {key(m) for m in mi}:
                continue
            if np.abs((py-c)@n).max() > s.same_ft or np.degrees(np.arccos(min(1.,abs(unit(py[-1]-py[0])@u)))) > s.max_angle_deg:
                continue
            tx, ty = (px-c)@u, (py-c)@u
            gap = max(ty.min()-tx.max(), tx.min()-ty.max())
            if gap > s.link_gap_ft:
                continue
            if gap > 0:
                lo, hi = (tx.max(),ty.min()) if ty.min() >= tx.max() else (ty.max(),tx.min())
                if clear(c+lo*u,c+hi*u):
                    for m,other in [*((m,mj) for m in mi),*((m,mi) for m in mj)]:
                        note(m,f'real gap kept: {gap:.2f} ft of clear pavement without paint in the aerial break to '+
                               ', '.join(x.id for x in other))
                    continue
            root[find(j)] = find(i)
    components = defaultdict(list)
    for i in range(len(nodes)):
        components[find(i)].append(nodes[i])
    for group in components.values():
        if len(group) < 2:
            continue
        Js = [x[1] for x in group if x[0] == 'joined']
        members = [m for x in group for m in x[3]]
        chunks = [c for J in Js for c in J['chunks']]
        line, stats, why = fit_check(chunks,chords(members),s)
        if why:
            for m in members:
                note(m,f'not linked across the aerial break: {why}')
            continue
        c,u = held(line,members,chunks,stats)
        for J in Js:
            joins.remove(J)
        joins.append(dict(members=members,pieces=[d for J in Js for d in J['pieces']],straight=True,chunks=chunks,
                          fits=[f for J in Js for f in J['fits']]+[dict(linked=[m.id for m in members],**stats)],
                          path=straight_extent(c,u,[*(m.pts for m in members),*(p for p,_ in chunks)])))
        for kind,b,_,_ in group:
            if kind == 'plain':
                linked_away.add(b)
                row = ledger[key(b)]
                row['actions'] = [x for x in row['actions'] if not x.startswith('old rule') and x not in FILL_NOTES]
                row['merge_rule'] = [x for x in row.get('merge_rule',[]) if x['part'] != b.id]
    fragments = sorted((d for d in kept if not d.glyph and d not in extensions and not partners[d] and d in caches),
                       key=lambda m:-length(m.pts))
    for f in fragments:
        q, angles = caches[f]
        best = None
        for J in joins:
            if not J['straight'] or J['members'][0].kind != f.kind:
                continue
            c,u = frame(J)
            t = np.clip((q-c)@u,0.,np.linalg.norm(J['path'][-1]-c))
            dist = np.linalg.norm(q-c-t[:,None]*u,axis=1)
            ok = (dist<s.same_ft) & direction_match(angles,heading(u),s)
            if ok.mean() >= s.drone_overlap and (best is None or dist[ok].mean() < best[0]):
                best = (dist[ok].mean(),J,ok)
        if best is None:
            continue
        _,J,ok = best
        chunks = J['chunks']+[(q[ok],per_piece_ft(f,caches))]
        line, stats, why = fit_check(chunks,chords(J['members']),s)
        if why:
            note(f,f'runs along joined line {J["members"][0].id} but not folded in: {why}')
            continue
        c,u = held(line,J['members'],chunks,stats)
        J.update(chunks=chunks,path=straight_extent(c,u,[*(m.pts for m in J['members']),*(p for p,_ in chunks)]))
        J['pieces'].append(f)
        J['fits'].append(dict(folded=f.id,**stats))
        extensions[f] = None


def follow_rows(aerial, remaining, assembled, recorded, kd, caches, parents, key, note, log, evidence, hold, s):
    """Row follow (RE-086, rows.py), between the drone bookkeeping and the join. Evidence per aerial line is the
    join's own: its same-line drone pieces from the fit pool (held-out strokes excluded, pieces already taken by an
    earlier line excluded, in the join's order) and segment_fits. Each logged group gets one action in
    log[group]['row_follow']; lines of a moved group are replaced by their moved copies and returned as anchors."""
    items, taken = defaultdict(list), set()
    for a in remaining:
        if a.glyph or a.kind not in kd:
            continue
        _, good = same_line(a,kd,recorded,caches,s)
        free = [d for d in good if d not in taken and key(d).split(':',1)[1] not in hold]
        if not free:
            continue
        segments = straight_segments(a.pts,s.straight_tol_ft)
        fits, _, why = segment_fits(a,segments,assign(a,segments,free,caches,s),caches,s)
        if why:
            continue
        taken.update(free)
        for k,chunks,(c,u) in fits:
            i,j = segments[k]
            t = (np.vstack([p for p,_ in chunks])-c)@u
            items[a.group].append(dict(line=key(a).split(':',1)[1],p0=a.pts[i],p1=a.pts[j],u=u,
                                       ends=c+np.outer([t.min(),t.max()],u),weight=sum(len(p)*ft for p,ft in chunks)))
    members = groups([m for m in aerial if not m.glyph])
    for g,entry in log.items():
        if entry.get('whole_zone'):
            entry['row_follow'] = dict(action='unchanged',reason='whole snapped zone: drawn whole at its RE-080 pose, '
                                                                 'not on the join path')
            continue
        entry['row_follow'] = decide(members[g],items.get(g,[]),entry['applied'],entry['zone'],evidence,s)
    moved = {}
    for m in remaining:
        r = log.get(m.group,{}).get('row_follow')
        if m.glyph or r is None or r['action'] not in MOVES:
            continue
        moved[m] = row_place(m,r)
        if m in parents:
            parents[moved[m]] = parents[m]
        caches[moved[m]] = samples(moved[m],s)
        note(m,f"{r['action']} with its group {m.group}: shift {r['shift_ft']:.2f} ft, turn {r['turn_deg']:.2f} deg")
    return [moved.get(m,m) for m in remaining], [moved.get(m,m) for m in assembled], set(moved.values())


def same_line(a, kd, recorded, caches, s):
    """The join's same-line test: (coverage of aerial line a by same-kind drone samples, the drone pieces that run along
    a for at least drone_overlap of their own length)."""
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
    return cov, good


def merge(drone, aerial, log, evidence, s, hold=frozenset()):
    ledger = {f'{side}:{m.id}': dict(id=m.id, source=m.source, actions=[], outputs=[])
              for side, layer in [('drone',drone),('aerial',aerial)] for m in layer}
    outputs, fills, extensions, partners, parents = [], [], {}, defaultdict(list), {}
    join = s.merge_rule == 'join'
    if s.merge_rule not in ('join','split'):
        raise ValueError(f'Unknown merge_rule: {s.merge_rule}')
    if s.join_angle not in ('row','drone'):
        raise ValueError(f'Unknown join_angle: {s.join_angle}')
    # RE-087: row-mates per aerial group (non-glyph lines, before stripe trimming, as row follow counts them).
    row_angle = join and s.join_angle == 'row'
    mates = Counter(m.group for m in aerial if not m.glyph)
    joins, plain, joined_note, linked_away = [], [], {}, set()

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
        moves = {g:log[g]['row_follow']['applied'] for g in group_ids
                 if log.get(g,{}).get('row_follow',{}).get('action') in MOVES}
        outputs.append(dict(id=result_id, kind=owner.kind, group=group_ids[0] if group_ids else owner.group,
                            group_move={g:log[g]['applied'] for g in group_ids if g in log}, **({'row_move':moves} if moves else {}),
                            tag=tag,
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
    anchors = set()
    if join and s.row_follow:
        remaining, assembled, anchors = follow_rows(aerial,remaining,assembled,recorded,kd,caches,parents,key,note,
                                                    log,evidence,hold,s)
    for a in remaining:
        if a.glyph or a.kind not in kd:
            if join:
                note(a,'old rule: not a line' if a.glyph else 'old rule: no drone line of this kind')
            fills.append((a,a.pts))
            continue
        p,t = caches[a]
        cov, good = same_line(a,kd,recorded,caches,s)
        for d in good:
            partners[d].append(a)
        if join:
            free = [d for d in good if d not in extensions]
            path, receipt = None, []
            if free:
                segments = straight_segments(a.pts,s.straight_tol_ft)
                which = assign(a,segments,free,caches,s)
                path, receipt, why = place(a,segments,which,caches,s,a in anchors,
                                           row_angle and mates.get(a.group,0) >= 2)
            else:
                why = 'its drone pieces are already drawn with another line' if good else 'no same-line drone piece'
            if path is not None:
                chunks = [(caches[d][0][w>=0],per_piece_ft(d,caches)) for d,w in which.items()]
                joins.append(dict(members=[a],pieces=free,path=path,fits=receipt,chunks=chunks,straight=len(segments)==1))
                for d in free:
                    extensions[d] = None
                continue
            ledger[key(a)].setdefault('merge_rule',[]).append(dict(part=a.id,old_rule=why,fits=receipt))
            note(a,f'old rule: {why}')
            if not good:
                plain.append((a,len(fills)))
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
    if join:
        link_and_fold(joins,plain,kept,extensions,partners,caches,evidence,ledger,key,note,linked_away,s,anchors,
                      (lambda members: row_direction(members,mates)) if row_angle else None)
        for J in joins:
            names = ', '.join(m.id for m in J['members'])
            owner = max(J['pieces'],key=lambda m:length(m.pts))
            extensions[owner] = (J['path'],J['pieces'])
            for d in J['pieces']:
                if d is not owner:
                    extensions[d] = None
                joined_note[d] = f'joined into aerial line {names}'
                for j,r in enumerate(runs(caches[d][0],off_path(J['path'],d,caches,s),s)):
                    rest = replace(d,id=f'{d.id}~rest{j}',pts=r)
                    parents[rest] = key(d)
                    kept.append(rest)
                    note(d,'part off the joined line kept as its own stroke')
            partners[owner].extend(m for m in J['members'] if m not in partners[owner])
            for m in J['members']:
                ledger[key(m)].setdefault('merge_rule',[]).append(dict(part=m.id,joined=[x.id for x in J['members']],
                                                                      pieces=[d.id for d in J['pieces']],fits=J['fits']))
                note(m,'joined: drawn once on its drone pieces' if len(J['members'])==1 else
                       'joined: drawn once on its drone pieces, linked across an aerial break with '+
                       ', '.join(x.id for x in J['members'] if x is not m))

    def visibility(path):
        pavement,paint,lot = evidence.at(dens(path,s.tree_step_ft))
        return pavement.mean(),paint.mean(),(paint&pavement).sum()/max(1,pavement.sum()),lot.mean()

    for d in kept:
        owned = extensions.get(d,(d.pts,[d]))
        if owned is None:
            note(d,joined_note.get(d,'combined with another fragment of the same line'))
            continue
        path, bundle = owned
        air = [a for fragment in bundle for a in partners[fragment]]
        v, p, _, lot = visibility(path) if not air else (1.,1.,1.,1.)
        if not air and v<s.low_pavement and p<s.low_pavement and (not evidence.masked or lot<s.low_pavement):
            note(d,'dropped: off pavement'); continue
        note(d,joined_note.get(d,'drawn with aerial' if air else 'drawn from drone'))
        emit(d,path,'both' if air else 'drone-only',[*bundle,*air,*(b for a in bundle for b in duplicates[a])])
    for a,p in fills:
        if a in linked_away:
            continue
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
