"""Anatomical pulmonary-artery levels (PERADS.net v0.4.0).

1. artery_tree(): centreline tree of ALL arterial components (nearby fragments
   are bridged, embolus voxels touching the arteries are part of the vessel).
2. assign_levels(): anatomical rules. Trunk up to the bifurcation; right/left
   main up to the first upper-lobe branch (PE-RADS v2026); interlobar, lobar and
   basal trunk; segmental up to its first true division; subsegmental beyond.
3. label_volume(): one named structure per arterial voxel.
No training, no random step: same input, same output.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, label, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

ISO = 0.75               # mm, resampling step used for the centreline only
MAX_BRIDGE_MM = 12.0     # largest gap bridged between arterial fragments
MIN_FRAGMENT_MM3 = 50.0
MAX_WALL_DISTANCE_MM = 6.0   # embolus voxels farther than this from a vessel stay unmapped
LOBES = ("RUL", "RML", "RLL", "LUL", "LLL")


def nearest_point(q, pts, rad):
    """Centreline point owning each location, weighted by calibre (d2 - r2)."""
    tree = cKDTree(pts); k = min(48, len(pts)); out = np.empty(len(q), np.int32)
    for i in range(0, len(q), 200000):
        d, j = tree.query(q[i:i + 200000], k=k)
        if k == 1: d, j = d[:, None], j[:, None]
        out[i:i + 200000] = j[np.arange(len(j)), (d**2 - rad[j]**2).argmin(1)]
    return out


def artery_tree(arteries, embolus, spacing, lobes):
    """arteries, embolus: bool arrays in canonical (RAS+) orientation, same grid.
    lobes: uint8 array, 0 outside, 1..5 = LOBES. Returns (tree dict, vessel mask)."""
    sp = np.asarray(spacing, float); sh = np.array(arteries.shape); s3 = np.ones((3, 3, 3))
    l, _ = label(embolus, s3); touch = np.unique(l[binary_dilation(arteries, iterations=2) & embolus]); full = arteries | np.isin(l, touch[touch > 0])
    l, _ = label(full, s3); s = np.bincount(l.ravel()) * sp.prod(); keep = s >= MIN_FRAGMENT_MM3; keep[0] = False; full = keep[l]
    if not full.any(): raise ValueError("No arterial component above the minimum size")
    dim = np.maximum(np.round(sh * sp / ISO), 2).astype(int); f2 = (sh - 1) / (dim - 1)
    g = np.meshgrid(*[np.arange(d) * k for d, k in zip(dim, f2)], indexing="ij")
    m = map_coordinates(full.astype(np.float32), g, order=1) > .5; del g
    m = binary_closing(np.pad(m, 3), iterations=1)[3:-3, 3:-3, 3:-3]
    st = f2 * sp; r = distance_transform_edt(m, sampling=st); P = np.argwhere(skeletonize(m) > 0); rad = r[tuple(P.T)]; mm = P * st
    e = cKDTree(P).query_pairs(1.8, output_type="ndarray"); w = np.linalg.norm(mm[e[:, 0]] - mm[e[:, 1]], axis=1); N = len(P)
    while True:
        nc, lab = connected_components(coo_matrix((np.ones(len(e)), e.T), (N, N)), directed=False)
        main = np.bincount(lab).argmax(); A, C = np.flatnonzero(lab == main), np.flatnonzero(lab != main)
        if not len(C): break
        d, j = cKDTree(mm[A]).query(mm[C]); k = d.argmin()
        if d[k] > MAX_BRIDGE_MM: break
        e = np.vstack([e, [A[j[k]], C[k]]]); w = np.append(w, d[k])
    cost = w / (0.5 + (rad[e[:, 0]] + rad[e[:, 1]]) / 2); gr = coo_matrix((cost, e.T), (N, N)).tocsr(); gr = gr.maximum(gr.T)
    deg = np.diff(gr.indptr); par = np.full(N, -1); dist = np.full(N, np.inf); shift = 0.
    for q in np.argsort(-np.bincount(lab)):
        ix = np.flatnonzero(lab == q); ends = ix[deg[ix] <= 1]; ends = ends if len(ends) else ix
        if q == main:
            t = cKDTree(mm[ix]); root = max(ends, key=lambda z: rad[ix[t.query_ball_point(mm[z], 15)]].mean())
        else: root = ends[rad[ends].argmax()]
        d, pr = dijkstra(gr, indices=root, return_predecessors=True); dist[ix] = d[ix] + shift; par[ix] = np.where(pr[ix] < 0, -1, pr[ix]); shift = dist[ix].max() + 1
    o = np.argsort(dist, kind="stable"); inv = np.empty(N, int); inv[o] = np.arange(N)
    P, rad, mm = P[o], rad[o], mm[o]; par = np.array([inv[p] if p >= 0 else -1 for p in par[o]])
    v = np.clip(np.round(P * f2).astype(int), 0, sh - 1)
    # x grows to the patient's left, y backwards, z downwards, as expected by assign_levels
    return {"pts": ((dim - 1 - P) * ISO).astype(float), "rad": np.round(rad, 2), "par": par, "lobe": lobes[tuple(v.T)].astype(int), "mm": mm}, full


SEGMENTS = {1: 3, 2: 2, 3: 5, 4: 5, 5: 5}
def assign_levels(d):
    """Level per centreline point: 1 trunk 2 right 3 left 4 lobar/interlobar 5 segmental 6 subsegmental."""
    P, r, par, lo = d["pts"], d["rad"], d["par"], d["lobe"]; N = len(P)
    st = np.where(par >= 0, np.linalg.norm(P - P[np.maximum(par, 0)], axis=1), 0); S = np.zeros((N, 6)); S[np.arange(N), lo] = st; C = P * st[:, None]; dep = np.zeros(N); ch = [[] for _ in range(N)]; root = np.arange(N)
    for i in range(N - 1, 0, -1):
        p = par[i]
        if p >= 0: S[p] += S[i]; C[p] += C[i]; dep[p] = max(dep[p], dep[i] + st[i]); ch[p].append(i)
    for i in range(N):
        if par[i] >= 0: root[i] = root[par[i]]
    T = S.sum(1); tot = S[par < 0].sum(0); L = np.zeros(N, int); share = {l: max(tot[l] / n, 30) for l, n in SEGMENTS.items()}
    main = max(np.flatnonzero(par < 0), key=lambda i: T[i]); R = S[:, 1:4].sum(1); Le = S[:, 4:6].sum(1)
    box = {l: (np.percentile(P[lo == l], 2, 0), np.percentile(P[lo == l], 98, 0)) for l in (3, 5) if (lo == l).sum() > 20}
    dom = lambda i, l: S[i, l] / max(S[i, 1:].sum(), 1e-6)
    big = lambda i: int(S[i, 1:].argmax()) + 1
    B = main                                     # bifurcation: last point feeding both lungs
    while True:
        k = [c for c in ch[B] if R[c] > .3 * R[main] and Le[c] > .3 * Le[main]]
        if not k: break
        B = k[0]
    i = B
    while i >= 0: L[i] = 1; i = par[i]
    def down(i):                                 # branches not yet assigned
        return [c for c in ch[i] if not L[c]]
    def seg(i, common):                          # segmental (or common trunk) up to its first true division
        l = big(i); q = share[l]; s, x = 0, i
        while True:
            L[x] = 5; k = [c for c in ch[x] if T[c] >= .3 * q and dep[c] + st[c] >= 15]
            if len(k) >= 2 or not ch[x] or (s > 45 and T[x] < 1.4 * q): break
            x = max(ch[x], key=lambda c: T[c]); s += st[x]
        if T[x] > 1.4 * q and common < 3:
            for c in ch[x]:
                if T[c] >= .35 * q and dep[c] + st[c] >= 15: seg(c, common + 1)
    def lobar(i, l):                             # lobar up to its first division into major branches
        x = i
        while True:
            L[x] = 4; k = [c for c in ch[x] if T[c] >= .3 * share[l] and dep[c] + st[c] >= 15]
            if len(k) != 1: break
            x = k[0]
        for c in k: seg(c, 0)
    def side(c, up, mid):                        # side branch of the interlobar artery or basal trunk
        l = big(c)
        if T[c] < .3 * share[l] or dep[c] + st[c] < 15: return
        if l in (2, 4) and l != up and S[c, l] >= .6 * tot[l]: lobar(c, l)
        elif l == 4 and mid and T[c] >= 1.2 * share[4]: lobar(c, 4)      # lingular trunk
        else: seg(c, 0)
    for lung, tag, up, low in ((R, 2, 1, 3), (Le, 3, 4, 5)):
        k = [c for c in ch[B] if lung[c] > .3 * lung[main]]
        if not k: continue
        x = k[0]; ups = []
        while True:
            L[x] = tag; k = down(x)
            real = [c for c in k if T[c] >= 40 or dep[c] + st[c] >= 12 and r[c] >= 4.5]; ups = [c for c in k if len(real) > 1 and dom(c, up) > .65 and S[c, up] >= .12 * tot[up] and T[c] >= 40]
            if ups or not k: break
            x = max(k, key=lambda c: lung[c])
        for c in ups:
            if tag == 2 or S[c, up] >= .5 * tot[up]: lobar(c, up)
            else: seg(c, 0)
        k = [c for c in down(x) if c not in ups]
        if not k: continue
        y = max(k, key=lambda c: lung[c]); n6 = 0
        while True:
            L[y] = 4; k = down(y)
            if not k: break
            nx = max(k, key=lambda c: (S[c, low], lung[c])); others = [c for c in k if c != nx]; stop = False
            for c in others:
                if S[c, low] >= .1 * tot[low] and dom(c, low) > .6:
                    z = (C[c] / max(T[c], 1e-6) - box[low][0]) / (box[low][1] - box[low][0]) if low in box else np.ones(3)
                    if z[2] < .42 and z[1] > .45 and S[c, low] < .45 * tot[low] and not n6: n6 = 1      # superior segment (A6): continue into the basal trunk
                    else: stop = True
            z = (C[nx] / max(T[nx], 1e-6) - box[low][0]) / (box[low][1] - box[low][0]) if low in box else np.ones(3)
            for c in others: side(c, up, True)
            if stop: seg(nx, 0); break
            if S[nx, low] < .5 * share[low]: seg(nx, 0); break
            y = nx
    for i in np.flatnonzero(par < 0):            # detached fragments
        if i != main and T[i] >= .35 * share[big(i)]: seg(i, 1)
    e = L > 0; tw = np.zeros(N, bool)
    for i in range(N):
        p = par[i]
        if L[i] or p < 0:
            if not L[i]: L[i] = 6
            continue
        if e[p] and L[p] <= 3 and r[i] >= 4.5 and T[i] == S[i, 0]: L[i] = 1; e[i] = True; continue    # trunk stump
        tw[i] = dep[i] + st[i] <= 5 + r[p] if e[p] else tw[p]
        L[i] = L[p] if tw[i] else 6
    return L


def name_points(d, L):
    """Structure name per centreline point, from its level and the lobe(s) it feeds."""
    par, lo, N = d["par"], d["lobe"], len(L); S = np.zeros((N, 6)); S[np.arange(N), lo] = 1
    for i in range(N - 1, -1, -1):
        if par[i] >= 0: S[par[i]] += S[i]
    fed = S[:, 1:]; best = fed.argmax(1); tot = fed.sum(1); last = np.full(N, -1); out = []
    for i in range(N):
        last[i] = best[i] if tot[i] > 0 else (last[par[i]] if par[i] >= 0 else -1)
        lobe = LOBES[last[i]] if last[i] >= 0 else None
        if L[i] <= 3: out.append(("main_trunk", "RPA", "LPA")[L[i] - 1])
        elif lobe is None: out.append("interlobar" if L[i] == 4 else None)
        elif L[i] == 4: out.append(f"{lobe}_artery" if tot[i] and fed[i, best[i]] >= .65 * tot[i] else "interlobar")
        else: out.append(f"{lobe}_{'segmental' if L[i] == 5 else 'subsegmental'}")
    # detached vessels outside every lobe mask: nearest named point of the same level
    bad = [i for i, x in enumerate(out) if x is None]
    for l in (5, 6):
        b = [i for i in bad if L[i] == l]; g = [i for i in range(N) if L[i] == l and out[i]]
        if b and g:
            for i, j in zip(b, cKDTree(d["mm"][g]).query(d["mm"][b])[1]): out[i] = out[g[j]]
    return [x or "interlobar" for x in out] if not all(out) else out


def label_volume(arteries, embolus, spacing, lobes, codes):
    """Named-structure labelmap (uint8), same grid as `arteries`, and summary counts."""
    d, full = artery_tree(arteries, embolus, spacing, lobes); L = assign_levels(d); names = name_points(d, L); code = np.array([codes[n] for n in names], np.uint8)
    vox = np.argwhere(full | embolus); mm = vox * np.asarray(spacing, float); pt = nearest_point(mm, d["mm"], d["rad"])
    far = (np.linalg.norm(mm - d["mm"][pt], axis=1) - d["rad"][pt] > MAX_WALL_DISTANCE_MM) & ~full[tuple(vox.T)]
    out = np.zeros(arteries.shape, np.uint8); out[tuple(vox.T)] = np.where(far, 0, code[pt])
    kids = np.bincount(d["par"][d["par"] >= 0], minlength=len(L)); start = (d["par"] < 0) | (kids[np.maximum(d["par"], 0)] > 1)
    counts = {}
    for i in np.flatnonzero(start): counts[names[i]] = counts.get(names[i], 0) + 1
    return out, int(start.sum()), counts
