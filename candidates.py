"""Sospetti di un esame: 24 misure e un ritaglio 48^3 a 0,8 mm (TC a 8 bit; maschere in un byte: 1 arteria, 2 vena, 4 bronco, 8 questo sospetto, 16 altri sospetti)."""
import numpy as np, nibabel as nib
from pathlib import Path
from scipy.ndimage import label, find_objects, binary_dilation, distance_transform_edt, map_coordinates
s3 = np.ones((3, 3, 3)); N, ISO, CAP = 48, .8, 25
def leggi(d, c, emb=None):
    d = Path(d); i = nib.as_closest_canonical(nib.load(d / f"preprocessed/imagesTs/{c}_0000.nii.gz")); ct = np.asanyarray(i.dataobj).astype(np.float32); sp = np.array(i.header.get_zooms()[:3], float)
    def g(p):
        m = nib.as_closest_canonical(nib.load(p)); t = np.linalg.inv(m.affine) @ i.affine; o = np.round(t[:3, 3]).astype(int); assert np.allclose(t[:3, :3], np.eye(3), atol=1e-2) and (o >= 0).all()
        v = np.asanyarray(m.dataobj)[tuple(slice(a, a + s) for a, s in zip(o, ct.shape))]; assert v.shape == ct.shape; return v
    L = d / "totalsegmentator/lung_vessels"; return ct, sp, g(emb or d / f"embolus/{c}.nii.gz"), g(L / "lung_arteries.nii.gz") > 0, g(L / "lung_veins.nii.gz") > 0, g(L / "lung_airways.nii.gz") > 0
def sospetti(ct, sp, em, A, V, B, crops=True):
    vv = sp.prod(); em = em > 0; l, n = label(em, s3); free = A & ~em; ah = np.median(ct[free]) if free.any() else np.nan; vh = np.median(ct[V & ~em]) if (V & ~em).any() else np.nan; asd = ct[free].std() if free.any() else np.nan
    sz = np.bincount(l.ravel())[1:] * vv; pad = np.ceil(12 / sp).astype(int); F, K, Q = [], [], []; W = find_objects(l)
    if crops: M = A * np.uint8(1) | V * np.uint8(2) | B * np.uint8(4); g = np.stack(np.meshgrid(*[(np.arange(N) - (N - 1) / 2) * ISO] * 3, indexing="ij")).reshape(3, -1)
    for k in np.argsort(-sz)[:CAP]:
        w = tuple(slice(max(0, t.start - p), t.stop + p) for t, p in zip(W[k], pad)); q = l[w] == k + 1; c = ct[w]; h = c[q]; a, v = A[w], V[w]
        f = lambda m: float(distance_transform_edt(~m, sampling=sp)[q].mean()) if m.any() else 15.
        ring = binary_dilation(q, s3, iterations=2) & ~em[w]; ra = c[ring & a]; dt = distance_transform_edt(np.pad(q, 1), sampling=sp); ix = np.argwhere(q); ext = np.ptp(ix, axis=0) * sp + sp; cal = distance_transform_edt(np.pad(a | q, 1), sampling=sp)[np.pad(q, 1)].max(); r = c[ring]
        F.append([sz[k], h.mean(), h.std(), np.percentile(h, 10), np.percentile(h, 90), a[q].mean(), v[q].mean(), f(a), f(v), f(B[w]), dt.max(), ext.max(), ext.max() / ext.min(), ra.mean() if len(ra) else np.nan, len(ra) / max(ring.sum(), 1), (ring & v).sum() / max(ring.sum(), 1), r.mean() if len(r) else np.nan, r.std() if len(r) else np.nan, (r < -300).mean() if len(r) else np.nan, cal, ah - h.mean(), ah, asd, vh])
        ce = np.array(np.unravel_index(dt.argmax(), dt.shape)) - 1 + [t.start for t in w]; Q.append([k + 1, *ce])
        if crops:
            p = ce[:, None] + g / sp[:, None]; z = np.round(p).astype(int); ok = ((z >= 0) & (z < np.array(ct.shape)[:, None])).all(0); lo = np.maximum(z.min(1), 0); hi = np.minimum(z.max(1) + 2, ct.shape); s = tuple(slice(x, y) for x, y in zip(lo, hi))
            x = map_coordinates(ct[s], p - lo[:, None], order=1, mode="constant", cval=-1000); m = np.zeros(z.shape[1], np.uint8); y = tuple(z[:, ok]); e = l[y]; m[ok] = M[y] | (e == k + 1) * np.uint8(8) | ((e > 0) & (e != k + 1)) * np.uint8(16)
            K.append(np.stack([(np.clip((x + 200) / 800, 0, 1) * 255).astype(np.uint8), m]).reshape(2, N, N, N))
    return np.array(F, np.float32).reshape(-1, 24), (np.array(K, np.uint8).reshape(-1, 2, N, N, N) if crops else None), np.array(Q, int).reshape(-1, 4), l
