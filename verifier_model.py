"""Verificatore dei sospetti: rete 3D sul ritaglio + misure, insieme a un modello ad alberi sulle sole misure. Usato da addestra.py e dal programma finale."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
class Blocco(nn.Module):
    def __init__(s, a, b, st):
        super().__init__(); s.c1 = nn.Conv3d(a, b, 3, st, 1, bias=False); s.n1 = nn.GroupNorm(8, b); s.c2 = nn.Conv3d(b, b, 3, 1, 1, bias=False); s.n2 = nn.GroupNorm(8, b); s.k = nn.Conv3d(a, b, 1, st, bias=False) if a != b or st > 1 else nn.Identity()
    def forward(s, x): return Fn.silu(s.n2(s.c2(Fn.silu(s.n1(s.c1(x))))) + s.k(x))
class Rete(nn.Module):
    def __init__(s, nf=25, w=(24, 48, 96, 160)):
        super().__init__(); L, a = [nn.Conv3d(6, w[0], 4, 2, 1, bias=False), nn.GroupNorm(8, w[0]), nn.SiLU()], w[0]
        for i, b in enumerate(w): L += [Blocco(a, b, 2 if i else 1), Blocco(b, b, 1)]; a = b
        s.t = nn.Sequential(*L); s.f = nn.Sequential(nn.Linear(nf, 32), nn.SiLU(), nn.Dropout(.2)); s.h = nn.Sequential(nn.Linear(2 * a + 32, 64), nn.SiLU(), nn.Dropout(.4), nn.Linear(64, 1))
    def forward(s, x, f): x = s.t(x); c = x.shape[-1] // 2; return s.h(torch.cat([x.mean((2, 3, 4)), x[:, :, c - 1:c + 1, c - 1:c + 1, c - 1:c + 1].mean((2, 3, 4)), s.f(f)], 1))[:, 0]
def canali(K):
    """uint8 (n,2,48,48,48) -> 6 canali float: TC, sospetto, altri sospetti, arteria, vena, bronco."""
    m = K[:, 1]; return torch.stack([K[:, 0].float() / 127.5 - 1, (m & 8 > 0).float(), (m & 16 > 0).float(), (m & 1 > 0).float(), (m & 2 > 0).float(), (m & 4 > 0).float()], 1)
def misure(F, mu=None, sd=None):
    X = np.concatenate([F, np.log1p(F[:, :1])], 1).astype(np.float32); X[:, 0] = np.log1p(X[:, 0]) / 2
    if mu is None: mu, sd = np.nanmedian(X, 0), np.nanstd(X, 0) + 1e-3
    return np.clip(np.nan_to_num((X - mu) / sd, nan=0.), -5, 5).astype(np.float32), mu, sd
def riassunto(z, vol):
    """Da punteggi (logit) e volumi dei sospetti di un esame a 4 numeri per il punteggio finale."""
    if not len(z): return [-6., -6., 0., 0.]
    o = np.argsort(-z); p = 1 / (1 + np.exp(-z)); return [max(z[o[0]], -6), max(z[o[1]], -6) if len(z) > 1 else -6., np.log1p(vol[o[0]]), np.log1p((p * vol).sum())]
