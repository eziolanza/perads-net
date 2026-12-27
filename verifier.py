"""Exam score (0-1) and verified emboli: every candidate of the embolus network is judged by the frozen verifier."""
import json, pickle
from pathlib import Path
import numpy as np
import torch
from candidates import leggi, sospetti
from verifier_model import Rete, canali, misure, riassunto

HERE = Path(__file__).resolve().parent / "verifier"
CONFIG = json.loads((HERE / "config.json").read_text())
if missing := [n for f in range(5) for n in (f"rete{f}.pt", f"alberi{f}.pkl") if not (HERE / n).exists()]:
    raise FileNotFoundError(f"Verifier weights missing in {HERE}: {missing}. Download PERADS.net-verifier-v1.0.0.tar.gz (see README).")


def exam_score(z, volumes):
    x = CONFIG["intercept"] + float(np.dot(CONFIG["coef"], riassunto(np.asarray(z), np.asarray(volumes))))
    return float(1 / (1 + np.exp(-x)))


def verify(case_dir, case_id, device="cuda"):
    """Returns exam score, candidate table and a function keeping only the verified
    candidates of an embolus mask given in canonical orientation on the nnU-Net crop."""
    F, K, Q, lab = sospetti(*leggi(case_dir, case_id)); n = len(F); z = np.zeros(n)
    if n:
        k = torch.from_numpy(K).to(device)
        for f in range(5):
            c = torch.load(HERE / f"rete{f}.pt", map_location=device, weights_only=False); net = Rete().to(device).eval(); net.load_state_dict(c["net"]); m = torch.from_numpy(misure(F, c["mu"], c["sd"])[0]).to(device)
            with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
                x = canali(k); a = torch.stack([net(x, m), net(x.flip(2), m)]).mean(0).float().cpu().numpy()
            with open(HERE / f"alberi{f}.pkl", "rb") as h: b = pickle.load(h).decision_function(F)
            z += (a + b) / 10
    vol = F[:, 0]; score = exam_score(z, vol); single = np.array([exam_score(z[i:i + 1], vol[i:i + 1]) for i in range(n)]); positive = score >= CONFIG["exam_threshold"]
    keep = single >= CONFIG["exam_threshold"]
    if positive and n and not keep.any(): keep[z.argmax()] = True
    if not positive: keep[:] = False
    table = [{"volume_mm3": round(float(vol[i]), 1), "score": round(float(single[i]), 4), "verified": bool(keep[i]), "center_voxel": Q[i, 1:].tolist()} for i in range(n)]
    return score, positive, table, np.isin(lab, Q[keep, 0]) if n else np.zeros(lab.shape, bool)
