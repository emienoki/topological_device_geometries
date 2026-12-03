"""Which feature of the unseen ('shifted') devices hurts sparse measurements?
Start from shifted devices and reset ONE group of settings to the familiar (training)
ranges at a time; re-evaluate saved models (no retraining)."""
import json, numpy as np, torch
from csd_real import csd_real, random_aug_real, random_couplings_real
from train_csd import metrics
from phase1_sparse import cut, make_model
GROUPS = {"position (offsets + repulsion U)": ["offset", "U"], "cross-talk": ["crosstalk"],
          "temperature + line width": ["kT", "gamma"], "drift + switching": ["drift", "tel_rate", "tel_amp"],
          "noise + background": ["noise", "bg"]}
def make(n, seed, reset):
    rng = np.random.default_rng(seed); X = np.empty((n, 2, 32, 32), np.float32); y = np.empty(n, np.float32)
    for k in range(n):
        t, D, U, r = random_couplings_real(rng, "shifted"); a = random_aug_real(rng, "shifted")
        tr = random_aug_real(rng, "train"); _, _, Utr, _ = random_couplings_real(rng, "train")
        for key in reset:
            if key == "U": D = D - U / 2 + Utr / 2; U = Utr
            else: a[key] = tr[key]
        X[k] = csd_real(t, D, U, rng, a); y[k] = r
    return X, y
models = {}
for m in ("full", "diagonals", "coarse8", "cross"):
    net = make_model(m); net.load_state_dict(torch.load(f"phase1_models/{m}.pt")); net.eval(); models[m] = net
out = {}
for name, keys in [("none (all unseen)", [])] + list(GROUPS.items()):
    X, y = make(3000, 7, keys); out[name] = {}
    for m, net in models.items():
        with torch.no_grad(): p = net(torch.from_numpy(cut(X, m))).numpy()
        r = metrics(p, y); out[name][m] = round(r["mae_near_sweet_spot"], 4)
    print(f"{name:34s}", out[name], flush=True)
json.dump(out, open("diag_shift.json", "w"), indent=1)
