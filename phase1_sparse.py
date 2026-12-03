"""
Phase 1: how little measurement does a tuning network need?
===========================================================

Question: what is the smallest measurement of a two-dot Kitaev chain that still
reveals the hopping/pairing balance r = (t - D_eff)/(t + D_eff) well enough to
tune the device to its sweet spot?

Physics motivation. Conductance peaks along e1*e2 = t^2 - D^2 (csd_sim.py). Along
the main diagonal (e1 = e2 = e) this gives e^2 = t^2 - D^2: two peaks, split by
2*sqrt(t^2 - D^2), only when hopping wins. Along the anti-diagonal (e1 = -e2) it
gives e^2 = D^2 - t^2: split peaks only when pairing wins. So two short diagonal
cuts should carry both the sign and the size of the imbalance.

Measurement modes (gate points per measurement; a full map is 32 x 32 = 1024):
    full        32 x 32 map                         1024 points   2D CNN (CSDNet)
    coarse8     every 4th point, 8 x 8 grid           64 points   MLP
    coarse4     every 8th point, 4 x 4 grid           16 points   MLP
    cross       one horizontal + one vertical cut      64 points   1D CNN
    diagonals   main + anti-diagonal cuts              64 points   1D CNN
    main_diag   main diagonal only                     32 points   1D CNN
    anti_diag   anti-diagonal only                     32 points   1D CNN
Each point records both dots' conductance (two channels), as in the full maps.

Data: the realistic simulator (csd_real.py: Coulomb repulsion, thermal line
shapes, drift and telegraph noise within a scan). Sparse modes are cut from a full
simulated scan and re-normalized on their own points, as a real sparse
measurement would be. Conservative: a sparse scan takes fewer points, so in a real
device it would see LESS drift than the full scan it is cut from.

Evaluation for every mode, on devices never trained on:
    accuracy    mean error in r, error near the sweet spot (|r| < 0.1), sign accuracy
    tuning      the closed loop from tune_real.py (secant steps, drift between
                measurements, 300 devices), on familiar and on unseen ('shifted') devices
Outputs: phase1_results.json, phase1_models/*.pt
"""
import json, os, sys, time
import numpy as np
import torch, torch.nn as nn
from csd_real import dataset_real
from train_csd import CSDNet, metrics
from tune_real import RealDevice
from tune_loop import tune

torch.set_num_threads(2)
N = 32
IDX = np.arange(N)


# ---------------------------------------------------------------- measurement modes
def _norm(Z):
    """Zero mean, unit spread per sample, over that sample's own points."""
    ax = tuple(range(1, Z.ndim))
    Z = Z - Z.mean(axis=ax, keepdims=True)
    return (Z / (Z.std(axis=ax, keepdims=True) + 1e-12)).astype(np.float32)


def cut(X, mode):
    """X: (n, 2, 32, 32) full maps (axis 2 = dot-1 gate, axis 3 = dot-2 gate)."""
    if mode == "full":
        return _norm(X)
    if mode == "coarse8":
        return _norm(X[:, :, 2::4, 2::4].reshape(len(X), -1))
    if mode == "coarse4":
        return _norm(X[:, :, 4::8, 4::8].reshape(len(X), -1))
    if mode == "cross":     # (n, 4, 32): row cut and column cut through the window centre
        return _norm(np.concatenate([X[:, :, N // 2, :], X[:, :, :, N // 2]], axis=1))
    main = X[:, :, IDX, IDX]                 # e1 = e2
    anti = X[:, :, IDX, N - 1 - IDX]         # e1 = -e2
    if mode == "diagonals":
        return _norm(np.concatenate([main, anti], axis=1))
    if mode == "main_diag":
        return _norm(main)
    if mode == "anti_diag":
        return _norm(anti)
    raise ValueError(mode)


POINTS = dict(full=1024, coarse8=64, coarse4=16, cross=64, diagonals=64, main_diag=32, anti_diag=32)
MODES = list(POINTS)


# ---------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                               nn.Linear(128, 1), nn.Tanh())

    def forward(self, x):
        return self.f(x).squeeze(1)


class Net1D(nn.Module):
    """Small 1D CNN over line cuts; keeps position (peak separation matters)."""
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c, 32, 5, padding=2), nn.ReLU(),
                               nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                               nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                               nn.Flatten(), nn.Linear(32 * 8, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        return self.f(x).squeeze(1)


def make_model(mode):
    if mode == "full":
        return CSDNet()
    if mode in ("coarse8", "coarse4"):
        return MLP(POINTS[mode] * 2)
    return Net1D({"cross": 4, "diagonals": 4, "main_diag": 2, "anti_diag": 2}[mode])


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def train(net, X, y, Xv, yv, epochs=16, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    steps = epochs * ((len(X) + 127) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    Xt, yt, Xvt, yvt = map(torch.from_numpy, (X, y, Xv, yv))
    best, state = 9.0, None
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]
            loss = ((net(Xt[b]) - yt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            va = float((net(Xvt) - yvt).abs().mean())
        if va < best:
            best, state = va, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state); net.eval()
    return net, best


def predict(net, X):
    with torch.no_grad():
        return torch.cat([net(torch.from_numpy(X[i:i + 2000])) for i in range(0, len(X), 2000)]).numpy()


def tune_score(net, mode, kind, n=300, seed=30):
    """Closed loop of tune_real.py with this mode's measurement."""
    def p(G):
        with torch.no_grad():
            return float(net(torch.from_numpy(cut(G[None], mode))).item())
    rng = np.random.default_rng(seed)
    err, meas = [], []
    for _ in range(n):
        dev = RealDevice(rng, kind)
        V, m = tune(dev, p, V0=dev.Vstar + rng.uniform(-40, 40))
        err.append(abs(V - dev.Vstar)); meas.append(m)
    err = np.array(err)
    return dict(within_1p5mV=float(np.mean(err <= 1.5)), median_error_mV=float(np.median(err)),
                mean_measurements=float(np.mean(meas)))


if __name__ == "__main__":
    modes = sys.argv[1:] or MODES
    t0 = time.time()
    Xtr, ytr = dataset_real(48000, seed=101)
    Xva, yva = dataset_real(4000, seed=102)
    tests = {"familiar": dataset_real(4000, seed=103), "unseen": dataset_real(4000, seed=104, kind="shifted")}
    print(f"data {time.time() - t0:.0f}s", flush=True)
    os.makedirs("phase1_models", exist_ok=True)
    out = json.load(open("phase1_results.json")) if os.path.exists("phase1_results.json") else {}
    for mode in modes:
        t1 = time.time()
        net, best = train(make_model(mode), cut(Xtr, mode), ytr, cut(Xva, mode), yva)
        torch.save(net.state_dict(), f"phase1_models/{mode}.pt")
        res = dict(points=POINTS[mode], params=n_params(net), val_mae=best)
        for k, (X, y) in tests.items():
            res[k] = metrics(predict(net, cut(X, mode)), y)
            res[k]["tuning"] = tune_score(net, mode, "train" if k == "familiar" else "shifted")
        res["seconds"] = round(time.time() - t1)
        out[mode] = res
        json.dump(out, open("phase1_results.json", "w"), indent=1)
        print(mode, json.dumps(res), flush=True)
    print("done", round(time.time() - t0), "s")
