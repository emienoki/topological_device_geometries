"""Sparse errors near the sweet spot are mostly random spread, not bias, so repeating a
cheap sparse measurement k times and averaging the predictions should help. Each repeat
is a new measurement (new noise, and the device keeps drifting between repeats)."""
import json, numpy as np, torch
from tune_real import RealDevice
from tune_loop import tune
from phase1_sparse import cut, make_model, POINTS

class Repeated:
    def __init__(self, dev, k): self.dev, self.k, self.n = dev, k, 0
    def measure(self, V):
        self.n += 1
        return np.stack([self.dev.measure(V) for _ in range(self.k)])

def score(mode, k, kind, n=300, seed=30):
    net = make_model(mode); net.load_state_dict(torch.load(f"phase1_models/{mode}.pt")); net.eval()
    def p(Gs):
        with torch.no_grad(): return float(net(torch.from_numpy(cut(Gs, mode))).mean())
    rng = np.random.default_rng(seed); err = []; meas = []
    for _ in range(n):
        dev = RealDevice(rng, kind); w = Repeated(dev, k)
        V, m = tune(w, p, V0=dev.Vstar + rng.uniform(-40, 40)); err.append(abs(V - dev.Vstar)); meas.append(m)
    err = np.array(err)
    return dict(points_per_step=POINTS[mode] * k, within_1p5mV=float(np.mean(err <= 1.5)),
                median_error_mV=float(np.median(err)), mean_steps=float(np.mean(meas)))

out = {}
for mode, ks in [("diagonals", [1, 2, 4, 8]), ("coarse4", [1, 4, 16]), ("cross", [4])]:
    for k in ks:
        for kind in ("train", "shifted"):
            r = score(mode, k, kind); out[f"{mode}_x{k}_{kind}"] = r
            print(mode, k, kind, r, flush=True)
json.dump(out, open("repeat_results.json", "w"), indent=1)
