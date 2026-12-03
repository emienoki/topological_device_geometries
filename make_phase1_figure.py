import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from csd_real import csd_real, random_aug_real
R = json.load(open("phase1_results.json")); I = json.load(open("infolimit_results.json"))
BLUE, ORANGE, GRAY = "#1c5cab", "#d4572a", "#6b6b6b"
LAB = dict(full="full map", coarse8="8×8 grid", coarse4="4×4 grid", cross="row + column",
           diagonals="two diagonals", main_diag="main diagonal", anti_diag="anti-diagonal")
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw=dict(width_ratios=[0.8, 1.35, 1]))
# (a) where the cuts sit
rng = np.random.default_rng(3); a = random_aug_real(rng); a["offset"] = (0.0, 0.0); a["drift"] = 0; a["tel_amp"] = 0
G = csd_real(0.8, 0.5, 0.0, rng, a).sum(0)
ax[0].imshow(G.T, origin="lower", cmap="Blues", extent=[0, 31, 0, 31])
i = np.arange(32)
ax[0].plot(i, i, color=ORANGE, lw=2, label="main diagonal (e₁ = e₂)")
ax[0].plot(i, 31 - i, color=ORANGE, lw=2, ls="--", label="anti-diagonal (e₁ = −e₂)")
ax[0].scatter(*np.meshgrid(np.arange(2, 32, 4), np.arange(2, 32, 4)), s=6, color=GRAY, label="8×8 grid")
ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].set_xlabel("dot-1 gate"); ax[0].set_ylabel("dot-2 gate")
ax[0].set_title("(a) Sparse measurements\n(example: hopping stronger)", fontsize=10, loc="left")
ax[0].legend(fontsize=7, loc="upper left", framealpha=0.9)
# (b) tuning success vs points
for k, (key, col, name) in enumerate([("familiar", BLUE, "familiar devices"), ("unseen", ORANGE, "unseen devices")]):
    for m, r in R.items():
        x = r["points"] * (1.06 if key == "unseen" else 0.94); y = 100 * r[key]["tuning"]["within_1p5mV"]
        ax[1].scatter(x, y, color=col, s=45, zorder=3, label=name if m == "diagonals" else None,
                      marker="s" if m == "full" else "o")
        if key == "familiar":
            off = {"coarse8": (6, -12), "cross": (6, -4), "diagonals": (6, 2), "main_diag": (-8, 6),
                   "anti_diag": (-8, -12), "coarse4": (6, -2), "full": (-8, 8)}[m]
            ax[1].annotate(LAB[m], (x, y), xytext=off, textcoords="offset points", fontsize=8,
                           ha="right" if off[0] < 0 else "left", color=GRAY)
ax[1].set_xscale("log"); ax[1].set_xticks([16, 32, 64, 1024]); ax[1].set_xticklabels(["16", "32", "64", "1024"])
ax[1].set_ylim(0, 105); ax[1].set_xlabel("gate points per measurement"); ax[1].set_ylabel("tuned within 1.5 mV (%)")
ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8, loc="lower right")
ax[1].set_title("(b) Closed-loop tuning success (300 drifting devices each)", fontsize=10, loc="left")
# (c) gap decomposition on hard devices
vals = [100 * R["diagonals"]["unseen"]["tuning"]["within_1p5mV"], 100 * I["diagonals"]["tuning"]["within_1p5mV"],
        100 * R["full"]["unseen"]["tuning"]["within_1p5mV"], 100 * I["full"]["tuning"]["within_1p5mV"]]
lab = ["diagonals\ntrained on\nfamiliar", "diagonals\ntrained on\nhard type", "full map\ntrained on\nfamiliar", "full map\ntrained on\nhard type"]
b = ax[2].bar(range(4), vals, color=["#7a5195", "#7a5195", "#3d3d3d", "#3d3d3d"], alpha=0.9)
for j in (0, 2): b[j].set_alpha(0.45)
for j, v in enumerate(vals): ax[2].text(j, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
ax[2].set_xticks(range(4)); ax[2].set_xticklabels(lab, fontsize=8); ax[2].set_ylim(0, 110)
ax[2].set_ylabel("tuned within 1.5 mV (%)")
ax[2].set_title("(c) Tested on the hard (unseen) device type", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig("fig_phase1_sparse.png", dpi=200, facecolor="white")
