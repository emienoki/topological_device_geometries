"""Is the sparse gap on unseen devices a training-range problem or an information limit?
Train full-map and diagonal models ON the hard ('shifted') device type and test on new
devices of that type. If diagonals still lag far behind, the cuts lack the information."""
import json, numpy as np, torch
from csd_real import dataset_real
from train_csd import metrics
from phase1_sparse import cut, make_model, train, predict, tune_score
Xtr, ytr = dataset_real(48000, seed=201, kind="shifted"); Xva, yva = dataset_real(4000, seed=202, kind="shifted")
Xte, yte = dataset_real(4000, seed=203, kind="shifted")
out = {}
for m in ("diagonals", "coarse8", "full"):
    net, _ = train(make_model(m), cut(Xtr, m), ytr, cut(Xva, m), yva)
    r = metrics(predict(net, cut(Xte, m)), yte); r["tuning"] = tune_score(net, m, "shifted")
    out[m] = r; print(m, json.dumps(r), flush=True)
json.dump(out, open("infolimit_results.json", "w"), indent=1)
