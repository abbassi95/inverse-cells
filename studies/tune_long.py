"""Extends results/tune.json with long runs and with a first phase on the unthresholded field ("grey")."""
import json
from common import DEV_SEED, NAMES, Library, Optimiser, Problem, Request, Rules, requests, save
from invcells import design

H, L, rules = Problem(NAMES), Library.load("data/library.npz"), Rules()
T, out = requests(seed=DEV_SEED, n=64, rules=rules), []
for start in ("library", "foam"):
    for calls, grey, lrs in ((33, True, (0.1, 0.2, 0.3, 0.4)), (65, False, (0.05, 0.1, 0.15, 0.2, 0.3)), (65, True, (0.1, 0.2, 0.3, 0.4))):
        for lr in lrs:
            r = [design(Optimiser(lr, grey=grey), Request.equal(t, NAMES), H, calls, start=start, library=L, rules=rules) for t in T.values()]
            out.append(dict(rules=True, start=start, calls=calls, lr=lr, smooth=0, grey=grey, error=[q.error.median().item() for q in r]))
            print(out[-1], flush=True)
save("tune", json.load(open("results/tune.json")) + out)
