"""Extends results/tune.json with larger perimeter weights."""
import json
from common import DEV_SEED, NAMES, Library, Optimiser, Problem, Request, Rules, requests, save
from invcells import design
from invcells.rules import loose, thin

H, L, out = Problem(NAMES), Library.load("data/library.npz"), []
for rules in (None, Rules()):
    T = requests(seed=DEV_SEED, n=64, rules=rules)
    for w in (0.1, 0.3, 1.0):
        r = [design(Optimiser(0.2, w), Request.equal(t, NAMES), H, 9, start="library", library=L, rules=rules) for t in T.values()]
        out.append(dict(rules=bool(rules), start="library", calls=9, lr=0.2, smooth=w, error=[q.error.median().item() for q in r],
                        loose=[loose(q.cells).mean().item() for q in r], thin=[thin(q.cells).mean().item() for q in r]))
        print(out[-1], flush=True)
save("tune", json.load(open("results/tune.json")) + out)
