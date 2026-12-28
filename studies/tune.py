"""Step size and perimeter weight of the optimiser on development requests. python studies/tune.py"""
from common import DEV_SEED, NAMES, Library, Optimiser, Problem, Request, Rules, requests, save
from invcells import design
from invcells.rules import loose, thin

H, L, out = Problem(NAMES), Library.load("data/library.npz"), []
for rules in (None, Rules()):
    T = requests(seed=DEV_SEED, n=64, rules=rules)
    for start in ("library", "foam"):
        for calls in (9, 17, 33):
            for lr in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6):
                r = [design(Optimiser(lr), Request.equal(t, NAMES), H, calls, start=start, library=L, rules=rules) for t in T.values()]
                out.append(dict(rules=bool(rules), start=start, calls=calls, lr=lr, smooth=0, error=[q.error.median().item() for q in r]))
    for w in (0.001, 0.003, 0.01, 0.03):
        r = [design(Optimiser(0.2, w), Request.equal(t, NAMES), H, 9, start="library", library=L, rules=rules) for t in T.values()]
        out.append(dict(rules=bool(rules), start="library", calls=9, lr=0.2, smooth=w, error=[q.error.median().item() for q in r],
                        loose=[loose(q.cells).mean().item() for q in r], thin=[thin(q.cells).mean().item() for q in r]))
save("tune", out)
for q in out:
    print(" ".join(f"{k} {[round(a, 4) for a in v] if isinstance(v, list) else v}" for k, v in q.items()), flush=True)
