"""S2: error and geometric quality with and without explicit geometric regularisation. python studies/s2_geometry.py conventional|earlier|general"""
import sys
from common import KINDS, NAMES, Library, Optimiser, Problem, Request, Rules, best_lr, best_smooth, generators, requests, save, score
from invcells import design

H, L = Problem(NAMES), Library.load("data/library.npz")
part = sys.argv[1]
gens = generators(KINDS[part])
SETS = {"no rule": None, "connected": Rules(), "connected, 3 px": Rules(True, True)}
out = {}
for rname, rules in SETS.items():
    T = requests(rules=rules)
    for calls in (9, 17):
        runs = [("library + optimisation", Optimiser(best_lr("library", calls, bool(rules))), "library"),
                ("library + optimisation, perimeter", Optimiser(best_lr("library", calls, bool(rules)), best_smooth(bool(rules))), "library"),
                ("foam + optimisation", Optimiser(best_lr("foam", calls, bool(rules))), "foam")]
        runs = [] if part != "conventional" else runs
        runs += [] if part == "conventional" else [(k, g, "foam") for k, g in gens.items()]
        for name, m, start in runs:
            for fam, t in T.items():
                r = Request.equal(t, NAMES)
                q = design(m, r, H, calls, start=start, library=L, rules=rules)
                s = score(q.cells, r, NAMES)
                out[f"{rname}|{name}|{fam}|{calls}"] = {**{k: v.tolist() for k, v in s.items()}, "seconds": q.seconds}
                print(rname, "|", name, fam, calls, f"err {s['error'].median():.4f}", *(f"{k} {s[k].mean():.4f}" for k in
                      ("loose", "thin", "enclosed", "perimeter")), f"{q.seconds:.1f}s", flush=True)
    save("s2_" + part, out)
