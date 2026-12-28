"""S5: which start is best for gradient optimisation at equal total solver calls? python studies/s5_warmstart.py conventional|earlier|general"""
import sys
import torch
from common import KINDS, NAMES, Library, Optimiser, Problem, Request, Rules, best_lr, generators, requests, save, score
from invcells import design

H, L, rules = Problem(NAMES), Library.load("data/library.npz"), Rules()
T, out = requests(rules=rules), {}
part = sys.argv[1]
gens = generators(KINDS[part])
for total in (17, 33, 65):
    runs = []
    if part == "conventional":
        runs += [("foam", Optimiser(best_lr("foam", total, True), grey=best_lr("foam", total, True, "grey")), "foam", 0),
                 ("library", Optimiser(best_lr("library", total, True), grey=best_lr("library", total, True, "grey")), "library", 0)]
    if part != "conventional":
        runs += [(f"{k}, {n} passes", g, "foam", total - n) for k, g in gens.items() for n in (5, 9)]
        runs += [(f"library, {k}, 5 passes", g, "library", total - 5) for k, g in gens.items() if k.endswith("_0")]
        runs += [(f"{k}, passes only", g, "foam", 0) for k, g in gens.items() if k.endswith("_0") and total < 65]
    for name, m, start, polish in runs:
        o = Optimiser(best_lr("library", polish, True)) if polish else None
        for fam, t in T.items():
            r = Request.equal(t, NAMES)
            q = design(m, r, H, total, start=start, library=L, rules=rules, polish=polish, optimiser=o, keep=True)
            s = score(q.cells, r, NAMES)
            e = torch.stack([h[2] for h in q.history])
            out[f"{name}|{fam}|{total}"] = dict(error=s["error"].tolist(), curve=e.cummin(0).values.median(1).values.tolist(), seconds=q.seconds)
            print(name, fam, total, f"err {s['error'].median():.4f} {q.seconds:.1f}s", flush=True)
    save("s5_" + part, out)
