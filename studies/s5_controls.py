"""S5, controls added after the first results: can a library start do better on strut requests with simple means?

cleaned: the start is opened and closed with a 3 x 3 cross. best of 3: three library cells for a third of the calls each.
step sizes: the library start with other step sizes, chosen on development requests again.
3 px: the main comparison repeated with the minimum feature size, since the library start might be held back by thin features.
python studies/s5_controls.py
"""
import torch
from common import DEV_SEED, generators, NAMES, Library, Optimiser, Problem, Request, Rules, best_lr, requests, save, score
from invcells import design

H, L, rules, clean, out = Problem(NAMES), Library.load("data/library.npz"), Rules(), Rules(True, True), {}


def cleaned(lr, r, total):
    x = clean(L.starts(r, H, 1, tidy=True)[0])
    return design(Optimiser(lr), r, H, total, start=x, rules=rules)


for total in (17, 33, 65):
    dev = {k: Request.equal(t, NAMES) for k, t in requests(seed=DEV_SEED, n=64, rules=rules).items()}
    err = {}
    for lr in (0.15, 0.2, 0.3, 0.4, 0.6):
        e = [cleaned(lr, r, total).error.median().item() for r in dev.values()]
        err[lr] = e[0] * e[1]
    lr = min(err, key=err.get)
    for fam, t in requests(rules=rules).items():
        r = Request.equal(t, NAMES)
        q = design(Optimiser(best_lr("library", total // 3, True)), r, H, total // 3, candidates=3, start="library", library=L, rules=rules)
        i = q.error.view(-1, 3).argmin(1) + 3 * torch.arange(len(r), device="cuda")
        for name, x in (("library, cleaned", cleaned(lr, r, total).cells), ("library, best of 3", q.cells[i])):
            s = score(x, r, NAMES)
            out[f"{name}|{fam}|{total}"] = dict(error=s["error"].tolist(), lr=lr)
            print(name, fam, total, "lr", lr, f"err {s['error'].median():.4f}", flush=True)
    save("s5_controls", out)
T, gens = requests(rules=clean), generators(("feedback", "feedback_disc"))
for total in (17, 33, 65):
    for name, m, start in [("library", None, "library"), ("foam", None, "foam")] + [(f"{k}, 5 passes", g, "foam") for k, g in gens.items()]:
        for fam, t in T.items():
            r = Request.equal(t, NAMES)
            o = Optimiser(best_lr(start if m is None else "library", total - 5 * (m is not None), True))
            q = design(m or o, r, H, total, start=start, library=L, rules=clean, polish=total - 5 if m else 0, optimiser=o)
            s = score(q.cells, r, NAMES)
            out[f"3 px, {name}|{fam}|{total}"] = dict(error=s["error"].tolist())
            print("3 px", name, fam, total, f"err {s['error'].median():.4f}", flush=True)
    save("s5_controls", out)
