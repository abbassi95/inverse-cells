"""S1: how many clearly different valid cells does each method give for one request? python studies/s1_diversity.py conventional|earlier|general|control

control: library and generator with discriminator, 9 calls, with the 3-pixel rule (added after the control of S5)."""
import sys
from common import KINDS, NAMES, Library, Optimiser, Problem, Request, Rules, best_lr, generators, requests, save, score
from invcells import design
from invcells.rules import distance, distinct

part = sys.argv[1]
R, N, TOL, DIFF = 48, 16, 0.10, 0.15
control = part == "control"
H, L, rules = Problem(NAMES), Library.load("data/library.npz"), Rules(True, control)
T = requests(n=R, rules=rules)
runs = [("library + optimisation", None, "library"), ("foam + optimisation", None, "foam")]
runs += [(k, g, "foam") for k, g in generators(("feedback_disc",) if control else KINDS[part]).items()]
out = {}
if control:
    runs.pop(1)
for calls in (9,) if control else (9, 17):
    for name, m, start in runs:
        if not control and (part == "conventional") == (m is not None):
            continue
        m = m or Optimiser(best_lr(start, calls, True))
        for fam, t in T.items():
            r = Request.equal(t, NAMES)
            q = design(m, r, H, calls, candidates=N, start=start, library=L, rules=rules)
            s = score(q.cells, r.repeat(N), NAMES)
            valid, count, spread = [], [], []
            for b in range(R):
                x, e = q.cells[b * N:(b + 1) * N], s["error"][b * N:(b + 1) * N]
                x = x[(e <= TOL).cuda()]
                valid.append(len(x)), count.append(len(distinct(x, DIFF)))
                if len(x) > 1:
                    d = distance(x, x)
                    spread.append((d.sum() / (len(x) * (len(x) - 1))).item())
            key = f"3 px, {name}|{fam}|{calls}" if control else f"{name}|{fam}|{calls}"
            out[key] = dict(valid=valid, distinct=count, spread=sum(spread) / max(len(spread), 1),
                                               error=s["error"].median().item(), seconds=q.seconds)
            print(name, fam, calls, f"valid {sum(valid) / R:.2f} distinct {sum(count) / R:.2f} served {sum(c > 0 for c in count) / R:.2f} "
                  f"spread {out[key]['spread']:.3f} err {s['error'].median():.4f} {q.seconds:.0f}s", flush=True)
        save("s1_" + part, out)
