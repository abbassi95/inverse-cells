"""S3: requests with other combinations of constraints, and a physics that no generator was trained with.
python studies/s3_constraints.py conventional|earlier|general"""
import sys
from common import KINDS, NAMES, Library, Optimiser, Problem, Request, Rules, best_lr, generators, requests, save, score
from invcells import design

P = ["logK11", "logK22"]
CASES = {
    "conductivity": lambda v: dict(k11=v["k11"], k22=v["k22"], k12=v["k12"]),
    "stiffness and volume": lambda v: dict(C11=v["C11"], C22=v["C22"], C33=v["C33"], vf=v["vf"]),
    "mixed": lambda v: dict(k11=v["k11"], C22=v["C22"], C12=v["C12"], vf=v["vf"]),
    # stiffer and more conductive than the reference cell at equal volume: one-sided limits, 5 % tighter than the reference
    "limits": lambda v: dict(k11=(1.05 * v["k11"], None), C22=(1.05 * v["C22"], None), vf=(None, v["vf"])),
    "permeability and conductivity": lambda v: dict(logK11=v["logK11"], logK22=v["logK22"], k11=v["k11"], k22=v["k22"], vf=v["vf"]),
    "all twelve": lambda v: {n: v[n] for n in NAMES + P},
}
L, rules = Library.load("data/library.npz"), Rules()
assert all(n in L.names for n in P), "the library has no permeability, see studies/build_library.py"
T = {f: dict(zip(NAMES + P, t.T)) for f, t in requests(NAMES + P, rules=rules).items()}
part, out = sys.argv[1], {}
gens = generators(KINDS[part])
for case, f in CASES.items():
    for calls in (9, 17):
        runs = [] if part != "conventional" else [("library + optimisation", Optimiser(best_lr("library", calls, True)), "library"),
                                                ("foam + optimisation", Optimiser(best_lr("foam", calls, True)), "foam")]
        runs += [] if part == "conventional" else [(k, g, "foam") for k, g in gens.items()]
        for name, m, start in runs:
            for fam, v in T.items():
                r = Request(f(v))
                q = design(m, r, Problem(r.names), calls, start=start, library=L, rules=rules)
                s = score(q.cells, r, r.names)
                out[f"{case}|{name}|{fam}|{calls}"] = dict(error=s["error"].tolist(), seconds=q.seconds)
                print(case, "|", name, fam, calls, f"err {s['error'].median():.4f} {q.seconds:.1f}s", flush=True)
    save("s3_" + part, out)
