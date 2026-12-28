"""Requests, scoring and method lists shared by the studies."""
import json
from pathlib import Path
import numpy as np
import torch
from invcells import Generator, Library, Optimiser, Problem, Request, Rules  # noqa: F401, also for the studies
from invcells.library import NAMES
from invcells.rules import enclosed, loose, perimeter, thin
from invcells.structures import ellipses, struts

FAMILIES = dict(ellipses=ellipses, struts=struts)
KINDS = dict(conventional=(), earlier=("feedback", "feedback_disc"), general=("general", "general_disc"))
DEV_SEED, TEST_SEED = 80001, 90003


def requests(names=NAMES, n=128, seed=TEST_SEED, rules=None):
    """Values of cells from the two test families. With rules, the cells obey them first, so every request is feasible."""
    H, out = Problem(names), {}
    for k, f in FAMILIES.items():
        x = f(n, torch.Generator("cuda").manual_seed(seed))
        with torch.no_grad():
            out[k] = torch.cat([H(q) for q in (rules(x) if rules else x).split(64)])
    return out


def score(x, request, names):
    """Error of binary cells, solved again in double precision, and geometric measures (one value per cell)."""
    H = Problem(names, dtype=torch.float64, tol=1e-6)
    with torch.no_grad():
        p = torch.cat([H(q.double()) for q in x.split(64)])
    return dict(error=H.error(p, request).sqrt().float().cpu(), loose=loose(x).cpu(), thin=thin(x).cpu(),
                enclosed=enclosed(x).cpu(), perimeter=perimeter(x).cpu())


def ratio(a, b, runs=2000, seed=0):
    """Ratio of the median errors a / b over the same requests with a 95 % bootstrap interval."""
    a, b, g = np.asarray(a), np.asarray(b), np.random.default_rng(seed)
    i = g.integers(0, len(a), (runs, len(a)))
    q = np.median(a[i], 1) / np.median(b[i], 1)
    return [float(np.median(a) / np.median(b)), *np.percentile(q, [2.5, 97.5]).tolist()]


def save(name, data):
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}.json").write_text(json.dumps(data, indent=1), newline="\n")


def generators(kinds=("feedback", "feedback_disc"), seeds=(0, 1, 2)):
    return {f"{k}_{s}": Generator.load(f"data/{k}_{s}.pt") for k in kinds for s in seeds if Path(f"data/{k}_{s}.pt").exists()}


def best_lr(start, calls, rules, what="lr"):
    """Setting with the lowest development error (geometric mean over both families), for the closest tuned number of calls."""
    q = [r for r in json.loads(Path("results/tune.json").read_text()) if r["start"] == start and r["rules"] == rules and not r["smooth"]]
    near = min({r["calls"] for r in q}, key=lambda c: abs(np.log(c / max(calls, 1))))
    b = min((r for r in q if r["calls"] == near), key=lambda r: np.prod(r["error"]))
    return b.get(what, False)


def best_smooth(rules):
    """Largest perimeter weight that raises the development error by at most 10 % on average."""
    q = [r for r in json.loads(Path("results/tune.json").read_text()) if r["start"] == "library" and r["rules"] == rules and
         r["calls"] == 9 and r["lr"] == 0.2]
    ref = next(np.prod(r["error"])**0.5 for r in q if not r["smooth"])
    return max((r["smooth"] for r in q if np.prod(r["error"])**0.5 <= 1.1 * ref), default=0)


def load_results(study, sound=True):
    """All parts of one study. sound: only requests marked by sound_requests.py, except where no rule was applied."""
    out = {}
    for p in (*KINDS, "control", "controls"):
        f = Path(f"results/{study}_{p}.json")
        if f.exists():
            out.update(json.loads(f.read_text()))
    if sound:
        marks = json.loads(Path("results/sound.json").read_text())
        for k, v in out.items():
            if k.startswith("no rule"):
                continue
            fam = next(f for f in FAMILIES if f in k.split("|"))
            for q, a in v.items():
                if isinstance(a, list) and f"{fam}|{len(a)}" in marks:
                    v[q] = [x for x, m in zip(a, marks[f"{fam}|{len(a)}"]) if m]
    return out
