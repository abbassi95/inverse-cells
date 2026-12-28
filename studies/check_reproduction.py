"""Repeats a part of study S2 and compares it with the stored results. python studies/check_reproduction.py

Needs a CUDA device, because the random numbers of the requests depend on it. The generators use files of the repository only.
The library is compared if data/library.npz exists (a rebuilt library gives slightly different numbers).
"""
import json
from pathlib import Path
import numpy as np
from common import NAMES, Generator, Library, Optimiser, Problem, Request, Rules, best_lr, requests, score
from invcells import design

H, rules, stored = Problem(NAMES), Rules(), {}
for f in Path("results").glob("s2_*.json"):
    stored.update(json.loads(f.read_text()))
runs = [(f"{k}_0", Generator.load(f"data/{k}_0.pt"), "foam", None) for k in ("feedback", "feedback_disc", "general", "general_disc")]
runs.append(("foam + optimisation", Optimiser(best_lr("foam", 9, True)), "foam", None))
if Path("data/library.npz").exists():
    runs.append(("library + optimisation", Optimiser(best_lr("library", 9, True)), "library", Library.load("data/library.npz")))
worst = 0
for name, method, start, library in runs:
    for family, t in requests(rules=rules).items():
        r = Request.equal(t, NAMES)
        new = score(design(method, r, H, 9, start=start, library=library, rules=rules).cells, r, NAMES)["error"].numpy()
        old = np.array(stored[f"connected|{name}|{family}|9"]["error"])
        change = abs(np.median(new) / np.median(old) - 1)
        worst = max(worst, change)
        print(f"{name:24} {family:9} median error stored {np.median(old):.4f}, now {np.median(new):.4f}, "
              f"identical for {np.mean(np.abs(new - old) < 1e-6) * 100:.0f} % of the requests")
print(f"largest change of a median: {worst * 100:.1f} %")
raise SystemExit(int(worst > 0.1))
