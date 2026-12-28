"""Time per design at 9 calls, connected cells, ten properties, batch of 64 requests. Run with an otherwise idle GPU. python studies/timing.py"""
import time
import torch
from common import FAMILIES, NAMES, TEST_SEED, Generator, Library, Optimiser, Problem, Request, save
from invcells import Rules, design

H, L, rules, out = Problem(NAMES), Library.load("data/library.npz"), Rules(), {}
r = Request.equal(H(rules(FAMILIES["ellipses"](64, torch.Generator("cuda").manual_seed(TEST_SEED)))), NAMES)
for name, m, start in (("library + optimisation", Optimiser(0.3), "library"), ("foam + optimisation", Optimiser(0.5), "foam"),
                       ("generator", Generator.load("data/feedback_disc_0.pt"), "foam")):
    t = []
    for _ in range(4):
        torch.cuda.synchronize(); t0 = time.time()
        design(m, r, H, 9, 1, start, L, rules)
        torch.cuda.synchronize(); t.append((time.time() - t0) / 64)
    out[name] = sorted(t[1:])[1]
    print(name, f"{out[name] * 1000:.0f} ms per design", [round(v * 1000) for v in t])
save("timing", out)
