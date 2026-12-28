"""Marks the test requests whose reference cell has at most 1 % loose solid before the connectivity rule is applied.

For the other cells (separate solid ellipses) the rule leaves a single island, which is not a meaningful request. Noticed after the runs,
when the gallery figure was drawn. Written to results/sound.json; the summary gives the main numbers for the marked requests.
"""
import torch
from common import FAMILIES, NAMES, TEST_SEED, Problem, save
from invcells import Rules
from invcells.rules import loose

H, out = Problem(NAMES), {}
for n in (48, 128):  # the random numbers depend on the batch size
    for k, f in FAMILIES.items():
        x = f(n, torch.Generator("cuda").manual_seed(TEST_SEED))
        ok = loose(x) <= 0.01
        p = H(Rules()(x))
        out[f"{k}|{n}"] = ok.tolist()
        print(k, n, "sound", int(ok.sum()), "k11 of the others", [round(v, 3) for v in p[~ok, 0].tolist()[:12]], "vf", [round(v, 2) for v in p[~ok, 3].tolist()[:12]])
save("sound", out)
