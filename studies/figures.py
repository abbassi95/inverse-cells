"""Figures of the README from results/*.json and real designs. python studies/figures.py verdicts|curves|gallery ..."""
import re
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch
from common import load_results as load, ratio
from draw import INK, LINE, MUTED, field, picture
from invcells import Generator, Library, Optimiser, Problem, Request, Rules, design
from invcells.rules import loose
from invcells.structures import struts

BLUE, ORANGE, VIOLET, GREEN = "#1f6fd0", "#c9500f", "#6a4ce2", "#007a62"


def pooled(d, key, kind):
    e = [d[k]["error"] for s in range(3) if (k := key.format(f"{kind}_{s}")) in d]
    return np.exp(np.mean(np.log(np.maximum(e, 1e-4)), 0))


def verdicts():
    s2, s3, s5 = load("s2"), load("s3"), load("s5")
    rows = [("Ten properties, 9 calls", s2, "connected|{}|FAM|9", "library + optimisation", "feedback_disc"),
            ("Ten properties, 17 calls", s2, "connected|{}|FAM|17", "library + optimisation", "feedback_disc"),
            ("Same with 3-pixel rule, 9 calls", s2, "connected, 3 px|{}|FAM|9", "library + optimisation", "feedback_disc"),
            ("Same with 3-pixel rule, 17 calls", s2, "connected, 3 px|{}|FAM|17", "library + optimisation", "feedback_disc"),
            ("Start for optimisation, 33 calls", s5, "{}|FAM|33", "library", "feedback_disc", ", 5 passes"),
            ("Start for optimisation, 65 calls", s5, "{}|FAM|65", "library", "feedback_disc", ", 5 passes"),
            ("Same with 3-pixel rule, 33 calls", s5, "3 px, {}|FAM|33", "library", "feedback_disc", ", 5 passes"),
            ("Same with 3-pixel rule, 65 calls", s5, "3 px, {}|FAM|65", "library", "feedback_disc", ", 5 passes"),
            ("Three conductivities only", s3, "conductivity|{}|FAM|9", "library + optimisation", "general_disc"),
            ("Stiffness and solid share", s3, "stiffness and volume|{}|FAM|9", "library + optimisation", "general_disc"),
            ("Mixed subset", s3, "mixed|{}|FAM|9", "library + optimisation", "general_disc"),
            ("With permeability, never trained", s3, "permeability and conductivity|{}|FAM|9", "library + optimisation", "general_disc")]
    f, a = plt.subplots(figsize=(10, 6.2))
    for i, (label, d, key, base, gen, *end) in enumerate(rows):
        for fam, c, o, m in (("ellipses", BLUE, -0.13, "o"), ("struts", ORANGE, 0.13, "s")):
            k = key.replace("FAM", fam)
            r = ratio(pooled(d, k.replace("{}", "{}" + (end[0] if end else "")), gen), np.maximum(d[k.format(base)]["error"], 1e-4))
            a.plot(r[1:], [i + o] * 2, color=c, lw=2, solid_capstyle="round")
            a.plot(r[0], i + o, m, color=c, ms=8, mec="w", label=f"requests from {fam}" if i == 0 else None)
    a.axvline(1, color=INK, lw=1)
    a.set_xscale("log"), a.set_xticks([0.5, 0.7, 1, 2, 4, 8], ["0.5", "0.7", "1", "2", "4", "8"]), a.minorticks_off()
    a.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK), a.invert_yaxis(), a.tick_params(length=0), a.grid(axis="y", visible=False)
    for y in (3.5, 7.5):
        a.axhline(y, color=LINE, lw=1)
    a.spines["left"].set_visible(False)
    a.set_xlabel("error of the generator with discriminator divided by the error from the library, equal solver calls (95 % interval)")
    a.text(0.97, -0.9, "generator better", ha="right", color=MUTED), a.text(1.03, -0.9, "library better", color=MUTED)
    a.set_xlim(0.42, None), a.legend(loc="center right", bbox_to_anchor=(1, 0.62))
    f.tight_layout(), f.savefig("figures/verdicts.png", dpi=170), plt.close(f)


def curves():
    d = load("s5")
    f, ax = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for a, fam in zip(ax, ("ellipses", "struts")):
        for label, pat, c in (("random foam", r"foam", GREEN), ("library cell", r"library", ORANGE), ("generator, 5 passes", r"feedback_\d, 5 passes", BLUE),
                              ("generator with discriminator, 5 passes", r"feedback_disc_\d, 5 passes", VIOLET)):
            e = np.array([v["curve"] for k, v in d.items() if re.fullmatch(pat, k.split("|")[0]) and k.split("|")[1:] == [fam, "65"]])
            x = np.arange(1, e.shape[1] + 1)
            if len(e) > 1:
                a.fill_between(x, e.min(0), e.max(0), color=c, alpha=0.15, lw=0)
            a.plot(x, e.mean(0), color=c, lw=2, label=label)
        a.set_yscale("log"), a.set_yticks([0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"]), a.minorticks_off()
        a.set_title(f"requests from {fam}", loc="left", fontsize=11), a.set_xlabel("solver calls per design"), a.set_ylim(0.01, 1.5)
    ax[0].set_ylabel("median error, best so far"), ax[0].legend(title="start of the optimisation", alignment="left")
    f.tight_layout(), f.savefig("figures/curves.png", dpi=170), plt.close(f)


def gallery():
    """Rows: methods. Columns: different cells for one request, with the field named on the left."""
    from invcells.solvers import DEVICE
    names = ["k11", "k22", "k12", "vf", "C11", "C22", "C12", "C33", "C13", "C23"]
    H, rules, L = Problem(names), Rules(), Library.load("data/library.npz")
    x = struts(16, torch.Generator(DEVICE).manual_seed(77))
    r = Request.equal(H(rules(x[loose(x) == 0][1:2])), names)  # a cell that is connected before the rule is applied
    print("request", dict(zip(names, [round(v, 3) for v in r.lo[0].tolist()])))
    f, ax = plt.subplots(3, 6, figsize=(12, 6.6))
    rows = (("Generator with\ndiscriminator", Generator.load("data/feedback_disc_0.pt"), "foam", "flux"),
            ("Library +\noptimisation", Optimiser(0.2), "library", "flux"), ("Foam +\noptimisation", Optimiser(0.4), "foam", "flux"))
    for a, (label, m, start, kind) in zip(ax, rows):
        q = design(m, r, H, 17, 6, start, L, rules)
        F = field(q.cells, kind)
        for k, i in enumerate(q.error.argsort().tolist()):
            a[k].imshow(picture(q.cells[i].cpu(), F[i], tiles=2, up=5)), a[k].set_title(f"error {q.error[i]:.3f}", fontsize=10, color=MUTED, pad=3)
            a[k].set_xticks([]), a[k].set_yticks([]), a[k].spines[:].set_visible(False)
        a[0].set_ylabel(label, fontsize=12, color=INK, rotation=0, ha="right", va="center", labelpad=8)
    f.tight_layout(w_pad=0.4, h_pad=0.6), f.savefig("figures/gallery.png", dpi=150, facecolor="white"), plt.close(f)


if __name__ == "__main__":
    for w in sys.argv[1:]:
        dict(verdicts=verdicts, curves=curves, gallery=gallery)[w]()
