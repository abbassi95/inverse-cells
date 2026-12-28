"""Figures of the README from results/*.json and real designs. python studies/figures.py verdicts|diversity|curves|gallery ..."""
import re
import sys
from pathlib import Path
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


def save(f, name):
    """PNG for the documentation, SVG and PDF for papers and slides. Text is stored as outlines."""
    Path("figures/vector").mkdir(exist_ok=True)
    f.savefig(f"figures/{name}.png", dpi=170 if f.get_figwidth() < 15 else 100, facecolor="white")
    f.savefig(f"figures/vector/{name}.svg", metadata=dict(Date=None)), f.savefig(f"figures/vector/{name}.pdf", metadata=dict(CreationDate=None))
    plt.close(f)


def verdicts():
    """Error ratios. Filled: main tables. Open: with the requests that were left out."""
    both = [{s: load(s, sound) for s in ("s2", "s3", "s5")} for sound in (True, False)]
    rows = [("s2", "9 calls", "connected|{}|FAM|9"), ("s2", "17 calls", "connected|{}|FAM|17"),
            ("s2", "9 calls, 3-pixel rule", "connected, 3 px|{}|FAM|9"), ("s2", "17 calls, 3-pixel rule", "connected, 3 px|{}|FAM|17"),
            ("s5", "33 calls", "{}|FAM|33"), ("s5", "65 calls", "{}|FAM|65"),
            ("s5", "33 calls, 3-pixel rule", "3 px, {}|FAM|33"), ("s5", "65 calls, 3-pixel rule", "3 px, {}|FAM|65"),
            ("s3", "three conductivities", "conductivity|{}|FAM|9"), ("s3", "stiffness and solid share", "stiffness and volume|{}|FAM|9"),
            ("s3", "mixed subset", "mixed|{}|FAM|9"), ("s3", "permeability, not trained", "permeability and conductivity|{}|FAM|9")]
    heads = ("All ten trained properties", "First five calls by the generator, then optimisation", "Other combinations of properties, 9 calls")
    f, a = plt.subplots(figsize=(11, 8.2))
    a.axvspan(0.4, 1, color=VIOLET, alpha=0.07, lw=0), a.axvspan(1, 6, color=ORANGE, alpha=0.07, lw=0)
    y, ticks = 0, []
    for i, (study, label, key) in enumerate(rows):
        if i % 4 == 0:
            a.text(0.405, y + 0.12, heads[i // 4], fontsize=13, color=INK, va="center", bbox=dict(facecolor="white", edgecolor="none", pad=2.5))
            y += 0.85
        gen, base, end = dict(s2=("feedback_disc", "library + optimisation", ""), s5=("feedback_disc", "library", ", 5 passes"),
                              s3=("general_disc", "library + optimisation", ""))[study]
        for fam, o, m, c in (("ellipses", -0.16, "o", INK), ("struts", 0.16, "s", "#6f8592")):
            k = key.replace("FAM", fam)
            for d, full in zip(both, (True, False)):
                r = ratio(pooled(d[study], k.replace("{}", "{}" + end), gen), np.maximum(d[study][k.format(base)]["error"], 1e-4))
                if full:
                    a.plot(r[1:], [y + o] * 2, color=c, lw=2.2, solid_capstyle="round", zorder=3)
                a.plot(r[0], y + o, m, mfc=c if full else "white", mec="white" if full else c, mew=1 if full else 1.6, ms=9.5 if full else 7.5, zorder=5 if full else 4)
        ticks.append((y, label))
        y += 1 if i % 4 < 3 else 1.1
    a.axvline(1, color=INK, lw=1.2, zorder=2)
    a.set_xscale("log"), a.set_xticks([0.5, 0.7, 1, 1.5, 2, 3, 4], ["0.5", "0.7", "1", "1.5", "2", "3", "4"]), a.minorticks_off()
    a.set_yticks([t for t, _ in ticks], [n for _, n in ticks], color=INK, fontsize=12), a.tick_params(length=0), a.tick_params(axis="x", labelsize=12)
    a.grid(axis="y", visible=False), a.spines["left"].set_visible(False), a.set_xlim(0.4, 4.6), a.set_ylim(y - 0.4, -0.45)
    a.set_xlabel("error of the generator with discriminator / error of library and optimisation", fontsize=12.5)
    a.text(0.985, 1.012, "library and optimisation more accurate", ha="right", color=ORANGE, transform=a.transAxes, fontsize=13)
    a.text(0.0, 1.012, "generator more accurate", color=VIOLET, transform=a.transAxes, fontsize=13)
    h = [plt.Line2D([], [], marker=m, color=c, ls="", ms=9, label=n) for m, c, n in (("o", INK, "requests from ellipses"), ("s", "#6f8592", "requests from struts"))]
    h += [plt.Line2D([], [], marker="o", color=INK, lw=2.2, ms=9, label="without the excluded requests, 95 % interval"),
          plt.Line2D([], [], marker="o", mfc="white", mec=INK, mew=1.6, ls="", ms=7.5, label="all requests")]
    f.legend(handles=h, loc="lower center", ncols=2, fontsize=12, columnspacing=3)
    f.tight_layout(rect=(0, 0.075, 1, 1)), save(f, "verdicts")


def diversity():
    """Clearly different valid designs of 16 candidates, for each rule and number of calls."""
    main, every = load("s1"), load("s1", False)
    mean = lambda d, pre, n, fam, calls: float(np.mean([np.mean(v["distinct"]) for k, v in d.items() if re.fullmatch(re.escape(pre) + n + rf"\|{fam}\|{calls}", k)]))
    lib, gen = r"library \+ optimisation", r"feedback_disc_\d"
    f, ax = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
    for a, (title, pre, calls) in zip(ax, (("9 solver calls", "", 9), ("9 solver calls, 3-pixel rule", "3 px, ", 9), ("17 solver calls", "", 17))):
        for i, fam in enumerate(("ellipses", "struts")):
            for o, n, c in ((-0.19, lib, ORANGE), (0.19, gen, VIOLET)):
                v, w = mean(main, pre, n, fam, calls), mean(every, pre, n, fam, calls)
                print(title, fam, n[:8], round(v, 2), "all", round(w, 2))
                a.bar(i + o, v, 0.34, color=c, zorder=2), a.text(i + o, (max(v, w) if w - v < 1 else v) + 0.35, f"{v:.1f}", ha="center", fontsize=14)
                a.plot([i + o - 0.17, i + o + 0.17], [w, w], color=INK, lw=2.4, zorder=3)
        a.set_title(title, loc="left", fontsize=14.5, pad=12), a.set_xticks([0, 1], ["requests from\nellipses", "requests from\nstruts"], fontsize=13, color=INK)
        a.set_ylim(0, 17.6), a.set_yticks([0, 4, 8, 12, 16]), a.tick_params(length=0, labelsize=13), a.grid(axis="x", visible=False), a.spines["left"].set_visible(False)
    ax[0].set_ylabel("different valid designs of 16", fontsize=13.5)
    h = [plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="library and optimisation"), plt.Rectangle((0, 0), 1, 1, color=VIOLET, label="generator with discriminator"),
         plt.Line2D([], [], color=INK, lw=2.4, label="the same with all requests")]
    f.legend(handles=h, loc="lower center", ncols=3, fontsize=13), f.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5), save(f, "diversity")


def curves():
    d = load("s5")
    f, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for a, fam in zip(ax, ("ellipses", "struts")):
        for label, pat, c in (("random foam", r"foam", GREEN), ("library cell", r"library", ORANGE), ("generator, 5 passes", r"feedback_\d, 5 passes", BLUE),
                              ("generator with discriminator, 5 passes", r"feedback_disc_\d, 5 passes", VIOLET)):
            e = np.array([v["curve"] for k, v in d.items() if re.fullmatch(pat, k.split("|")[0]) and k.split("|")[1:] == [fam, "65"]])
            x = np.arange(1, e.shape[1] + 1)
            if len(e) > 1:
                a.fill_between(x, e.min(0), e.max(0), color=c, alpha=0.15, lw=0)
            a.plot(x, e.mean(0), color=c, lw=2.6, label=label)
        a.set_yscale("log"), a.set_yticks([0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"]), a.minorticks_off()
        a.set_title(f"requests from {fam}", loc="left", fontsize=14), a.set_xlabel("solver calls per design", fontsize=13), a.tick_params(labelsize=12), a.set_ylim(0.01, 1.5)
    ax[0].set_ylabel("median error, best so far", fontsize=13), ax[0].legend(title="start of the optimisation", alignment="left", fontsize=12, title_fontsize=12)
    f.tight_layout(w_pad=2), save(f, "curves")


def gallery():
    """Rows: methods. Columns: different cells for one request, with the field named on the left."""
    from invcells.solvers import DEVICE
    names = ["k11", "k22", "k12", "vf", "C11", "C22", "C12", "C33", "C13", "C23"]
    H, rules, L = Problem(names), Rules(), Library.load("data/library.npz")
    x = struts(16, torch.Generator(DEVICE).manual_seed(77))
    r = Request.equal(H(rules(x[loose(x) == 0][1:2])), names)  # a cell that is connected before the rule is applied
    print("request", dict(zip(names, [round(v, 3) for v in r.lo[0].tolist()])))
    f, ax = plt.subplots(3, 5, figsize=(12, 7.9))
    rows = (("Generator with\ndiscriminator", Generator.load("data/feedback_disc_0.pt"), "foam", "flux"),
            ("Library +\noptimisation", Optimiser(0.2), "library", "flux"), ("Foam +\noptimisation", Optimiser(0.4), "foam", "flux"))
    for a, (label, m, start, kind) in zip(ax, rows):
        q = design(m, r, H, 17, 5, start, L, rules)
        F = field(q.cells, kind)
        for k, i in enumerate(q.error.argsort().tolist()):
            a[k].imshow(picture(q.cells[i].cpu(), F[i], tiles=2, up=5)), a[k].set_title(f"error {q.error[i]:.3f}", fontsize=13, color=MUTED, pad=4)
            a[k].set_xticks([]), a[k].set_yticks([]), a[k].spines[:].set_visible(False)
        a[0].set_ylabel(label, fontsize=15, color=INK, rotation=0, ha="right", va="center", labelpad=8)
    f.tight_layout(w_pad=0.4, h_pad=0.6), f.savefig("figures/gallery.png", dpi=150, facecolor="white"), plt.close(f)


if __name__ == "__main__":
    for w in sys.argv[1:]:
        dict(verdicts=verdicts, diversity=diversity, curves=curves, gallery=gallery)[w]()
