"""Diagram of the design loop with real cells and a real sensitivity. python studies/diagram.py"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from draw import COLOR, INK, LINE, MUTED, picture
from figures import save
from invcells import Problem, Request
from invcells.library import NAMES
from invcells.methods import foams

VIOLET, ORANGE, STEEL, PALE = COLOR["generator_disc"], COLOR["library"], "#2b3f4b", "#eef2f4"
D = np.load("results/animations.npz")
start, cell = (torch.tensor(D["cells"][i][0]).float()[None] for i in (0, 1))
g = Problem(NAMES, "cpu").sensitivity(cell, Request(dict(zip(NAMES, D["request"].tolist())), device="cpu"))[2][0].numpy()
f = plt.figure(figsize=(19.2, 10.8), facecolor="white")
a = f.add_axes([0, 0, 1, 1])
a.set_xlim(0, 1920), a.set_ylim(1080, 0), a.axis("off")


def box(x, y, w, h, title, text="", color=STEEL, fill="white", dark=False, size=27):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", facecolor=color if dark else fill, edgecolor=color, lw=2.6, zorder=3))
    n = text.count("\n") + 1 if text else 0
    a.text(x + w / 2, y + h / 2 - 15 * n, title, ha="center", va="center", fontsize=size * 0.72, color="white" if dark else INK, zorder=4)
    if text:
        a.text(x + w / 2, y + h / 2 + 19, text, ha="center", va="center", fontsize=21 * 0.72, color="white" if dark else MUTED, zorder=4, linespacing=1.35)


def image(x, y, s, im, **k):
    a.imshow(im, extent=(x, x + s, y + s, y), zorder=3, aspect="auto", **k)
    a.add_patch(plt.Rectangle((x, y), s, s, fill=False, edgecolor=STEEL, lw=2, zorder=4))


def arrow(*points, color=INK, dashed=False, label=None, at=None, **k):
    p = np.array(points, float)
    for q, r in zip(p[:-2], p[1:-1]):
        a.plot(*np.array([q, r]).T, color=color, lw=3, ls=(0, (4, 2.5)) if dashed else "-", zorder=2, solid_capstyle="round")
    a.add_patch(FancyArrowPatch(p[-2], p[-1], arrowstyle="-|>,head_length=9,head_width=5", mutation_scale=1.6, color=color, lw=3, ls=(0, (4, 2.5)) if dashed else "-",
                                shrinkA=0, shrinkB=0, zorder=2))
    if label:
        a.text(*at, label, fontsize=21 * 0.72, color=color if color != INK else MUTED, linespacing=1.3, **{"ha": "center", "va": "center", **k})


text = lambda x, y, s, size=21, color=MUTED, **k: a.text(x, y, s, fontsize=size * 0.72, color=color, linespacing=1.35, **k)
text(60, 74, "One design step: solve, compare, change", 40, INK)
text(60, 114, "The loop is repeated for each solver call, for example 9 times. The best solved cell is the result.", 24)

# design loop
image(60, 176, 130, picture(start[0], tiles=1, up=4)), text(206, 216, "Start\nrandom foam or\nlibrary cell", 21, va="center")
image(60, 390, 250, picture(cell[0], tiles=1, up=6)), text(60, 676, "Current cell\n64 x 64 pixels, repeats in x and y", 21, va="center")
arrow((125, 306), (125, 386))
box(410, 430, 270, 170, "Physics solver", "heat conduction\nelasticity, slow flow", dark=True)
arrow((310, 515), (406, 515))
box(800, 176, 270, 110, "Request", "values or limits")
box(800, 376, 270, 110, "Properties", "of the current cell")
arrow((680, 470), (740, 470), (740, 431), (796, 431))
box(1170, 260, 270, 130, "Property errors", "requested - achieved")
arrow((1070, 231), (1120, 231), (1120, 300), (1166, 300)), arrow((1070, 431), (1120, 431), (1120, 350), (1166, 350))
v = np.quantile(np.abs(g), 0.98)
image(800, 530, 190, np.kron(g, np.ones((4, 4))), cmap="PuOr", vmin=-v, vmax=v)
arrow((680, 560), (740, 560), (740, 625), (796, 625)), text(1006, 585, "Sensitivities\nderivative of the total\nerror for each pixel", 21, va="center")
a.add_patch(FancyBboxPatch((1530, 190), 340, 500, boxstyle="round,pad=0,rounding_size=10", facecolor=PALE, edgecolor="none", zorder=1))
text(1700, 226, "Change of the cell, one of two", 23, INK, ha="center", va="center")
box(1555, 256, 290, 170, "Generator", "trained U-Net\nsees cell, request, errors\nand sensitivities", color=VIOLET, dark=True)
box(1555, 510, 290, 150, "Gradient optimisation", "Adam step along\nthe sensitivities", color=ORANGE, dark=True)
arrow((1440, 325), (1551, 325))
arrow((990, 690), (1490, 690), (1490, 590), (1551, 590)), arrow((1490, 600), (1490, 385), (1551, 385))
box(640, 752, 420, 76, "Rules: one piece, no thin parts", size=25)
arrow((1700, 690), (1700, 790), (1064, 790)), text(1390, 768, "changed cell", 21, ha="center")
arrow((640, 790), (385, 790), (385, 560), (314, 560))

# training
a.add_patch(FancyBboxPatch((40, 858), 1840, 186, boxstyle="round,pad=0,rounding_size=10", facecolor="#f3f0fc", edgecolor="none", zorder=0))
text(64, 894, "Only while the generator is trained", 25, VIOLET, va="center")
image(64, 918, 108, picture(start[0], tiles=1, up=4)), text(188, 972, "random foams\nas examples", 21, va="center")
box(420, 912, 330, 112, "Discriminator", "compares small patches", color=VIOLET)
arrow((330, 968), (416, 968), color=VIOLET, dashed=True)
arrow((585, 790), (585, 908), color=VIOLET, dashed=True), text(600, 884, "designed cells", 21, VIOLET, va="center")
box(1010, 912, 400, 112, "Training loss", "property error + shape score", color=VIOLET)
arrow((750, 968), (1006, 968), color=VIOLET, dashed=True, label="shape score", at=(878, 948))
arrow((1130, 690), (1130, 908), color=VIOLET, dashed=True), text(1146, 884, "solver gradient", 21, VIOLET, va="center")
arrow((1410, 968), (1880, 968), (1880, 341), (1849, 341), color=VIOLET, dashed=True), text(1640, 948, "updates the weights", 21, VIOLET, ha="center", va="center")
save(f, "architecture")
