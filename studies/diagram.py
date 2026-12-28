"""Diagram of the design loop and of the training, with the outputs of a real design. python studies/diagram.py [compute]

compute: repeats the designs of the opening animation, records one step of design 7 and stores it in results/diagram.npz
(needs data/feedback_disc_0.pt, best on a CUDA GPU). Without it the stored step is drawn.
"""
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from draw import COLOR, INK, LINE, MUTED, picture
from figures import save

STORE, PICK, STEP = "results/diagram.npz", 7, 1
VIOLET, ORANGE, STEEL, PALE, LILAC = COLOR["generator_disc"], COLOR["library"], "#2b3f4b", "#f3f6f7", "#f3f0fc"
SOLID = plt.matplotlib.colors.LinearSegmentedColormap.from_list("solid", ["#fafcfd", STEEL])
MORE, LESS, W, H = "#1c8076", "#a5681c", 1920, 1330


def compute():
    from invcells import Generator, Problem, Request, Rules, design
    from invcells.fields import project
    A = np.load("results/animations.npz")
    names, rules = list(A["names"]), Rules(True, True)
    P, G, seen = Problem(names), Generator.load("data/feedback_disc_0.pt"), []
    r = Request.equal(torch.tensor(A["request"])[None].to(P.device), names)
    forward = G.forward

    def record(h, p, g, q):
        new = forward(h, p, g, q)
        seen.append([t[PICK].cpu() for t in (h, g, new - h, G.condition(p, q))])
        return new

    G.forward = record
    q = design(G, r, P, 9, candidates=16, rules=rules, seed=3, keep=True)
    X, E = (torch.stack([s[k][PICK] for s in q.history]) for k in (0, 2))
    h, g, change, vector = seen[STEP]
    v = h[None].clone().requires_grad_(True)  # first step of the optimiser from the same cell, as in Optimiser.run
    adam = torch.optim.Adam([v], lr=0.4, betas=(0.8, 0.95))
    (project(v, 6.0, rules) * g).sum().backward()
    adam.step()
    np.savez_compressed(STORE, cells=X.numpy(), error=E.numpy(), field=h.numpy(), sensitivity=g.numpy(), generator=change.numpy(),
                        optimiser=(v[0].detach() - h).numpy(), vector=vector.numpy())


if "compute" in sys.argv:
    compute()
D = np.load(STORE)
X, E, best = D["cells"].astype(float), D["error"], int(D["error"].argmin())
f = plt.figure(figsize=(W / 100, H / 100), facecolor="white")
a = f.add_axes([0, 0, 1, 1])
a.set_xlim(0, W), a.set_ylim(H, 0), a.axis("off")


def text(x, y, s, size=23, color=MUTED, **k):
    a.text(x, y, s, fontsize=size * 0.72, color=color, **{"va": "center", "linespacing": 1.3, "zorder": 6, **k})


def panel(x, y, w, h, color, **k):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=10", **{"facecolor": color, "edgecolor": "none", "zorder": 0, **k}))


def box(x, y, w, h, title, body="", color=STEEL, dark=False, dashed=False):
    panel(x, y, w, h, color if dark else "white", edgecolor=color, lw=2.6, ls=(0, (4, 2.5)) if dashed else "-", zorder=3)
    n = body.count("\n") + 1 if body else 0
    text(x + w / 2, y + h / 2 - 15 * n, title, 27, "white" if dark else INK, ha="center")
    if body:
        text(x + w / 2, y + h / 2 + 19, body, 22, "white" if dark else MUTED, ha="center")


def image(x, y, s, im, edge=STEEL, **k):
    a.imshow(im, extent=(x, x + s, y + s, y), zorder=3, aspect="auto", **k)
    a.add_patch(plt.Rectangle((x, y), s, s, fill=False, edgecolor=edge, lw=2.2, zorder=4))


def change(x, y, s, m, edge=STEEL, top=1.0):
    v = np.quantile(np.abs(m), 0.98) * top
    image(x, y, s, np.kron(m, np.ones((4, 4))), edge, cmap="BrBG", vmin=-v, vmax=v)


def arrow(*points, color=INK, dashed=False, head=True, z=2):
    """Line through the points. A white rim keeps crossings readable."""
    p, ls = np.array(points, float), (0, (3.2, 2)) if dashed else "-"
    e = p.copy()
    if head:
        d = p[-1] - p[-2]
        e[-1] -= 12 * d / np.hypot(*d)
    a.plot(*e.T, color="white", lw=8, zorder=z, solid_capstyle="butt", alpha=0.0 if z == 2 else 1)
    a.plot(*e.T, color=color, lw=3, ls=ls, zorder=z, solid_capstyle="butt", solid_joinstyle="round")
    if head:
        a.add_patch(FancyArrowPatch(p[-1] - 18 * d / np.hypot(*d), p[-1], arrowstyle="-|>,head_length=9,head_width=5", mutation_scale=1.6, color=color, lw=0, shrinkA=0, shrinkB=0, zorder=z))


def step(x, y, n, title, body, **k):
    """Numbered caption of one of the four states of the structure."""
    a.add_patch(Circle((x + 15, y), 16, facecolor=INK, edgecolor="none", zorder=5))
    text(x + 15, y + 1, str(n), 22, "white", ha="center"), text(x + 40, y, title, 27, INK)
    text(x, y + 26, body, 22, va="top")


def bars(x, y, v, color):
    v = np.clip(v / np.abs(v).max(), -1, 1)
    a.plot([x - 4, x + 100], [y, y], color=LINE, lw=1.5, zorder=4)
    for i, t in enumerate(v):
        a.add_patch(plt.Rectangle((x + 10 * i, y), 7, -26 * t, facecolor=color, zorder=5))


text(50, 52, "How InverseCells designs a material structure", 42, INK)
text(50, 96, "A physics solver checks every structure. A trained generator or a conventional optimiser proposes the next change.", 25)

# design loop
panel(30, 132, 1860, 828, PALE)
text(56, 166, "Design", 30, INK), text(162, 167, "repeated for each solver call, here 9 times", 24)
arrow((1750, 340), (1750, 212), (180, 212), (180, 336)), text(955, 192, "the updated cell becomes the current cell", 22, ha="center")
image(70, 340, 220, picture(X[STEP], tiles=1, up=6))
step(70, 588, 1, "Current cell", f"solid dark, pores light\nafter {STEP + 1} solver calls: error {E[STEP]:.2f}")
image(70, 700, 104, picture(X[0], tiles=1, up=4)), text(186, 752, "Start: random foam\nor library cell", 22)
arrow((70, 752), (46, 752), (46, 455), (67, 455))
box(340, 380, 190, 150, "Physics solver", "heat, stiffness,\nflow", dark=True)
arrow((290, 455), (336, 455)), arrow((311, 455), (311, 300), (576, 300))
panel(580, 240, 290, 208, "white", edgecolor=LINE, lw=2, zorder=1), text(725, 262, "Maps, 64 x 64 pixels", 21, ha="center")
image(598, 282, 118, D["field"], cmap=SOLID, vmin=-1.6, vmax=1.6), text(657, 424, "structure", 21, ha="center")
change(736, 282, 118, -D["sensitivity"]), text(795, 424, "sensitivities", 21, ha="center")
arrow((530, 425), (553, 425), (553, 370), (576, 370))
panel(580, 476, 290, 208, "white", edgecolor=LINE, lw=2, zorder=1), text(725, 498, "Numbers, one per property", 21, ha="center")
n = len(D["vector"]) // 2
bars(600, 554, D["vector"][:n], STEEL), bars(600, 638, D["vector"][n:], STEEL)
text(712, 546, "requested\nproperties", 21), text(712, 634, "remaining\nerrors", 21)
arrow((530, 485), (553, 485), (553, 630), (576, 630))
text(580, 710, "Sensitivity: effect of a pixel on the error.\nThe user sets the requested values or limits.", 21, va="top")
box(950, 262, 250, 164, "Optimiser", "conventional,\ngradient step (Adam)", ORANGE, dark=True)
box(950, 498, 250, 164, "Generator", "trained U-Net,\nsees all four inputs", VIOLET, dark=True)
arrow((870, 344), (946, 344), color=ORANGE), arrow((908, 344), (908, 555), (946, 555), color=VIOLET), arrow((870, 605), (946, 605), color=VIOLET)
change(1256, 278, 132, D["optimiser"], ORANGE, 1.7), change(1256, 514, 132, D["generator"], VIOLET)
arrow((1200, 344), (1252, 344), color=ORANGE), arrow((1200, 580), (1252, 580), color=VIOLET)
step(1222, 246, 2, "Proposed update", ""), text(1316, 462, "one of the two\nis used", 22, INK, ha="center")
text(1256, 686, "predicted change of\nevery pixel, not a\nfinished cell", 22, va="top")
box(1412, 380, 184, 162, "Apply", "add to structure,\nset solid / pores,\napply rules")
arrow((1388, 344), (1504, 344), (1504, 376), color=ORANGE), arrow((1388, 580), (1504, 580), (1504, 546), color=VIOLET)
old, new = X[STEP], X[STEP + 1]
im = picture(new, tiles=1, up=6).astype(float)
for m, c in ((new > old, MORE), (new < old, LESS)):
    k = np.kron(m, np.ones((6, 6)))[..., None] * 0.85
    im = im * (1 - k) + 255 * np.array(plt.matplotlib.colors.to_rgb(c)) * k
image(1640, 340, 220, im.astype(np.uint8)), arrow((1596, 461), (1636, 461))
step(1640, 588, 3, "Updated cell", f"made by the generator\nthen solved: error {E[STEP + 1]:.2f}")
a.add_patch(plt.Rectangle((1452, 604), 18, 18, facecolor=MORE)), text(1478, 613, "more solid", 21)
a.add_patch(plt.Rectangle((1452, 634), 18, 18, facecolor=LESS)), text(1478, 643, "less solid", 21)
arrow((435, 530), (435, 838), (596, 838)), text(448, 812, "all solved cells", 22)
box(600, 790, 330, 96, "Select", "the cell with the lowest error")
arrow((930, 838), (1656, 838))
image(1660, 726, 200, picture(X[best], tiles=1, up=6))
step(1388, 874, 4, "Final design", f"best of {len(E)} solver calls\nerror {E[best]:.2f}")

# training
panel(30, 992, 1860, 312, LILAC)
text(56, 1028, "Training", 30, VIOLET), text(178, 1029, "once, before any design", 24)
image(56, 1076, 104, picture(X[0], tiles=1, up=4)), text(56, 1196, "random foams\nand requests", 22, va="top")
box(236, 1074, 250, 108, "Generator", "four passes of the loop", VIOLET, dark=True), arrow((160, 1128), (232, 1128), color=VIOLET)
image(562, 1076, 104, picture(X[STEP + 1], tiles=1, up=4)), arrow((486, 1128), (558, 1128), color=VIOLET), text(614, 1054, "designs", 22, ha="center")
box(860, 1040, 330, 92, "Physics solver", "are the properties right?", dark=True)
box(860, 1172, 330, 92, "Discriminator, optional", "does it look like a foam?", VIOLET, dashed=True)
arrow((666, 1128), (760, 1128), (760, 1086), (856, 1086), color=VIOLET), arrow((760, 1128), (760, 1204), (856, 1204), color=VIOLET, dashed=True)
image(562, 1194, 80, picture(X[0], tiles=1, up=4)), arrow((642, 1240), (856, 1240), color=VIOLET, dashed=True), text(666, 1262, "foams as examples", 21)
box(1300, 1086, 250, 108, "Training loss", "property error\n+ optional shape score", VIOLET)
arrow((1190, 1086), (1244, 1086), (1244, 1122), (1296, 1122), color=VIOLET), arrow((1190, 1218), (1244, 1218), (1244, 1160), (1296, 1160), color=VIOLET, dashed=True)
arrow((1425, 1194), (1425, 1286), (361, 1286), (361, 1186), color=VIOLET), text(1412, 1262, "updates the weights", 21, ha="right")
text(1596, 1048, "Two versions are trained:", 22, INK, va="top")
text(1596, 1080, "with discriminator, closer\nto foam shapes, or without,\nby the property error only.", 22, va="top")
text(1596, 1186, "The discriminator is never\nused during the design.", 22, INK, va="top")
arrow((464, 1074), (464, 976), (1075, 976), (1075, 666), color=VIOLET, dashed=False, z=2.5)
text(1090, 900, "trained weights,\nfixed during\nthe design", 21, VIOLET)
save(f, "architecture")
