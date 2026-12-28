"""Animations from real designs. python studies/animate.py passes|sweep <method file without .pt>

passes: four designs for one request, from random foams, one frame per solver call.
sweep:  the requested conductivities move along a closed path inside the theoretical bounds. The generator designs the first cell,
        gradient optimisation changes the previous cell for every new request.
"""
import sys
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from draw import COLOR, INK, LINE, MUTED, field, picture
from invcells import Generator, Optimiser, Problem, Request, Rules, design
from invcells.methods import foams
from invcells.solvers import DEVICE
from invcells.structures import ellipses

what, name = sys.argv[1:3]
G, C = Generator.load(f"data/{name}.pt"), COLOR[name.rsplit("_", 1)[0]]


def shot(f):
    f.canvas.draw()
    im = Image.fromarray(np.asarray(f.canvas.buffer_rgba())[..., :3])
    plt.close(f)
    return im


def store(frames, times, path):
    pal = [q.quantize(160, dither=Image.Dither.NONE) for q in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=times, loop=0, optimize=True)
    print(path, len(frames), "frames", round(sum(times) / 1000, 1), "s")


if what == "passes":
    label = dict(k11="conduction x", k22="conduction y", C11="stiffness x", C22="stiffness y", vf="solid share")
    H, rules = Problem(list(label)), Rules()
    ref = rules(ellipses(64, torch.Generator(DEVICE).manual_seed(12)))  # a request that some cell fulfils: conduction x twice conduction y
    v = H(ref)
    i = ((v[:, 0] - 0.45).abs() + (v[:, 1] - 0.25).abs()).argmin()
    want = dict(zip(label, v[i].tolist()))
    print(want)
    r = Request(want)
    q = design(G, r, H, 13, 4, rules=rules, seed=5, keep=True)
    F = [field(h[0], "flux") for h in q.history]
    frames, times, n = [], [], len(q.history)
    for i in range(n):
        x, p, e = q.history[i]
        f = plt.figure(figsize=(12, 5.6), dpi=90, facecolor="#f7f9fa")
        f.text(0.03, 0.925, "Four structures designed for the same five properties", fontsize=19)
        f.text(0.03, 0.865, f"Start: random foams. Now: solver call {i + 1} of {n}. Colour: heat flux under a horizontal temperature gradient.",
               fontsize=12, color=MUTED)
        for k in range(4):
            a = f.add_axes([0.03 + 0.24 * k, 0.32, 0.22, 0.5])
            a.imshow(picture(x[k], F[i][k], up=4)), a.axis("off"), a.set_anchor("S")
            b = f.add_axes([0.105 + 0.24 * k, 0.07, 0.145, 0.21], facecolor="none")
            v = [p[k, r.names.index(m)].item() for m in want]
            y = np.arange(len(want))[::-1]
            b.barh(y, v, 0.55, color=C)
            b.plot([list(want.values())] * 2, [y - 0.42, y + 0.42], color=INK, lw=2.5)
            b.set_xlim(0, 0.9), b.set_yticks(y, [label[m] for m in want], fontsize=9.5), b.tick_params(length=0)
            b.set_xticks([]), b.grid(False), b.spines[["bottom", "left"]].set_visible(False)
        f.text(0.03, 0.02, "Bars: achieved. Black marks: requested.", fontsize=10, color=MUTED)
        frames.append(shot(f)), times.append(1300 if i == 0 else 3000 if i == n - 1 else 480)
    print("errors", q.error.tolist())
    store(frames, times, "figures/passes.gif")
else:
    C = "#c9500f"  # colour of the optimisation in all figures
    H, rules, N = Problem(["k11", "k22", "vf"]), Rules(), 90
    t = 2 * np.pi * np.arange(N) / N
    path = np.stack([0.25 + 0.07 * np.cos(t), 0.25 + 0.07 * np.sin(t), np.full(N, 0.5)], 1)
    x, got, cells, err = foams(1, 3), [], [], []
    for i in list(range(-12, 0)) + list(range(N)):  # a few requests before the first frame, so that the loop closes better
        r = Request.equal(torch.tensor(path[i % N][None], dtype=torch.float32, device=DEVICE), H.names)
        q = G.run(x, r, H, 9, rules).then(Optimiser(0.2).run(x, r, H, 1, rules)) if i == -12 else Optimiser(0.12).run(x, r, H, 8, rules)
        x = q.cells
        if i >= 0:
            got.append(q.values[0].cpu().numpy()), cells.append(x[0].cpu()), err.append(q.error.item())
    got, X = np.array(got), torch.stack(cells)
    F = field(X, "flux"), field(X, "flux", 1)
    print("median error", np.median(err), "max", max(err))
    frames = []
    for i in range(N):
        f = plt.figure(figsize=(12, 5.6), dpi=90, facecolor="#f7f9fa")
        f.text(0.03, 0.925, "The structure follows the requested heat conduction", fontsize=19)
        f.text(0.03, 0.865, "Solid share fixed at one half. Each frame changes the previous cell by gradient optimisation (8 solver calls).", fontsize=12, color=MUTED)
        for k, title in enumerate(("heat flux, gradient along x", "heat flux, gradient along y")):
            a = f.add_axes([0.03 + 0.32 * k, 0.03, 0.3, 0.75])
            a.imshow(picture(cells[i], F[k][i], up=5)), a.axis("off"), a.set_title(title, fontsize=11, color=MUTED)
        a = f.add_axes([0.735, 0.17, 0.245, 0.525])
        a.plot(path[:, 0], path[:, 1], color=LINE, lw=6, zorder=1)
        j = np.arange(max(0, i - 25), i + 1)
        a.plot(got[j, 0], got[j, 1], color=C, lw=2)
        a.plot(*path[i, :2], "o", mfc="none", mec=INK, mew=2, ms=15), a.plot(*got[i, :2], "o", color=C, ms=8, mec="w")
        a.set_xlim(0.14, 0.36), a.set_ylim(0.14, 0.36), a.set_xlabel("conductivity along x"), a.set_ylabel("conductivity along y")
        a.set_title("circle: requested, dot: achieved", fontsize=11, color=MUTED)
        frames.append(shot(f))
    store(frames, [110] * N, "figures/sweep.gif")
