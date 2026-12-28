"""Animations from real designs. python studies/animate.py design|opening|sweep [wide|portrait|gif ...]

design:  computes the designs of both animations and stores them in results/animations.npz (needs the generators, best on a CUDA GPU).
opening: four designs for one request, from random foams to the finished cells, then their heat flux and strain energy.
sweep:   the requested conductivities move along a closed path, gradient optimisation changes the previous cell for every new request.

wide is an MP4 with 1920 x 1080 pixels, portrait an MP4 with 1080 x 1350 pixels, gif the version for the README. Between two solver
calls the shapes are blended for a smooth picture. The numbers belong to solved cells only and are blended in the same way.
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patheffects import withStroke
from PIL import Image
from draw import COLOR, ENERGY, INK, LINE, MUTED, SHEET, field, picture

STORE, FPS = Path("results/animations.npz"), 25
SHOWN = dict(k11="Conduction, x", k22="Conduction, y", vf="Solid share", C11="Stiffness, x", C22="Stiffness, y")
VIOLET = COLOR["generator_disc"]
ease = lambda t: t * t * (3 - 2 * t)


def compute():
    from common import NAMES, requests
    from invcells import Generator, Optimiser, Problem, Request, Rules, design
    from invcells.methods import foams
    from invcells.rules import distance
    from invcells.solvers import DEVICE
    # request 20 of 24 from the strut family; of 16 designs, the best one and those that differ most from it and from each other
    rules, H = Rules(True, True), Problem(NAMES)
    t = requests(n=24, rules=rules)["struts"][20:21]
    q = design(Generator.load("data/feedback_disc_0.pt"), Request.equal(t, NAMES), H, 9, candidates=16, rules=rules, seed=3, keep=True)
    ok = (q.error <= 0.1).nonzero()[:, 0]
    d = distance(q.cells[ok], q.cells[ok]).cpu().numpy()
    s = [int(q.error[ok].argmin())]
    while len(s) < 4:
        s.append(int(d[s].min(0).argmax()))
    i = ok[s].cpu()
    least = min(d[a, b] for a in s for b in s if a != b)
    print(f"{len(ok)} of 16 designs have an error up to 0.10; errors of the four {q.error[i].tolist()}; they differ by at least {least:.2f}")
    X, V, E = (np.stack([h[k][i].numpy() for h in q.history]) for k in range(3))
    b = np.stack([E[:k + 1].argmin(0) for k in range(len(E))]), np.arange(4)  # best cell after each solver call
    out = dict(names=NAMES, request=t[0].cpu().numpy(), least=least, cells=X[b], values=V[b], error=E[b])
    H, rules, N = Problem(["k11", "k22", "vf"]), Rules(), 90
    a = 2 * np.pi * np.arange(N) / N
    path = np.stack([0.25 + 0.07 * np.cos(a), 0.25 + 0.07 * np.sin(a), np.full(N, 0.5)], 1)
    x, cells, got = foams(1, 3), [], []
    G = Generator.load("data/general_disc_0.pt")
    for i in list(range(-12, 0)) + list(range(N)):  # a few requests before the first frame, so that the loop closes better
        r = Request.equal(torch.tensor(path[i % N][None], dtype=torch.float32, device=DEVICE), H.names)
        q = G.run(x, r, H, 9, rules).then(Optimiser(0.2).run(x, r, H, 1, rules)) if i == -12 else Optimiser(0.12).run(x, r, H, 8, rules)
        x = q.cells
        if i >= 0:
            cells.append(x[0].cpu().numpy() > 0.5), got.append(q.values[0].cpu().numpy())
    np.savez_compressed(STORE, **out, sweep_path=path, sweep_cells=np.stack(cells), sweep_values=np.stack(got))


def box(f, x, y, w, h, **k):
    """Axes at pixel coordinates counted from the top left corner."""
    W, H = f.get_size_inches() * 100
    return f.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **k)


def write(f, x, y, s, size, **k):
    W, H = f.get_size_inches() * 100
    if k.pop("bold", False):  # the font has no bold cut in Matplotlib
        k["path_effects"] = [withStroke(linewidth=size / 28, foreground=k.get("color", INK))]
    return f.text(x / W, 1 - y / H, s, fontsize=size * 0.72, **{"va": "baseline", **k})  # size in pixels


def shot(f):
    f.canvas.draw()
    return np.asarray(f.canvas.buffer_rgba())[..., :3].copy()


def store(name, form, frames, width=1120):
    """frames: list of (image, number of video frames)."""
    if form == "gif":
        height = width * 9 // 16
        ims = [Image.fromarray(im).resize((width, height), Image.Resampling.LANCZOS) for im, _ in frames]
        strip = Image.new("RGB", (width, height * 4))
        for k in range(4):
            strip.paste(ims[round(len(ims) * (0.3, 0.72, 0.8, 0.88)[k])], (0, height * k))
        pal = strip.quantize(255)  # one palette for all frames avoids flicker
        ims = [i.quantize(palette=pal, dither=Image.Dither.NONE) for i in ims]
        ims[0].save(f"figures/{name}.gif", save_all=True, append_images=ims[1:], duration=[round(1000 * n / FPS) for _, n in frames], loop=0, optimize=False)
    else:
        import imageio_ffmpeg
        h, w = frames[0][0].shape[:2]
        path = f"figures/{name}.mp4" if form == "wide" else f"figures/{name}_{form}.mp4"
        v = imageio_ffmpeg.write_frames(path, (w, h), fps=FPS, codec="libx264", quality=None, macro_block_size=2,
                                        output_params=["-crf", "19", "-preset", "slow", "-movflags", "+faststart"])
        v.send(None)
        for im, n in frames:
            for _ in range(n):
                v.send(im.tobytes())
        v.close()
    print(name, form, len(frames), "different frames,", sum(n for _, n in frames) / FPS, "s", flush=True)


def opening(form):
    D, tall = np.load(STORE), form == "portrait"
    names, want = list(D["names"]), D["request"]
    col = [names.index(n) for n in SHOWN]
    X, V = D["cells"].astype(float), D["values"][..., col]
    E, last = D["error"], len(D["error"]) - 1
    F = {k: field(torch.tensor(D["cells"][-1]), k, 0) for k in ("flux", "strain")}
    f = plt.figure(figsize=(10.8, 13.5) if tall else (19.2, 10.8), dpi=100, facecolor=SHEET)
    if tall:
        write(f, 48, 82, "One request, four different designs", 56, bold=True)
        side, gx, gy, gap = 408, 48, 160, 22
        note = write(f, 48, 124, "", 28, color=MUTED)
        px, py, pw, ph = 48, 1072, 480, 48
        chart = box(f, 660, 1066, 372, 196)
        lx, ly = 912, 190
    else:
        write(f, 60, 92, "One request, four different designs", 66, bold=True)
        side, gx, gy, gap = 418, 545, 180, 24
        note = write(f, 60, 142, "", 32, color=MUTED)
        px, py, pw, ph = 60, 226, 400, 148
        chart = box(f, 1530, 236, 330, 380)
        lx, ly = 1450, 740
    # the four structures
    ims, tags = [], []
    for k in range(4):
        x, y = gx + k % 2 * (side + gap), gy + k // 2 * (side + gap)
        a = box(f, x, y, side, side)
        a.axis("off")
        ims.append(a.imshow(np.zeros((512, 512, 3)), interpolation="antialiased", aspect="auto"))
        tags.append(write(f, x + 14, y + side - 18, "", 28, color=INK, zorder=9, bbox=dict(facecolor=SHEET, edgecolor="none", boxstyle="square,pad=0.28")))
    # requested and achieved values
    rows = []
    if not tall:
        write(f, px, 212, "requested", 28, color=INK), write(f, px + pw, 212, "achieved", 28, color=VIOLET, ha="right")
    for j, (n, label) in enumerate(SHOWN.items()):
        w, top = want[col[j]], 0.7 if n == "vf" else 0.5
        y = py + j * ph
        if tall:
            write(f, px, y + 22, label, 26), write(f, px + 262, y + 22, f"{w:.2f}", 26, ha="right")
            a, num = box(f, px + 280, y, 200, 30), None
        else:
            write(f, px, y + 46, label, 32)
            write(f, px, y + 88, f"{w:.3f}", 32, bold=True)
            num = write(f, px + pw, y + 88, "", 32, color=VIOLET, ha="right", bold=True)
            a = box(f, px, y + 96, pw, 34)
        a.set_xlim(-0.012, top), a.set_ylim(-1, 1), a.axis("off")
        a.plot([0, top], [0, 0], color=LINE, lw=3, zorder=1, solid_capstyle="butt")
        a.plot([w, w], [-0.95, 0.95], color=INK, lw=5, zorder=2, solid_capstyle="butt")
        rows.append((a.plot([], [], "o", color=VIOLET, ms=13, alpha=0.62, mew=0, zorder=3)[0], num, top))
    if not tall:
        write(f, px, 1010, "five of the ten requested properties", 24, color=MUTED)
    else:
        write(f, px + 262, 1048, "requested", 24, ha="right"), write(f, px + 280, 1048, "achieved by A to D", 24, color=VIOLET)
    # convergence
    A, s = chart, (22 if not tall else 21) * 0.72
    A.set_yscale("log"), A.set_xlim(0.7, last + 1.4), A.set_ylim(0.02, 3)
    A.set_yticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"]), A.minorticks_off(), A.set_xticks([1, 3, 5, 7, 9])
    A.tick_params(labelsize=s * 1.15, length=0), A.set_facecolor(SHEET)
    A.axhline(0.1, color=INK, lw=2, ls=(0, (4, 3)))
    A.text(0.85, 0.09, "limit 0.1", fontsize=s * 1.15, va="top", color=INK)
    A.set_xlabel("solver calls per design", fontsize=s * 1.25)
    lines = [A.plot([], [], color=VIOLET, lw=3, alpha=0.8)[0] for _ in range(4)]
    heads = A.plot([], [], "o", color=VIOLET, ms=9, mec=SHEET, mew=1.5)[0]
    write(f, 660 if tall else 1450, 1048 if tall else 212, "Property error", 28 if tall else 32)
    # what the colours mean
    what = [write(f, lx, ly + d, "", z, color=c, linespacing=1.3, va="top") for d, z, c in ((0, 32 if not tall else 26, INK), (46, 26 if not tall else 22, MUTED))]
    bar = box(f, lx, ly + (176 if tall else 132), 130 if tall else 410, 22)
    bar.imshow(np.linspace(0, 1, 256)[None], cmap=ENERGY, aspect="auto"), bar.axis("off")
    ends = [write(f, lx + (0 if e == "low" else (130 if tall else 410)), ly + (224 if tall else 184), e, 24 if tall else 26, color=MUTED, ha=h) for e, h in (("low", "left"), ("high", "right"))]
    if not tall:
        write(f, 1450, 990, f"Any two of these designs differ in\nat least {100 * float(D['least']):.0f} % of their pixels.", 26, color=INK, linespacing=1.35, va="center")

    TEXT = dict(structure=("Structure", "dark: solid\nlight: pores"),
                flux=("Heat flux", "under a\nhorizontal\ntemperature\ngradient" if tall else "under a horizontal temperature\ngradient"),
                strain=("Strain energy", "under\nhorizontal\nstretching" if tall else "under horizontal stretching"))

    def frame(p, kind="structure", old=None, u=1.0):
        """p: position between the solver calls, from 0 to last. u: share of `kind` in the fade from `old`."""
        i, w = int(p), ease(p - int(p))
        x = (1 - w) * X[i] + w * X[min(i + 1, last)]
        v = (1 - w) * V[i] + w * V[min(i + 1, last)]
        for k in range(4):
            draw = lambda q: picture(x[k], None if q == "structure" else F[q][k], up=4)
            im = draw(kind).astype(float)
            ims[k].set_data((im if u >= 1 else u * im + (1 - u) * draw(old)).round().astype(np.uint8))
            e = np.interp(p, range(last + 1), E[:, k])
            tags[k].set_text(f"{'ABCD'[k]}   error {e:.2f}")
            t = np.linspace(0, p, 60)
            lines[k].set_data(t + 1, np.exp(np.interp(t, range(last + 1), np.log(E[:, k]))))
        heads.set_data([p + 1] * 4, [np.exp(np.interp(p, range(last + 1), np.log(E[:, k]))) for k in range(4)])
        for j, (dots, num, top) in enumerate(rows):
            dots.set_data(np.clip(v[:, j], 0, top), [0] * 4)
            if num:
                num.set_text(f"{v[:, j].min():.3f} to {v[:, j].max():.3f}")
        for m, s in zip(what, TEXT[kind if u > 0.5 else old]):
            m.set_text(s), m.set_alpha(1)
        for m in (bar, *ends):
            m.set_visible((kind if u > 0.5 else old) != "structure")
        lead = "Generator with discriminator. "
        note.set_text(lead + (f"Start: four random foams, solver call 1 of {last + 1}" if p < 0.5 else f"Best cells after solver call {int(round(p)) + 1} of {last + 1}"))
        return shot(f)

    step = 2 if form == "gif" else 1
    out = [(frame(0), 34)]
    for i in range(last):
        m = 14
        out += [(frame(i + (k + step) / m), step) for k in range(0, m, step)]
        out[-1] = (out[-1][0], step + 5)
    out[-1] = (out[-1][0], 25)
    old = "structure"
    for kind in ("flux", "strain", "structure"):
        out += [(frame(last, kind, old, (k + step) / 12), step) for k in range(0, 12, step)]
        out[-1] = (out[-1][0], 60 if kind != "structure" else 18)
        old = kind
    a, b = out[-1][0].astype(float), out[0][0]
    out += [((a + (b - a) * ease(k / 12)).round().astype(np.uint8), step) for k in range(step, 12, step)]
    plt.close(f)
    store("opening", form, out)


def sweep(form):
    D = np.load(STORE)
    X, got, path, N, C = D["sweep_cells"].astype(float), D["sweep_values"], D["sweep_path"], len(D["sweep_cells"]), COLOR["library"]
    F = [field(torch.tensor(D["sweep_cells"]), "flux", k) for k in (0, 1)]
    f = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=SHEET)
    write(f, 60, 92, "The structure follows the requested heat conduction", 62, bold=True)
    write(f, 60, 142, "Gradient optimisation adapts the previous cell with 8 solver calls per request. Solid share: one half.", 30, color=MUTED)
    ims = []
    for k, s in enumerate(("Heat flux, temperature gradient along x", "Heat flux, temperature gradient along y")):
        a = box(f, 60 + 650 * k, 250, 620, 620)
        a.axis("off"), ims.append(a.imshow(np.zeros((640, 640, 3)), interpolation="antialiased", aspect="auto"))
        write(f, 60 + 650 * k, 232, s, 30)
    bar = box(f, 60, 920, 1270, 22)
    bar.imshow(np.linspace(0, 1, 256)[None], cmap=ENERGY, aspect="auto"), bar.axis("off")
    write(f, 60, 976, "low heat flux", 26, color=MUTED), write(f, 1330, 976, "high heat flux", 26, color=MUTED, ha="right")
    a = box(f, 1460, 250, 400, 400)
    a.set_facecolor(SHEET), a.plot(*path[list(range(N)) + [0], :2].T, color=LINE, lw=9, zorder=1)
    trail, dot = a.plot([], [], color=C, lw=3)[0], a.plot([], [], "o", color=C, ms=14, zorder=4)[0]
    ring = a.plot([], [], "o", mfc="none", mec=INK, mew=3.5, ms=26, zorder=5)[0]
    a.set_xlim(0.15, 0.35), a.set_ylim(0.15, 0.35), a.set_xticks([0.2, 0.3]), a.set_yticks([0.2, 0.3]), a.tick_params(labelsize=19, length=0)
    a.set_xlabel("conduction along x", fontsize=21), a.set_ylabel("conduction along y", fontsize=21)
    write(f, 1390, 780, "requested", 30), write(f, 1860, 780, "achieved", 30, color=C, ha="right")
    text = [[write(f, 1390, 836 + 52 * j, "", 34, bold=True), write(f, 1860, 836 + 52 * j, "", 34, color=C, ha="right", bold=True)] for j in (0, 1)]
    for j, s in enumerate("xy"):
        write(f, 1625, 836 + 52 * j, "along " + s, 28, color=MUTED, ha="center")
    out, parts = [], 1 if form == "gif" else 3
    for i in range(N):
        for q in range(parts):
            u, n = q / parts, (i + 1) % N
            mix = lambda v: (1 - u) * v[i] + u * v[n]
            for k in (0, 1):
                ims[k].set_data(picture(mix(X), mix(F[k]), up=5))
            j, g, w = np.arange(max(0, i - 25), i + 1), mix(got), mix(path)
            trail.set_data([*got[j, 0], g[0]], [*got[j, 1], g[1]]), dot.set_data([g[0]], [g[1]]), ring.set_data([w[0]], [w[1]])
            for k in (0, 1):
                text[k][0].set_text(f"{w[k]:.3f}"), text[k][1].set_text(f"{g[k]:.3f}")
            out.append((shot(f), 3 // parts))
    plt.close(f)
    store("sweep", form, out, 960)


if __name__ == "__main__":
    what, forms = sys.argv[1], sys.argv[2:] or ["wide", "gif"]
    if what == "design":
        compute()
    else:
        for form in forms:
            dict(opening=opening, sweep=sweep)[what](form)
