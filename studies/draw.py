"""Drawing of cells and fields. Edges are smoothed for display only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage
from invcells.solvers import DEVICE
from invcells.conditions import Conductivity, Permeability, Stiffness

INK, MUTED, STEEL, LINE = "#15242d", "#4f626d", (43, 63, 75), "#c9d3d8"
SHEET = "#f7f9fa"
COLOR = dict(library="#c9500f", foam="#007a62", generator="#1f6fd0", generator_disc="#6a4ce2", feedback="#1f6fd0", general="#1f6fd0", feedback_disc="#6a4ce2", general_disc="#6a4ce2")
plt.rcParams.update({"font.family": ["Bahnschrift", "Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": LINE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6ebee", "axes.axisbelow": True, "legend.frameon": False})
FLOW = matplotlib.colors.LinearSegmentedColormap.from_list("flow", ["#e2eef4", "#add4e8", "#68b0db", "#257dc4", "#0c4c91", "#062654"])

ENERGY = matplotlib.colormaps["inferno"]  # heat flux and strain energy


@torch.no_grad()
def field(x, kind, load=0, device=DEVICE):
    """Field of cells x [B, n, n], each scaled to its 99.5 % quantile."""
    x = x.float().to(device)
    if kind == "flux":
        m, s = 0.02 + 0.98 * x, Conductivity(device).solver
        f = (s.energy(m, torch.eye(2, device=device)[load]) * m).sqrt()
    elif kind == "strain":
        f = Stiffness(device).solver.energy(0.02 + 0.98 * x, torch.eye(3, device=device)[load])
    else:
        f = Permeability(device).solver.solve(Permeability.drag * x)[:, load].square().sum(1).sqrt()
    return (f / f.flatten(1).quantile(0.995, 1)[:, None, None]).clamp(0, 1).cpu().numpy()


def picture(cell, values=None, kind=None, tiles=2, up=6, solid=STEEL, back=(250, 252, 253)):
    """RGB image of a repeated cell; values are drawn in the solid, or in the pores for kind = "flow"."""
    a = np.pad(np.asarray(cell, float), 4, mode="wrap")
    a = 0.5 * a + 0.5 * ndimage.uniform_filter(a, 3)
    zoom = lambda f, o: ndimage.zoom(f, up, order=o, mode="grid-wrap", grid_mode=True)[4 * up:-4 * up, 4 * up:-4 * up]
    m = np.clip((zoom(a, 1) - 0.5) * 6 + 0.5, 0, 1)[..., None]
    A, B = np.array(solid, float), np.array(back, float)
    if values is not None:
        c = (FLOW if kind == "flow" else ENERGY)(np.clip(zoom(np.pad(values, 4, mode="wrap"), 1), 0, 1))[..., :3] * 255
        A, B = (A, c) if kind == "flow" else (c, B)
    im = (A * m + B * (1 - m)).round().astype(np.uint8)
    return np.tile(im, (tiles, tiles, 1))
