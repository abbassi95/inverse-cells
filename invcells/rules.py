"""Geometric rules. They are applied to the binary cell before it is solved, so every final design obeys them."""
import numpy as np
import torch
from scipy import ndimage


def _erode(x):
    r = torch.roll
    return torch.stack([x, r(x, 1, 1), r(x, -1, 1), r(x, 1, 2), r(x, -1, 2)]).amin(0)


def _dilate(x):
    return 1 - _erode(1 - x)


def largest(x):
    """Keeps the largest connected piece of solid, with periodic connection."""
    a = x.cpu().numpy() > 0.5
    # all cells are labelled in one call: no connection along the batch axis
    s = np.zeros((3, 3, 3), int)
    s[1] = ndimage.generate_binary_structure(2, 1)
    lab, n = ndimage.label(a, s)
    if n == 0:
        return x
    # union of labels across the two periodic borders
    pairs = np.concatenate([np.stack([lab[:, 0].ravel(), lab[:, -1].ravel()], 1),
                            np.stack([lab[:, :, 0].ravel(), lab[:, :, -1].ravel()], 1)])
    pairs = np.unique(pairs[(pairs > 0).all(1)], axis=0)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n + 1, n + 1))
    comp = connected_components(m, directed=False)[1][lab]
    comp[~a] = -1
    size = np.bincount(comp[a])
    owner = np.full(len(size), -1)
    owner[comp[a]] = np.nonzero(a)[0]
    keep = np.zeros(len(size), bool)
    order = np.lexsort((-size, owner))
    order = order[owner[order] >= 0]
    first = np.unique(owner[order], return_index=True)[1]
    keep[order[first]] = True
    out = np.zeros_like(a)
    out[a] = keep[comp[a]]
    return torch.from_numpy(out).to(x)


class Rules:
    """connected: only the largest piece of solid is kept. feature: opening and closing with a 3 x 3 cross, which
    removes walls and gaps narrower than 3 pixels where possible."""

    def __init__(self, connected=True, feature=False):
        self.connected, self.feature = connected, feature

    def __call__(self, x):
        if self.feature:
            x = _dilate(_erode(x))
            x = _erode(_dilate(x))
        return largest(x) if self.connected else x


def thin(x):
    """Share of pixels changed by opening (thin solid) or closing (thin gaps) with a 3 x 3 cross."""
    return ((x - _dilate(_erode(x))).abs() + (_erode(_dilate(x)) - x).abs()).mean((1, 2))


def loose(x):
    """Share of the solid outside the largest connected piece."""
    return 1 - largest(x).sum((1, 2)) / x.sum((1, 2)).clamp_min(1)


def enclosed(x):
    """Share of the pore space outside the largest connected pore."""
    return loose(1 - x)


def perimeter(x):
    """Interface length per area of the cell, in cell lengths (pixel edges)."""
    return ((x - x.roll(1, 1)).abs().sum((1, 2)) + (x - x.roll(1, 2)).abs().sum((1, 2))) / x.shape[-1]


def distance(a, b):
    """Share of differing pixels between cells a [N, n, n] and b [M, n, n] after the best shift, mirror or quarter turn: [N, M]."""
    fa, over = torch.fft.rfft2(a.float()), []
    for op in range(8):
        c = b.transpose(-1, -2) if op & 1 else b
        fb = torch.fft.rfft2(c.flip([d for d, bit in ((-1, 2), (-2, 4)) if op & bit]).float()).conj()
        over.append(torch.stack([torch.fft.irfft2(f[None] * fb, s=a.shape[-2:]).amax((1, 2)) for f in fa]))
    over = torch.stack(over).amax(0)
    return (a.sum((1, 2))[:, None] + b.sum((1, 2))[None] - 2 * over) / a[0].numel()


def distinct(x, minimum=0.15, count=None):
    """Indices of cells that differ pairwise by at least `minimum`, chosen greedily in the given order, at most `count`."""
    keep, near = [], np.full(len(x), np.inf)
    for i in range(len(x)):
        if near[i] >= minimum:
            keep.append(i)
            if len(keep) == count:
                break
            near = np.minimum(near, distance(x[i:i + 1], x)[0].cpu().numpy())
    return keep
