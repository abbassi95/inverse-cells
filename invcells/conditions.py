"""Physical conditions. Each one turns a batch of cells into a few numbers that can be requested.

To add a condition, subclass Condition, decorate it with @register and return differentiable values from __call__.
Nothing else has to change: the optimiser, the generator and the demo find it through CONDITIONS.
"""
import torch
from .solvers import DEVICE, Homogenizer, Stokes

CONDITIONS = {}


def register(cls):
    CONDITIONS[cls.key] = cls
    return cls


class Condition:
    key = ""       # name of the condition
    names = ()     # names of its values
    mean = ()      # mean and standard deviation over the library, used to compare errors of different quantities
    std = ()
    swap = None    # index of each value after the transpose x to y; None if the order does not change
    odd = ()       # values that change sign when the cell is mirrored
    solves = True  # False for purely geometric conditions

    def __init__(self, device=DEVICE, dtype=torch.float32, tol=1e-3):
        self.device, self.dtype = device, dtype

    def __call__(self, rho):  # [B, H, W] in [0, 1] to [B, len(names)]
        raise NotImplementedError


@register
class Conductivity(Condition):
    """Effective conductivity, relative to the solid. The pores have 2 % of its conductivity."""
    key, names = "conductivity", ("k11", "k22", "k12")
    mean, std = (0.263, 0.263, 0.0), (0.1821, 0.1821, 0.0633)
    swap, odd = (1, 0, 2), ("k12",)
    low = 0.02

    def __init__(self, device=DEVICE, dtype=torch.float32, tol=1e-3):
        super().__init__(device, dtype)
        self.solver = Homogenizer("conduction", tol=tol, device=device, dtype=dtype)

    def __call__(self, rho):
        k = self.solver(self.low + (1 - self.low) * rho)
        return torch.stack([k[:, 0, 0], k[:, 1, 1], k[:, 0, 1]], 1)


@register
class VolumeFraction(Condition):
    """Share of solid."""
    key, names, solves = "volume", ("vf",), False
    mean, std = (0.5,), (0.1733,)

    def __call__(self, rho):
        return rho.mean((1, 2))[:, None]


@register
class Stiffness(Condition):
    """Plane-stress stiffness relative to Young's modulus of the solid, Poisson's ratio 0.3."""
    key, names = "stiffness", ("C11", "C22", "C12", "C33", "C13", "C23")
    mean = (0.2041, 0.2041, 0.064, 0.0682, 0.0, 0.0)
    std = (0.1667, 0.1667, 0.0462, 0.051, 0.0405, 0.0405)
    swap, odd = (1, 0, 2, 3, 5, 4), ("C13", "C23")
    low = 0.02

    def __init__(self, device=DEVICE, dtype=torch.float32, tol=1e-3):
        super().__init__(device, dtype)
        self.solver = Homogenizer("elasticity", tol=tol, device=device, dtype=dtype)

    def __call__(self, rho):
        c = self.solver(self.low + (1 - self.low) * rho)
        return torch.stack([c[:, 0, 0], c[:, 1, 1], c[:, 0, 1], c[:, 2, 2], c[:, 0, 2], c[:, 1, 2]], 1)


@register
class Permeability(Condition):
    """Decimal logarithm of the permeability of the pores along x and y, in units of the squared cell length.

    The solid keeps a permeability of 1/drag = 5e-5. This keeps the solver fast and sets the lowest possible value, about -4.2.
    """
    key, names = "permeability", ("logK11", "logK22")
    mean, std = (-3.657, -3.657), (0.344, 0.344)
    swap = (1, 0)
    drag = 2e4

    def __init__(self, device=DEVICE, dtype=torch.float32, tol=1e-3):
        super().__init__(device, dtype)
        self.solver = Stokes(tol=tol, device=device, dtype=dtype)

    def __call__(self, rho):
        K = self.solver(self.drag * rho)
        return torch.stack([K[:, 0, 0], K[:, 1, 1]], 1).clamp_min(1e-7).log10()


def lookup():
    """Name of every value to its condition class."""
    return {n: c for c in CONDITIONS.values() for n in c.names}


def transform(values, names, op):
    """Values of the cell after a mirror along x (op & 2) and then a transpose (op & 1)."""
    table, out = lookup(), values.clone()
    if op & 2:
        for i, n in enumerate(names):
            if n in table[n].odd:
                out[..., i] *= -1
    if op & 1:
        src = []
        for i, n in enumerate(names):
            c = table[n]
            src.append(names.index(c.names[c.swap[c.names.index(n)]]) if c.swap else i)
        out = out[..., src]
    return out


def transform_cells(x, op):
    x = x.flip(-1) if op & 2 else x
    return x.transpose(-1, -2) if op & 1 else x
