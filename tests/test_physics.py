"""Solvers against closed-form results, gradients against finite differences, geometry helpers."""
import math
import torch
from invcells import Problem, Request, Rules
from invcells.conditions import CONDITIONS, lookup, transform, transform_cells
from invcells.rules import distance, largest, loose
from invcells.solvers import Homogenizer, Stokes
from invcells.structures import bank_cells

DEV = "cuda" if torch.cuda.is_available() else "cpu"
D = dict(device=DEV, dtype=torch.float64)
G = lambda s=0: torch.Generator(DEV).manual_seed(s)
ALL = [n for n in lookup()]


def test_laminate():
    m = torch.ones(1, 32, 32, **D)
    m[:, :8] = 0.02  # layers stacked along y
    k = Homogenizer("conduction", tol=1e-8, **D)(m)[0]
    assert abs(k[0, 0] - (0.25 * 0.02 + 0.75)) < 1e-6 and abs(k[1, 1] - 1 / (0.25 / 0.02 + 0.75)) < 1e-6


def test_homogeneous_stiffness():
    c = Homogenizer("elasticity", **D)(torch.ones(1, 16, 16, **D))[0]
    ref = torch.tensor([[1, 0.3, 0], [0.3, 1, 0], [0, 0, 0.35]], **D) / 0.91
    assert (c - ref).abs().max() < 1e-9


def test_channel_flow():
    """Plane channel of half the cell height: h^3 / 12. The error falls with the resistance of the solid."""
    x = torch.zeros(1, 256, 256, **D)
    x[:, :128] = 1
    err = [abs(float(Stokes(tol=1e-6, **D)(a * x)[0, 0, 0]) * 12 / 0.5**3 - 1) for a in (2e4, 5e5)]
    assert err[1] < 0.03 and err[0] < 0.12


def test_cylinder_array():
    """Square array of cylinders, series of Drummond and Tahir (1984) for flow across the axes."""
    c, n = 0.1, 256
    g = (torch.arange(n, **D) + 0.5) / n - 0.5
    a = math.sqrt(c / math.pi)
    x = (g[None]**2 + g[:, None]**2 < a * a).to(g)[None]
    ref = a * a / (8 * c) * (-math.log(c) - 1.476 + 2 * c - 1.774 * c**2 + 4.076 * c**3)
    err = [abs(float(Stokes(tol=1e-6, maxit=2000, **D)(q * x)[0, 0, 0]) / ref - 1) for q in (2e4, 1e6)]
    assert err[1] < 0.03 and err[1] < err[0] < 0.1


def test_gradients():
    x = 0.2 + 0.6 * bank_cells(4, G()).double()
    d = torch.randn(x.shape, generator=G(1), **D)
    for key, cls in CONDITIONS.items():
        H = cls(device=DEV, dtype=torch.float64, tol=1e-9)
        w = torch.randn(len(cls.names), generator=G(2), **D)
        y = x.clone().requires_grad_(True)
        g, = torch.autograd.grad((H(y) @ w).sum(), y)
        fd = ((H(x + 1e-5 * d) - H(x - 1e-5 * d)) @ w).sum() / 2e-5
        assert abs((g * d).sum() - fd) < 1e-4 * abs(fd) + 1e-7, key


def test_symmetry():
    H = Problem(ALL, DEV, torch.float64, 1e-8)
    x = bank_cells(6, G(3)).double()
    for op in range(4):
        assert (H(transform_cells(x, op)) - transform(H(x), ALL, op)).abs().max() < 1e-4


def test_request():
    H, p = Problem(["k11", "vf"], DEV), torch.tensor([[0.4, 0.5]], device=DEV)
    assert H.error(p, Request(k11=0.4, vf=(None, 0.6), device=DEV)) == 0
    e = H.error(p, Request(k11=(0.5, None), vf=(None, 0.5), device=DEV))
    assert abs(float(e) - (0.1 / 0.1821)**2 / 2) < 1e-4
    r = Request(k11=torch.tensor([0.4, 0.5], device=DEV), vf=(None, 0.6), device=DEV)  # one value per design with a common limit
    assert len(r) == 2 and r.active.tolist() == [[True, True]] * 2


def test_rules():
    x = torch.zeros(3, 16, 16, device=DEV)
    x[0, :, 7:9], x[0, 3:5, 2:4] = 1, 1          # column and a loose block
    x[1, 0:2, 0:3], x[1, 14:, 0:3] = 1, 1        # one piece across the border
    x[2, 2:4, 2:4], x[2, 8:12, 8:12] = 1, 1
    y = largest(x)
    assert y.sum((1, 2)).tolist() == [32, 12, 16] and loose(y).abs().max() < 1e-6
    assert (Rules(True, True)(bank_cells(8, G())).sum((1, 2)) > 0).all()


def test_shift_distance():
    a = bank_cells(4, G(5))
    for b in (a, a.flip(1), a.transpose(1, 2), a.transpose(1, 2).flip(2)):
        d = distance(a, b.roll((5, 9), (1, 2)))
        assert d.diag().abs().max() < 1e-4 and d[0, 1] > 0.05
