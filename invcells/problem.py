"""Requests and the design problem that connects them with the solvers."""
import torch
from .solvers import DEVICE
from .conditions import CONDITIONS, lookup


class Request:
    """Requested values for B designs: a name maps to a number (equal), or to a pair (low, high) with None for an open end.

    Request(k11=0.4, vf=(None, 0.35), C11=(0.2, None))
    """

    def __init__(self, spec=None, device=DEVICE, **kw):
        spec = {**(spec or {}), **kw}
        unknown = [n for n in spec if n not in lookup()]
        if unknown or not spec:
            raise ValueError(f"unknown or missing property {unknown}; available: {', '.join(lookup())}")
        self.names, lo, hi = list(spec), [], []
        for v in spec.values():
            a, b = v if isinstance(v, tuple) else (v, v)
            if a is None and b is None:
                raise ValueError("a range needs at least one end")
            lo.append(torch.as_tensor(float("-inf") if a is None else a, dtype=torch.float32))
            hi.append(torch.as_tensor(float("inf") if b is None else b, dtype=torch.float32))
        n = max(t.numel() for t in lo + hi)
        self.lo, self.hi = (torch.stack([t.to(device).reshape(-1).expand(n) for t in q], 1) for q in (lo, hi))

    @property
    def active(self):
        return torch.isfinite(self.lo) | torch.isfinite(self.hi)

    @classmethod
    def equal(cls, values, names):
        return cls({n: values[:, i] for i, n in enumerate(names)}, device=values.device)

    def __len__(self):
        return len(self.lo)

    def __getitem__(self, i):
        r = object.__new__(Request)
        r.names, r.lo, r.hi = self.names, self.lo[i], self.hi[i]
        return r

    def repeat(self, k):
        return self[torch.arange(len(self), device=self.lo.device).repeat_interleave(k)]


class Problem:
    """Evaluates cells against a request. `calls` counts solver calls per design."""

    def __init__(self, names, device=DEVICE, dtype=torch.float32, tol=1e-3):
        table = lookup()
        self.names, self.device, self.dtype, self.calls = list(names), device, dtype, 0
        self.keys = [k for k, c in CONDITIONS.items() if any(table[n] is c for n in names)]
        self.conditions = [CONDITIONS[k](device, dtype, tol) for k in self.keys]
        every = [n for c in self.conditions for n in c.names]
        self.pick = [every.index(n) for n in self.names]
        stat = lambda a: torch.tensor([getattr(table[n], a)[table[n].names.index(n)] for n in self.names], device=device,
                                      dtype=dtype)
        self.mean, self.scale = stat("mean"), stat("std")

    def __call__(self, rho):
        self.calls += 1
        return torch.cat([c(rho) for c in self.conditions], 1)[:, self.pick]

    def residual(self, p, request):
        """Distance to the requested value or range, in library standard deviations."""
        if request.names != self.names:
            raise ValueError("request and problem have different properties")
        return (p - torch.minimum(torch.maximum(p, request.lo), request.hi)) / self.scale

    def error(self, p, request):
        """Mean squared residual over the requested values. Open entries (no limit at either end) do not count."""
        return self.residual(p, request).square().sum(1) / request.active.sum(1).clamp_min(1)

    def sensitivity(self, rho, request, extra=None):
        """Values, error and pixel derivative of the error; extra(rho) is an optional penalty per design."""
        y = rho.detach().requires_grad_(True)
        with torch.enable_grad():
            p = self(y)
            e = self.error(p, request)
            f = (e + 1e-8).sqrt()
            g, = torch.autograd.grad((f if extra is None else f + extra(y)).sum(), y)
        return p.detach(), e.detach().sqrt(), g
