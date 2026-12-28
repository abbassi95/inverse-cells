"""Design methods with one common interface: run(start, request, problem, calls, rules) returns a Result.

Every method spends exactly `calls` solver calls per design and returns the best cell it has solved. A start from the
library is itself a candidate, without a solver call, because its values are stored.
"""
import time
from dataclasses import dataclass, field
import torch
from .solvers import DEVICE
from .fields import blur, level, project
from .library import NAMES, Library
from .nets import UNet
from .structures import voronoi

__all__ = ["Library", "Optimiser", "Generator", "Result", "design", "foams"]


@dataclass
class Result:
    cells: torch.Tensor            # [B, n, n], binary
    values: torch.Tensor           # [B, d]
    error: torch.Tensor            # [B]
    calls: int
    history: list = field(default_factory=list)  # per call: cells, values, error
    seconds: float = 0.0

    def update(self, x, p, e, keep):
        better = (e < self.error)
        self.cells = torch.where(better[:, None, None], x, self.cells)
        self.values = torch.where(better[:, None], p, self.values)
        self.error = torch.minimum(e, self.error)
        self.calls += 1
        if keep:
            self.history.append((x.bool().cpu(), p.cpu(), e.cpu()))

    def then(self, other):
        """Joins two consecutive stages."""
        b = other.error < self.error
        return Result(torch.where(b[:, None, None], other.cells, self.cells), torch.where(b[:, None], other.values, self.values),
                      torch.minimum(self.error, other.error), self.calls + other.calls, self.history + other.history,
                      self.seconds + other.seconds)


def _empty(x, d):
    return Result(x.clone(), x.new_zeros(len(x), d), x.new_full((len(x),), 9e9), 0)


class Optimiser:
    """Adam on a smooth level field, with the solver acting on the thresholded cell (straight-through gradient).

    smooth: weight of a perimeter penalty. grey: the first half of the steps uses the unthresholded field, which pays off
    for long runs only.
    """

    def __init__(self, lr=0.2, smooth=0.0, grey=False):
        self.lr, self.smooth, self.grey = lr, smooth, grey

    def run(self, start, request, problem, calls, rules=None, keep=False):
        h = level(start).requires_grad_(True)
        opt, res = torch.optim.Adam([h], lr=self.lr, betas=(0.8, 0.95)), _empty(start, len(problem.names))
        penalty = (lambda y: self.smooth * _length(y)) if self.smooth else None
        for i in range(calls):
            f = i / max(calls - 1, 1)
            if self.grey and f < 0.5:
                y = torch.sigmoid(2 * 4**f * blur(h, 1.0))
            else:
                y = project(h, 2 * 4**f if self.grey else 6 + 2 * f, rules)
            p, e, g = problem.sensitivity(y, request, penalty)
            if self.grey and f < 0.5:
                res.calls += 1
                if keep:
                    res.history.append((y.detach().cpu(), p.cpu(), e.cpu()))
            else:
                res.update(y.detach().round(), p, e, keep)
            if i == calls - 1:
                break
            opt.param_groups[0]["lr"] = self.lr * (1 - 0.8 * f)
            opt.zero_grad()
            (y * g).sum().backward()
            opt.step()
        return res


def _length(y):
    s = lambda d: ((y - y.roll(1, d)).square() + 1e-4).sqrt().sum((1, 2))
    return (s(1) + s(2)) / y.shape[-1]


class Generator(torch.nn.Module):
    """Network that edits a cell in several passes. Before each pass the solver gives the remaining error and its
    pixel sensitivity. Values that the network was not trained with act through the sensitivity only."""

    BETA = 6.0

    def __init__(self, names=NAMES, scale=None, mean=None, masked=False):
        super().__init__()
        d = len(names)
        self.names, self.masked = list(names), masked
        self.net = UNet(2, (3 if masked else 2) * d)
        self.register_buffer("scale", torch.ones(d) if scale is None else scale[:d])
        self.register_buffer("mean", torch.zeros(d) if mean is None else mean[:d])

    @classmethod
    def load(cls, path, device=DEVICE):
        ck = torch.load(path, map_location=device)
        m = cls(ck.get("names", NAMES[:len(ck["g"]["scale"])]), masked=ck.get("masked", False))
        m.load_state_dict(ck["g"])
        return m.to(device).eval()

    def condition(self, p, request):
        """Network input from the request and the present values: request, remaining error (and which values are requested)."""
        B, d = len(p), len(self.names)
        c, r, m = p.new_zeros(B, d), p.new_zeros(B, d), p.new_zeros(B, d)
        act = request.active
        for i, n in enumerate(request.names):
            if n in self.names:
                j = self.names.index(n)
                t = torch.minimum(torch.maximum(p[:, i], request.lo[:, i]), request.hi[:, i])
                c[:, j] = torch.where(act[:, i], (t - self.mean[j]) / self.scale[j], 0)
                r[:, j], m[:, j] = (t - p[:, i]) / self.scale[j], act[:, i].float()
        return torch.cat([c, torch.asinh(10 * r)] + ([m] if self.masked else []), 1)

    @staticmethod
    def normalise(g):
        g = blur(g, 1.0)
        return g / (g.square().mean((1, 2), keepdim=True).sqrt() + 1e-6)

    def forward(self, h, p, g, request):
        return h + self.net(torch.stack([h, self.normalise(g).clamp(-5, 5)], 1), self.condition(p, request))[:, 0]

    @torch.no_grad()
    def run(self, start, request, problem, calls, rules=None, keep=False):
        h, res = level(start), _empty(start, len(problem.names))
        for i in range(calls):
            y = project(h, self.BETA, rules).round()
            p, e, g = problem.sensitivity(y, request)
            res.update(y, p, e, keep)
            if i < calls - 1:
                h = self.forward(h, p, g, request)
        return res


def foams(count, seed=0, device=DEVICE, n=64):
    g = torch.Generator(device).manual_seed(seed)
    return torch.cat([voronoi(min(1024, count - i), g, n) for i in range(0, count, 1024)])  # blocks limit the memory


def design(method, request, problem, calls=9, candidates=1, start="foam", library=None, rules=None, polish=0, seed=0,
           keep=False, batch=64, optimiser=None):
    """Several candidates for every request.

    start: "foam", "library" (closest cells, mutually different) or a tensor [B * candidates, n, n].
    polish: number of the calls that are used for gradient optimisation after a generator.
    Results are ordered by request, then by candidate.
    """
    request = request.repeat(candidates) if start == "foam" or torch.is_tensor(start) else request
    known = None
    if torch.is_tensor(start):
        x = start
    elif start == "foam":
        x = foams(len(request), seed, problem.device)
    else:
        x, known = library.starts(request, problem, candidates, tidy=rules is not None and rules.connected)
        request = request.repeat(candidates)
    sync = torch.cuda.synchronize if str(problem.device).startswith("cuda") else (lambda: None)
    parts = []
    for i in torch.arange(len(request), device=request.lo.device).split(batch):
        sync()
        t = time.perf_counter()
        r = method.run(x[i], request[i], problem, calls - polish, rules, keep)
        if polish:
            r = r.then((optimiser or Optimiser()).run(r.cells, request[i], problem, polish, rules, keep))
        if known is not None:  # the unchanged library cell is a candidate too; its values are stored
            e = problem.error(known[i], request[i]).sqrt()
            if rules is not None:
                e = e.masked_fill((rules(x[i]) != x[i]).any(2).any(1), 9e9)
            r = Result(x[i], known[i], e, 0).then(r)
        sync()
        r.seconds = time.perf_counter() - t
        parts.append(r)
    hist = [tuple(torch.cat(q) for q in zip(*h)) for h in zip(*(r.history for r in parts))]
    return Result(torch.cat([r.cells for r in parts]), torch.cat([r.values for r in parts]), torch.cat([r.error for r in parts]),
                  calls, hist, sum(r.seconds for r in parts))
