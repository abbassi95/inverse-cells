"""Labelled library of cells: search by requested values, storage and calibration."""
import numpy as np
import torch
from .solvers import DEVICE
from .conditions import transform, transform_cells
from .problem import Problem
from .rules import distinct, loose
from .structures import bank_cells

NAMES = ["k11", "k22", "k12", "vf", "C11", "C22", "C12", "C33", "C13", "C23"]


class Library:
    def __init__(self, bits, values, names, tidy, size=64, device=DEVICE):
        self.bits, self.values, self.names, self.tidy = bits, values.to(device), list(names), tidy.to(device)
        self.size, self.device = size, device  # tidy: at most 1 % of the solid is loose

    @classmethod
    def build(cls, count, seed=1, names=NAMES, sampler=bank_cells, batch=256, device=DEVICE):
        g, H = torch.Generator(device).manual_seed(seed), Problem(names, device)
        bits, values, tidy = [], [], []
        with torch.no_grad():
            for _ in range(0, count, batch):
                x = sampler(batch, g)
                values.append(H(x).cpu()), bits.append(np.packbits(x.bool().cpu().numpy(), -1)), tidy.append(loose(x).cpu() <= 0.01)
        return cls(np.concatenate(bits)[:count], torch.cat(values)[:count], names, torch.cat(tidy)[:count], device=device)

    @classmethod
    def load(cls, path, device=DEVICE):
        d = np.load(path)
        return cls(d["bits"], torch.from_numpy(d["values"]), [str(n) for n in d["names"]], torch.from_numpy(d["tidy"]),
                   int(d["size"]), device)

    def save(self, path):
        np.savez(path, bits=self.bits, values=self.values.cpu().numpy(), names=self.names, tidy=self.tidy.cpu().numpy(),
                 size=self.size)

    def __len__(self):
        return len(self.values)

    def cells(self, index):
        b = np.unpackbits(self.bits[torch.as_tensor(index).cpu().numpy()], -1)[..., :self.size]
        return torch.from_numpy(b).float().to(self.device)

    def subset(self, count):
        return Library(self.bits[:count], self.values[:count], self.names, self.tidy[:count], self.size, self.device)

    def label(self, names, batch=256):
        """Adds values that the library does not have yet. This needs one solver call per cell."""
        new = [n for n in names if n not in self.names]
        if new:
            H = Problem(new, self.device)
            with torch.no_grad():
                v = torch.cat([H(self.cells(i)) for i in torch.arange(len(self)).split(batch)])
            self.values, self.names = torch.cat([self.values, v], 1), self.names + new
        return self

    def rank(self, request, problem, top, tidy=False):
        """The `top` closest entries for each request: library index and symmetry operation [B, top]."""
        known = [i for i, n in enumerate(request.names) if n in self.names]
        if not known:
            raise ValueError("the library has none of the requested values; call label() first")
        col = [self.names.index(request.names[i]) for i in known]
        act = request.active[:, known]
        cand = [(transform(self.values, self.names, op)[:, col]).float() for op in range(4)]
        scale, out = problem.scale[known].float(), []
        for b in range(len(request)):
            es, k = [], act[b].sum().clamp_min(1)
            for v in cand:
                c = torch.minimum(torch.maximum(v, request.lo[b, known]), request.hi[b, known])
                e = ((v - c) / scale).square().sum(1) / k
                es.append(e.masked_fill(~self.tidy, 9e9) if tidy else e)
            i = torch.stack(es, 1).flatten().topk(top, largest=False).indices
            out.append(torch.stack([i // 4, i % 4]))
        i, op = torch.stack(out, 1)
        return i, op

    def fetch(self, index, op):
        x = self.cells(index)
        for o in range(1, 4):
            m = op == o
            if m.any():
                x[m] = transform_cells(x[m], o)
        return x

    def starts(self, request, problem, count, tidy=False, different=0.15, pool=None):
        """[B * count, n, n] close cells for each request, mutually different if count > 1, and their known values
        [B * count, d] (None if the library lacks one of the requested values)."""
        pool = pool or max(32, 16 * count)
        i, op = self.rank(request, problem, 1 if count == 1 else pool, tidy)
        if count == 1:
            return self.fetch(i[:, 0], op[:, 0]), self.known(request.names, i[:, 0], op[:, 0])
        out, val = [], []
        for b in range(len(request)):
            x = self.fetch(i[b], op[b])
            keep = distinct(x, different, count)
            keep += [j for j in range(pool) if j not in keep][:count - len(keep)]
            out.append(x[keep]), val.append(self.known(request.names, i[b][keep], op[b][keep]))
        return torch.cat(out), None if val[0] is None else torch.cat(val)

    def known(self, names, index, op):
        if any(n not in self.names for n in names):
            return None
        v = torch.stack([transform(self.values[i][None], self.names, int(o))[0] for i, o in zip(index, op)])
        return v[:, [self.names.index(n) for n in names]].float()
