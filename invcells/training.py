"""Training of the feedback generator, with or without discriminator.

python -m invcells.training <library.npz> <out.pt> [--adv 0.02] [--general] [--steps 1500] [--seed 0]

Each training step designs a batch of cells in several passes. One solver call per pass gives both the loss gradient
and the next observation. --general draws random subsets and ranges of the properties and applies the connectivity rule,
so that one network serves all of these requests.
"""
import argparse
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from .fields import level, project
from .library import NAMES, Library
from .methods import Generator, foams
from .nets import PatchD
from .problem import Problem, Request
from .rules import Rules, loose


def draw(values, general):
    """Requests from library values. General: 40 % ask for everything, the rest for each value with probability one half,
    a quarter of these as a one-sided limit."""
    r = Request.equal(values, NAMES)
    if general:
        u = lambda: torch.rand_like(values)
        full = torch.rand(len(values), 1, device=values.device) < 0.4
        free, side = ~full & (u() < 0.5), ~full & (u() < 0.25)
        free[free.all(1), 0] = False
        up = u() < 0.5
        r.lo = torch.where(free | (side & up), -torch.inf, r.lo)
        r.hi = torch.where(free | (side & ~up), torch.inf, r.hi)
    return r


def main():
    a = argparse.ArgumentParser()
    a.add_argument("library"), a.add_argument("out"), a.add_argument("--general", action="store_true")
    a.add_argument("--passes", type=int, default=4), a.add_argument("--steps", type=int, default=1500)
    a.add_argument("--batch", type=int, default=32), a.add_argument("--lr", type=float, default=6e-4)
    a.add_argument("--adv", type=float, default=0.0), a.add_argument("--seed", type=int, default=0)
    a.add_argument("--minutes", type=float, default=90), a.add_argument("--device", default="cuda")
    a = a.parse_args()
    torch.manual_seed(a.seed)
    dev, rules = a.device, Rules() if a.general else None
    lib = Library.load(a.library, dev)
    H, HV = Problem(NAMES, dev, tol=1e-2), Problem(NAMES, dev)
    values = lib.values[:, [lib.names.index(n) for n in NAMES]]
    pool = values[256:][lib.tidy[256:]] if a.general else values[256:]
    val = Request.equal(values[:256][lib.tidy[:256]][:96] if a.general else values[:96], NAMES)
    src = torch.cat([foams(256, 7000 + i, dev).bool() for i in range(64)])
    G, ema = (Generator(NAMES, H.scale, H.mean, a.general).to(dev) for _ in range(2))
    ema.load_state_dict(G.state_dict())
    D = PatchD().to(dev)
    og = torch.optim.AdamW(G.net.parameters(), a.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    od = torch.optim.Adam(D.parameters(), 3e-4, betas=(0.5, 0.99))
    pick = lambda: src[torch.randint(len(src), (a.batch,), device=dev)].float()
    state, parts = Path(a.out).with_suffix(".resume"), dict(G=G, ema=ema, D=D, og=og, od=od)
    log, t0, first = [], time.time(), 0
    if state.exists():  # continue after an interruption
        ck = torch.load(state)
        for k, v in parts.items():
            v.load_state_dict(ck[k])
        log, first = ck["log"], ck["it"] + 1
        t0 = time.time() - 60 * log[-1]["min"]
        torch.manual_seed(a.seed + 1000 * first)
    for it in range(first, a.steps + 1):
        f = it / a.steps
        for q in og.param_groups:
            q["lr"] = a.lr * min(1, it / 100) * (1 if f < 0.4 else 0.02 + 0.98 * (1 - f) / 0.6)
        r = draw(pool[torch.randint(len(pool), (a.batch,), device=dev)], a.general)
        h, adv = level(pick()), a.adv > 0 and f > 0.15
        p, _, g = H.sensitivity(project(h, G.BETA, rules), r)
        og.zero_grad()
        for _ in range(a.passes):
            h = G(h.detach(), p, g, r)
            y = project(h, G.BETA, rules)
            p, e, g = H.sensitivity(y, r)
            loss = (y * g).sum() / a.batch + 1e-3 * F.relu(h.abs() - 3).mean()
            if adv:
                loss = loss + a.adv * F.softplus(-D(2 * y[:, None] - 1)).mean()
            (loss / a.passes).backward()
        gn = torch.nn.utils.clip_grad_norm_(G.net.parameters(), 1.0)
        og.step()
        if adv:
            real = (2 * pick()[:, None] - 1).requires_grad_(it % 8 == 0)
            d = D(real)
            ld = F.softplus(-d).mean() + F.softplus(D(2 * y[:, None].detach() - 1)).mean()
            if it % 8 == 0:
                gr, = torch.autograd.grad(d.mean((1, 2, 3)).sum(), real, create_graph=True)
                ld = ld + 0.4 * gr.square().sum((1, 2, 3)).mean()
            od.zero_grad()
            ld.backward()
            od.step()
        with torch.no_grad():
            for u, v in zip(ema.net.parameters(), G.net.parameters()):
                u.lerp_(v, 1 - min(0.998, (it + 1) / (it + 10)))
        if it % 200 == 0 or it == a.steps:
            q = ema.run(foams(len(val), 6999, dev), val, HV, 9, rules)
            log.append(dict(it=it, min=(time.time() - t0) / 60, train=e.mean().item(), gn=float(gn), v9=q.error.median().item(),
                            loose=loose(q.cells).mean().item()))
            print(" ".join(f"{k} {v:.4g}" for k, v in log[-1].items()), flush=True)
            tmp = state.with_suffix(".tmp")
            torch.save(dict(it=it, log=log, **{k: v.state_dict() for k, v in parts.items()}), tmp)
            tmp.replace(state)
            if it >= 800 and log[-1]["v9"] > 0.4 or log[-1]["min"] > a.minutes:
                print("STOP: no progress or time limit")
                break
    torch.save(dict(g=ema.state_dict(), args=vars(a), names=NAMES, masked=a.general, log=log), a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps(dict(args=vars(a), log=log)))
    state.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
