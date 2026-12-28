"""S4: databases of equal solver cost. python studies/s4_database.py build|train <seed>

random: every solver call labels a new random cell. The designed databases spend 4096 calls on random cells, then design cells for requests
drawn evenly over the property space; all intermediate cells are kept, since each of them has been solved.
"""
import sys
import time
import torch
import torch.nn.functional as F
from common import NAMES, Generator, Optimiser, Problem, Request, save
from invcells import design
from invcells.conditions import transform, transform_cells
from invcells.nets import conv
from invcells.structures import bank_cells, ellipses, struts

BUDGET, SEEDCELLS, CALLS = 32768, 4096, 8
H = Problem(NAMES)


def random_cells(n, seed):
    g, x, p = torch.Generator("cuda").manual_seed(seed), [], []
    with torch.no_grad():
        for _ in range(0, n, 256):
            x.append(bank_cells(256, g)), p.append(H(x[-1]))
    return torch.cat(x)[:n], torch.cat(p)[:n]


def spread_requests(p, n, seed):
    """Draws values with probability inverse to their local density, so that sparse regions are requested as often as dense ones."""
    z = p / H.scale
    r = torch.cat([torch.cdist(q, z).topk(9, 1, largest=False).values[:, -1] for q in z.split(1024)])
    w = r**4
    i = torch.multinomial(w, n, replacement=True, generator=torch.Generator("cuda").manual_seed(seed))
    return p[i]


def build(seed):
    methods = dict(random=None, optimisation=Optimiser(0.3), feedback=Generator.load("data/feedback_0.pt"),
                   feedback_disc=Generator.load("data/feedback_disc_0.pt"))
    x0, p0 = random_cells(BUDGET, 500 + seed)
    t = spread_requests(p0[:SEEDCELLS], (BUDGET - SEEDCELLS) // CALLS, seed)
    info = {}
    for k, m in methods.items():
        torch.cuda.synchronize()
        t0 = time.time()
        if m is None:
            x, p = random_cells(BUDGET, 500 + seed)
        else:
            q = design(m, Request.equal(t, NAMES), H, CALLS, seed=seed, keep=True, batch=256)
            x = torch.cat([x0[:SEEDCELLS].bool().cpu()] + [h[0] for h in q.history])
            p = torch.cat([p0[:SEEDCELLS].cpu()] + [h[1] for h in q.history])
        torch.cuda.synchronize()
        info[k] = dict(seconds=time.time() - t0, cells=len(x))
        torch.save(dict(x=x.bool().cpu(), p=p.cpu()), f"data/db_{k}_{seed}.pt")
        z = (p.cuda()[:, :4] - H.mean[:4]) / H.scale[:4]
        info[k]["bins"] = len(torch.unique((z * 2.5).floor().long(), dim=0))
        full = p.cuda() / H.scale
        for fam, v in tests().items():
            info[k]["gap_" + fam] = torch.cdist(v[1] / H.scale, full).min(1).values.median().item()
        print(k, info[k], flush=True)
    save(f"s4_build_{seed}", info)


def tests():
    out = {}
    with torch.no_grad():
        for k, f in dict(ellipses=ellipses, struts=struts, training_families=bank_cells).items():
            x = torch.cat([f(256, torch.Generator("cuda").manual_seed(91000 + i)) for i in range(4)])
            out[k] = x, torch.cat([H(q) for q in x.split(256)])
    return out


class Surrogate(torch.nn.Module):
    def __init__(self, w=48):
        super().__init__()
        c = [1, w, 2 * w, 4 * w, 4 * w]
        self.c = torch.nn.ModuleList(conv(c[i], c[i + 1]) for i in range(4))
        self.r = torch.nn.ModuleList(conv(c[i + 1], c[i + 1]) for i in range(4))
        self.n = torch.nn.ModuleList(torch.nn.GroupNorm(8, c[i + 1]) for i in range(4))
        self.o = torch.nn.Sequential(torch.nn.Linear(8 * w, 256), torch.nn.SiLU(), torch.nn.Linear(256, len(NAMES)))

    def forward(self, x):
        x = 2 * x[:, None] - 1
        for c, r, n in zip(self.c, self.r, self.n):
            x = c(x)
            x = F.avg_pool2d(x + r(F.silu(n(x))), 2)
        return self.o(torch.cat([x.mean((2, 3)), x.square().mean((2, 3)).add(1e-6).sqrt()], 1))


def fit(x, p, seed, steps=2500, batch=128):
    torch.manual_seed(seed)
    m = Surrogate().cuda()
    o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
    s = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, steps, pct_start=0.1)
    x, p = x.cuda(), p.cuda()
    for i in range(steps):
        j, op = torch.randint(len(x), (batch,), device="cuda"), int(torch.randint(4, (1,)))
        a, t = transform_cells(x[j].float(), op), transform(p[j], NAMES, op)
        with torch.autocast("cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=False):
            loss = F.smooth_l1_loss(m(a), (t - H.mean) / H.scale, beta=0.1)
        o.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o.step(), s.step()
    return m.eval()


def train(seed):
    T, out = tests(), {}
    db = {k: torch.load(f"data/db_{k}_{seed}.pt") for k in ("random", "optimisation", "feedback", "feedback_disc")}
    half = lambda k: dict(x=torch.cat([db["random"]["x"][:BUDGET // 2], db[k]["x"][SEEDCELLS:][-BUDGET // 2:]]),
                          p=torch.cat([db["random"]["p"][:BUDGET // 2], db[k]["p"][SEEDCELLS:][-BUDGET // 2:]]))
    db.update({f"half random, half {k}": half(k) for k in ("optimisation", "feedback", "feedback_disc")})
    for k, d in db.items():
        t0 = time.time()
        m = fit(d["x"], d["p"], seed)
        with torch.no_grad():
            out[k] = {f: ((m(x) * H.scale + H.mean - p) / H.scale).square().mean(1).sqrt().median().item() for f, (x, p) in T.items()}
        print(k, {f: round(v, 4) for f, v in out[k].items()}, f"{time.time() - t0:.0f}s", flush=True)
        save(f"s4_train_{seed}", out)


if __name__ == "__main__":
    dict(build=build, train=train)[sys.argv[1]](int(sys.argv[2]))
