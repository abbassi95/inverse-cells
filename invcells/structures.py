"""Structure families: periodic binary cells with random shape and volume fraction."""
import math
import torch
import torch.nn.functional as F
from .fields import blur


def u(b, lo, hi, g):
    return lo + (hi - lo) * torch.rand(b, 1, 1, generator=g, device=g.device)


def threshold(f, vf):
    """Binary field with volume fraction vf [B, 1, 1]: the pixels with the largest values are solid."""
    r = f.flatten(1).argsort(1).argsort(1).view_as(f).float() / f[0].numel()
    return (r >= 1 - vf).float()


def coords(b, n, g):
    c = (torch.arange(n, device=g.device) + 0.5) / n
    return c[None, None].expand(b, n, n), c[None, :, None].expand(b, n, n)


def voronoi(b, g, n=64, stretch=1.0, cells=(10, 24), vf=(0.2, 0.8)):
    """Closed-cell foam, walls solid. Seeds are spread by a few Lloyd steps in the stretched metric."""
    m = cells[1]
    p = torch.rand(b, m, 2, generator=g, device=g.device)
    count = torch.randint(cells[0], m + 1, (b, 1), generator=g, device=g.device)
    off = torch.arange(m, device=g.device)[None] >= count
    s, t = u(b, 1, stretch, g).sqrt(), u(b, 0, math.pi, g)
    x, y = coords(b, n, g)
    c, q = torch.cos(t)[..., None], torch.sin(t)[..., None]

    def dist():
        dx = x[..., None] - p[:, None, None, :, 0]
        dy = y[..., None] - p[:, None, None, :, 1]
        best = None
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                a, e = dx + i, dy + j
                d = ((c * a + q * e) / s[..., None])**2 + ((-q * a + c * e) * s[..., None])**2
                best = d if best is None else torch.minimum(best, d)
        return best.masked_fill(off[:, None, None], 9.0)
    for _ in range(3):
        w = F.one_hot(dist().argmin(-1), m).float().flatten(1, 2)
        for a, z in enumerate((x, y)):
            ph = 2 * math.pi * z.flatten(1)[:, :, None]
            mean = torch.atan2((w * ph.sin()).sum(1), (w * ph.cos()).sum(1)) / (2 * math.pi) % 1
            p[..., a] = torch.where(w.sum(1) > 0, mean, p[..., a])
    d = dist().sqrt().topk(2, -1, largest=False).values
    return threshold(blur(d[..., 0] - d[..., 1], 1.0), u(b, *vf, g))


def grf(b, g, n=64, stretch=4.0, vf=(0.2, 0.8)):
    """Thresholded Gaussian random field with an elliptical ring spectrum."""
    k = torch.fft.fftfreq(n, 1 / n, device=g.device)
    kx, ky = k[None, None].expand(b, n, n), k[None, :, None].expand(b, n, n)
    s, t, k0 = u(b, 1, stretch, g).sqrt(), u(b, 0, math.pi, g), u(b, 3, 6, g)
    r = (((torch.cos(t) * kx + torch.sin(t) * ky) * s)**2 + ((-torch.sin(t) * kx + torch.cos(t) * ky) / s)**2).sqrt()
    h = torch.fft.fft2(torch.randn(b, n, n, generator=g, device=g.device)) * torch.exp(-((r - k0) / 0.8)**2 / 2)
    return threshold(blur(torch.fft.ifft2(h).real, 1.0), u(b, *vf, g))


def ellipses(b, g, n=64):
    """Test family: aligned elliptical inclusions, solid or void, sizes and positions random."""
    x, y = coords(b, n, g)
    t, asp, f = u(b, 0, math.pi, g), u(b, 1, 4, g).sqrt(), torch.full((b, n, n), 9.0, device=g.device)
    for _ in range(12):
        px, py, r = u(b, 0, 1, g), u(b, 0, 1, g), u(b, 0.6, 1.4, g)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                dx, dy = x - px + i, y - py + j
                d = (((torch.cos(t) * dx + torch.sin(t) * dy) / asp)**2 +
                     ((-torch.sin(t) * dx + torch.cos(t) * dy) * asp)**2).sqrt() / r
                f = torch.minimum(f, d)
    vf = u(b, 0.25, 0.75, g)
    return torch.where(u(b, 0, 1, g) < 0.5, threshold(-f, vf), threshold(f, vf))


def struts(b, g, n=64):
    """Test family: periodic network of straight struts between random points of a jittered 3 x 3 grid."""
    x, y = coords(b, n, g)
    p = (torch.stack(torch.meshgrid(torch.arange(3.), torch.arange(3.), indexing="ij"), -1).to(g.device)[None] +
         0.5 + 0.7 * (torch.rand(b, 3, 3, 2, generator=g, device=g.device) - 0.5)) / 3
    f = torch.full((b, n, n), 9.0, device=g.device)
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        q = torch.roll(p, (-di, -dj), (1, 2))
        w = u(b, 0, 1, g) + 0.5 * torch.rand(b, 3, 3, generator=g, device=g.device)  # strut weight
        for i in range(3):
            for j in range(3):
                a, v = p[:, i, j], q[:, i, j] - p[:, i, j]
                v = v - v.round()
                dx, dy = x - a[:, 0, None, None], y - a[:, 1, None, None]
                for sx in (-1, 0, 1):
                    for sy in (-1, 0, 1):
                        ex, ey = dx + sx, dy + sy
                        vx, vy = v[:, 0, None, None], v[:, 1, None, None]
                        s = ((ex * vx + ey * vy) / (vx**2 + vy**2 + 1e-9)).clamp(0, 1)
                        f = torch.minimum(f, ((ex - s * vx)**2 + (ey - s * vy)**2).sqrt() * (0.6 + w[:, i, j, None, None]))
    return threshold(-f, u(b, 0.25, 0.75, g))


def bank_cells(b, g):
    a = voronoi(b // 2, g, stretch=6.0)
    return torch.cat([a, grf(b - b // 2, g, stretch=6.0)])
