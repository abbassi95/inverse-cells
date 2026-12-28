"""Batched differentiable solvers for periodic cells.

Homogenizer: heat conduction and plane-stress elasticity, one bilinear element per pixel.
Stokes: creeping flow through the pores, spectral, solid modelled as a medium of very low permeability.

All three use conjugate gradients with an FFT preconditioner. The returned tensors are energies at equilibrium, so
their derivative with respect to the material field needs no adjoint solve.
"""
import math
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _element(kind, nu=0.3):
    """Element matrix K0 (unit material) and nodal loads X of the unit mean gradients for a unit square element."""
    g = 0.5 / 3**0.5
    corners = torch.tensor([[0., 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float64)  # (row, column) = (y, x)
    y, x = corners[:, 0], corners[:, 1]
    d = 1 if kind == "conduction" else 2
    K0 = torch.zeros(4 * d, 4 * d, dtype=torch.float64)
    D = torch.eye(2, dtype=torch.float64) if d == 1 else \
        torch.tensor([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]], dtype=torch.float64) / (1 - nu**2)
    o = torch.zeros(4, dtype=torch.float64)
    for py in (0.5 - g, 0.5 + g):
        for px in (0.5 - g, 0.5 + g):
            fx, fy = torch.where(x > 0, px, 1 - px), torch.where(y > 0, py, 1 - py)
            dx, dy = (2 * x - 1) * fy, (2 * y - 1) * fx
            # elasticity: first all ux, then all uy; strains xx, yy, 2xy
            B = torch.stack([dx, dy]) if d == 1 else \
                torch.stack([torch.cat([dx, o]), torch.cat([o, dy]), torch.cat([dy, dx])])
            K0 += 0.25 * B.T @ D @ B
    X = torch.stack([x, y]) if d == 1 else \
        torch.stack([torch.cat([x, o]), torch.cat([o, y]), torch.cat([y / 2, x / 2])])
    return K0, X


class Homogenizer:
    """Effective tensor [B, L, L] (L = 2 or 3) of a coefficient field m [B, H, W]."""

    def __init__(self, kind, tol=1e-3, maxit=300, device=DEVICE, dtype=torch.float32):
        self.K0, self.X = (t.to(device, dtype) for t in _element(kind))
        self.d, self.tol, self.maxit, self.pre, self.iterations = (1 if kind == "conduction" else 2), tol, maxit, {}, 0

    def gather(self, u):  # [B, L, d, H, W] to [B, L, 4d, H, W]
        r = torch.roll
        return torch.stack([u, r(u, -1, -1), r(u, -1, -2), r(u, (-1, -1), (-2, -1))], 3).flatten(2, 3)

    def scatter(self, f):
        f = f.unflatten(2, (self.d, 4))
        r = torch.roll
        return f[:, :, :, 0] + r(f[:, :, :, 1], 1, -1) + r(f[:, :, :, 2], 1, -2) + r(f[:, :, :, 3], (1, 1), (-2, -1))

    def apply(self, m, u):
        return self.scatter(m[:, None, None] * torch.einsum("ij,bljyx->bliyx", self.K0, self.gather(u)))

    def precond(self, r):
        s = tuple(r.shape[-2:])
        if s not in self.pre:
            e = torch.zeros(1, self.d, self.d, *s, device=r.device, dtype=r.dtype)
            for i in range(self.d):
                e[0, i, i, 0, 0] = 1
            h = torch.fft.rfft2(self.apply(torch.ones(1, *s, device=r.device, dtype=r.dtype), e))[0].permute(2, 3, 1, 0)
            h[0, 0] = torch.eye(self.d, device=r.device)
            h = torch.linalg.inv(h.to(torch.complex128)).to(h.dtype)
            h[0, 0] = 0
            self.pre[s] = h
        return torch.fft.irfft2(torch.einsum("yxij,bljyx->bliyx", self.pre[s], torch.fft.rfft2(r)), s=s)

    @torch.no_grad()
    def solve(self, m):
        n = m.shape[-2:]
        load = self.X[None, :, :, None, None].expand(len(m), -1, -1, *n)
        b = -self.scatter(m[:, None, None] * torch.einsum("ij,bljyx->bliyx", self.K0, load))
        u, self.iterations = _cg(lambda p: self.apply(m, p), self.precond, b, self.tol, self.maxit)
        return u

    def __call__(self, m):
        v = self.gather(self.solve(m.detach())) + self.X[None, :, :, None, None]
        w = torch.einsum("ij,bljyx->bliyx", self.K0, v)
        return torch.einsum("byx,baiyx,bciyx->bac", m, v, w) / (m.shape[-1] * m.shape[-2])

    @torch.no_grad()
    def energy(self, m, load):
        """Energy density [B, H, W] for the mean gradient given by load [L]."""
        v = self.gather(self.solve(m)) + self.X[None, :, :, None, None]
        v = torch.einsum("l,bliyx->biyx", load.to(v), v)
        return m * torch.einsum("biyx,ij,bjyx->byx", v, self.K0, v)

    @torch.no_grad()
    def primary(self, m):
        """Nodal solution [B, L, d, H, W] without the linear part."""
        return self.solve(m)


def _cg(A, M, b, tol, maxit):
    dims = (2, 3, 4)
    u, r = torch.zeros_like(b), b
    z = M(r)
    dot = lambda p, q: (p * q.conj()).real.sum(dims, keepdim=True) if p.is_complex() else (p * q).sum(dims, keepdim=True)
    p, rz = z, dot(r, z)
    rz0 = rz.clamp_min(1e-20)
    for it in range(maxit):
        Ap = A(p)
        a = rz / dot(p, Ap).clamp_min(1e-20)
        u, r = u + a * p, r - a * Ap
        z = M(r)
        new = dot(r, z)
        if it % 5 == 4 and (new / rz0).max() < tol**2:
            break
        p, rz = z + new / rz.clamp_min(1e-20) * p, new
    return u, it + 1


class Stokes:
    """Permeability tensor [B, 2, 2] of the pore space, in units of the squared cell length.

    drag [B, H, W] is the local resistance (0 in the pores, large in the solid).
    """

    def __init__(self, tol=1e-3, maxit=400, device=DEVICE, dtype=torch.float32):
        self.tol, self.maxit, self.device, self.dtype, self.grid, self.iterations = tol, maxit, device, dtype, {}, 0

    def waves(self, s):
        if s not in self.grid:
            ky = 2 * math.pi * torch.fft.fftfreq(s[0], 1 / s[0], device=self.device, dtype=self.dtype)
            kx = 2 * math.pi * torch.fft.rfftfreq(s[1], 1 / s[1], device=self.device, dtype=self.dtype)
            k = torch.stack([kx[None].expand(s[0], -1), ky[:, None].expand(-1, len(kx))])
            k2 = k.square().sum(0)
            q = k.clone()  # the projection uses no Nyquist terms, so that real fields stay real
            q[0][:, -1], q[1][s[0] // 2] = 0, 0
            self.grid[s] = q, k2, q.square().sum(0).clamp_min(1e-9)
        return self.grid[s]

    @torch.no_grad()
    def solve(self, drag):
        """Velocity [B, 2, 2, H, W]: load direction, component."""
        s = tuple(drag.shape[-2:])
        k, k2, q2 = self.waves(s)
        mean = drag.mean((1, 2))[:, None, None, None, None]

        def project(f):
            h = torch.fft.rfft2(f)
            return h - k * (k * h).sum(2, keepdim=True) / q2
        back = lambda h: torch.fft.irfft2(h, s=s)
        A = lambda u: back(project(drag[:, None, None] * u) + k2 * torch.fft.rfft2(u))
        M = lambda r: back(project(r) / (k2 + mean))
        b = torch.eye(2, device=drag.device, dtype=drag.dtype)[None, :, :, None, None].expand(len(drag), 2, 2, *s).clone()
        u, self.iterations = _cg(A, M, b, self.tol, self.maxit)
        return u

    def __call__(self, drag):
        u = self.solve(drag.detach())
        K = u.mean((3, 4))
        K = (K + K.transpose(1, 2)) / 2
        # K is an extremal energy: dK_ab = - mean(d drag * u_a . u_b); the added term is zero in value
        return K - torch.einsum("byx,baiyx,bciyx->bac", drag - drag.detach(), u, u) / drag[0].numel()
