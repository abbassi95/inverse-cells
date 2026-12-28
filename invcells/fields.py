"""Filters on periodic fields."""
import math
import torch


def blur(f, s):
    ky, kx = (torch.fft.fftfreq(m, device=f.device) for m in f.shape[-2:])
    return torch.fft.ifft2(torch.fft.fft2(f) * torch.exp(-2 * (math.pi * s)**2 * (kx[None]**2 + ky[:, None]**2))).real


def level(x):
    """Smooth level field of a binary cell, about -1 to 1."""
    return blur(2 * x.float() - 1, 1.0)


def binary(h):
    return (blur(h, 1.0) > 0).float()


def project(h, beta, rules=None):
    """The solver sees the binary cell, obeying the rules if given; gradients use the smooth projection."""
    h = blur(h, 1.0)
    soft = torch.sigmoid(beta * h)
    x = (h > 0).float()
    if rules is not None:
        x = rules(x.detach())
    return x.detach() + soft - soft.detach()
