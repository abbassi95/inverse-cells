"""Fully convolutional networks with periodic padding, so one network serves single cells and graded fields."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(i, o, k=3, s=1):
    return nn.Conv2d(i, o, k, s, k // 2, padding_mode="circular")


class Block(nn.Module):
    def __init__(self, i, o, cd):
        super().__init__()
        self.a, self.b, self.f = conv(i, o), conv(o, o), nn.Conv2d(cd, 2 * o, 1)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, c):
        h = self.a(F.silu(x / (x.square().mean(1, keepdim=True) + 1e-4).sqrt()))
        g, b = self.f(c).chunk(2, 1)
        return self.skip(x) + self.b(F.silu(h * (1 + g) + b))


class UNet(nn.Module):
    """Input [B, ci, H, W] and condition map [B, cd, H, W]; the normalisation is local in space."""

    def __init__(self, ci, cd, co=1, w=(32, 64, 128, 192), emb=128):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(cd, emb, 1), nn.SiLU(), nn.Conv2d(emb, emb, 1), nn.SiLU())
        self.i = conv(ci, w[0])
        self.down = nn.ModuleList(Block(w[max(k - 1, 0)], w[k], emb) for k in range(len(w)))
        self.mid = nn.ModuleList(Block(w[-1], w[-1], emb) for _ in range(2))
        self.up = nn.ModuleList(Block(w[k] + w[max(k - 1, 0)] if k else 2 * w[0], w[max(k - 1, 0)], emb)
                                for k in reversed(range(len(w))))
        self.o = conv(w[0], co)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        self.w = w

    def forward(self, x, c):
        if c.dim() == 2:
            c = c[:, :, None, None].expand(-1, -1, *x.shape[-2:])
        h, cs, skips = self.i(x), [], []
        for k, b in enumerate(self.down):
            cs.append(self.c(c))
            skips.append(h)
            h = b(h, cs[-1])
            if k < len(self.down) - 1:
                h, c = F.avg_pool2d(h, 2), F.avg_pool2d(c, 2)
        for b in self.mid:
            h = b(h, cs[-1])
        for k, b in zip(reversed(range(len(self.down))), self.up):
            if k < len(self.down) - 1:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = b(torch.cat([h, skips[k]], 1), cs[k])
        return self.o(h)


class PatchD(nn.Module):
    """Discriminator with a receptive field of 22 pixels, about one foam cell. It judges local morphology only."""

    def __init__(self, w=64):
        super().__init__()
        self.n = nn.Sequential(conv(1, w, 4, 2), nn.LeakyReLU(.2), conv(w, 2 * w, 4, 2), nn.LeakyReLU(.2),
                               conv(2 * w, 4 * w, 3), nn.LeakyReLU(.2), nn.Conv2d(4 * w, 1, 1))

    def forward(self, x):
        return self.n(x)
