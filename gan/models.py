"""DCGAN-style generator and discriminator for 64x64 grayscale images."""
import torch
import torch.nn as nn


def init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1, 0.02)
        nn.init.zeros_(m.bias)


class Generator(nn.Module):
    def __init__(self, latent=100, width=32):
        super().__init__()
        self.latent = latent
        w = width

        def up(i, o, stride=2, pad=1):
            return [nn.ConvTranspose2d(i, o, 4, stride, pad, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]

        self.net = nn.Sequential(*up(latent, 8 * w, 1, 0), *up(8 * w, 4 * w), *up(4 * w, 2 * w),
                                 *up(2 * w, w), nn.ConvTranspose2d(w, 1, 4, 2, 1), nn.Tanh())
        self.apply(init)

    def forward(self, z):
        return self.net(z.view(z.shape[0], -1, 1, 1))


class Discriminator(nn.Module):
    """One score per image. Group norm keeps samples independent, which the
    gradient penalty needs; plain DCGAN uses batch norm."""

    def __init__(self, width=32, norm="batch"):
        super().__init__()
        w = width

        def down(i, o):
            n = nn.BatchNorm2d(o) if norm == "batch" else nn.GroupNorm(1, o)
            return [nn.Conv2d(i, o, 4, 2, 1, bias=False), n, nn.LeakyReLU(0.2, True)]

        self.net = nn.Sequential(nn.Conv2d(1, w, 4, 2, 1), nn.LeakyReLU(0.2, True), *down(w, 2 * w),
                                 *down(2 * w, 4 * w), *down(4 * w, 8 * w), nn.Conv2d(8 * w, 1, 4))
        self.apply(init)

    def forward(self, x):
        return self.net(x).flatten()
