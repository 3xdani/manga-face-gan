"""Training loops for DCGAN and WGAN-GP, with optional augmentation."""
import copy
import time

import torch
import torch.nn.functional as F

from .models import Discriminator, Generator

# name: (loss, augment)
METHODS = {
    "DCGAN": ("bce", False),
    "WGAN-GP": ("wgan", False),
    "DCGAN + DiffAugment": ("bce", True),
}


def diff_augment(x):
    """Random brightness, contrast, shift and cutout, applied to real and generated
    images alike (Zhao et al., 2020). It stops the discriminator from memorising
    a small dataset. All steps are differentiable."""
    n, _, h, w = x.shape
    x = x + torch.rand(n, 1, 1, 1) - 0.5
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * (torch.rand(n, 1, 1, 1) + 0.5) + mean
    s = h // 8
    dy, dx = torch.randint(-s, s + 1, (2, n, 1, 1))
    rows = (torch.arange(h).view(1, h, 1) + dy + 1).clamp(0, h + 1)
    cols = (torch.arange(w).view(1, 1, w) + dx + 1).clamp(0, w + 1)
    x = F.pad(x, (1, 1, 1, 1))[torch.arange(n).view(n, 1, 1), 0, rows, cols].unsqueeze(1)
    c = h // 2
    cy, cx = torch.randint(0, h + 1, (2, n, 1, 1))
    yy, xx = torch.arange(h).view(1, h, 1), torch.arange(w).view(1, 1, w)
    hole = ((yy - cy).abs() < c // 2) & ((xx - cx).abs() < c // 2)
    return x * (~hole).unsqueeze(1)


def gradient_penalty(disc, real, fake):
    eps = torch.rand(real.shape[0], 1, 1, 1)
    mix = (eps * real + (1 - eps) * fake).requires_grad_(True)
    grad, = torch.autograd.grad(disc(mix).sum(), mix, create_graph=True)
    return ((grad.flatten(1).norm(dim=1) - 1) ** 2).mean()


def train(method, data, images_shown=128_000, batch=32, lr=2e-4, ema=0.998, seed=0, log=print):
    """Train until the discriminator has seen `images_shown` real images.

    Every method gets the same number of real images. Returns the moving
    average of the generator weights, which gives more stable samples.
    """
    torch.manual_seed(seed)
    loss, augment = METHODS[method]
    aug = diff_augment if augment else lambda x: x
    gen = Generator()
    disc = Discriminator(norm="batch" if loss == "bce" else "group")
    avg = copy.deepcopy(gen).requires_grad_(False)
    betas = (0.5, 0.999) if loss == "bce" else (0.0, 0.9)
    g_opt = torch.optim.Adam(gen.parameters(), lr, betas)
    d_opt = torch.optim.Adam(disc.parameters(), lr, betas)
    d_per_g = 1 if loss == "bce" else 3
    steps, start = images_shown // batch, time.time()
    for step in range(1, steps + 1):
        real = data[torch.randint(len(data), (batch,))]
        real = torch.where(torch.rand(batch, 1, 1, 1) < 0.5, real.flip(3), real)
        with torch.no_grad():
            fake = gen(torch.randn(batch, gen.latent))
        r, f = disc(aug(real)), disc(aug(fake))
        if loss == "bce":
            d_loss = F.softplus(-r).mean() + F.softplus(f).mean()
        else:
            d_loss = f.mean() - r.mean() + 10 * gradient_penalty(disc, real, fake)
        d_opt.zero_grad()
        d_loss.backward()
        d_opt.step()

        if step % d_per_g == 0:
            out = disc(aug(gen(torch.randn(batch, gen.latent))))
            g_loss = F.softplus(-out).mean() if loss == "bce" else -out.mean()
            g_opt.zero_grad()
            g_loss.backward()
            g_opt.step()
            with torch.no_grad():
                for a, p in zip(avg.parameters(), gen.parameters()):
                    a.lerp_(p, 1 - ema)
                for a, b in zip(avg.buffers(), gen.buffers()):
                    a.copy_(b)
        if step % 500 == 0 or step == steps:
            log(f"{method} {step}/{steps} d={d_loss.item():.3f} g={g_loss.item():.3f} {time.time() - start:.0f}s")
    return avg.eval()


@torch.no_grad()
def sample(gen, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, gen.latent, generator=g)
    return torch.cat([gen(b) for b in z.split(64)])
