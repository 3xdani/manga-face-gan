"""Score the trained generators and draw a grid of samples."""
import argparse

import pandas as pd
import torch
from torchvision.utils import save_image

from gan.data import load_images
from gan.evaluate import fid_kid, nearest_distance
from gan.models import Generator
from gan.train import METHODS, sample
from train import slug

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/faces")
    real = load_images(p.parse_args().data)
    real = real[torch.randperm(len(real), generator=torch.Generator().manual_seed(0))]
    half = len(real) // 2
    rows = [{"method": "Real images (one half vs the other)", **fid_kid(real[:half], real[half:]),
             "nearest_distance": nearest_distance(real, real, exclude_self=True).median().item()}]
    for m in METHODS:
        gen = Generator()
        gen.load_state_dict(torch.load(f"checkpoints/{slug(m)}.pt"))
        fake = sample(gen.eval(), len(real))
        rows.append({"method": m, **fid_kid(fake, real),
                     "nearest_distance": nearest_distance(fake, real).median().item()})
        save_image(fake[:32], f"results/figures/{slug(m)}.png", nrow=8, normalize=True, value_range=(-1, 1))
    df = pd.DataFrame(rows).round({"fid": 1, "kid": 4, "nearest_distance": 1})
    df.to_csv("results/metrics.csv", index=False)
    print(df.to_string(index=False))
