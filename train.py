"""Train one or more methods and save the generators."""
import argparse
from pathlib import Path

import torch

from gan.data import load_images
from gan.train import METHODS, train


def slug(name):
    return name.lower().replace(" + ", "_").replace("-", "_")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/faces")
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--images", type=int, default=128_000, help="real images shown to each discriminator")
    a = p.parse_args()
    data = load_images(a.data)
    print(f"{len(data)} unique images")
    Path("checkpoints").mkdir(exist_ok=True)
    for m in a.methods:
        gen = train(m, data, a.images, log=lambda s: print(s, flush=True))
        torch.save(gen.state_dict(), f"checkpoints/{slug(m)}.pt")
