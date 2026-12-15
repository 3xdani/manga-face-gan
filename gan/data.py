"""Image loading: grayscale, square crop, scaled to [-1, 1], duplicates removed."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png"}
SIZE = 64


def load_images(folder, size=SIZE) -> torch.Tensor:
    """Return all unique images as a (N, 1, size, size) tensor."""
    seen, images = set(), []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        img = ImageOps.fit(Image.open(path).convert("L"), (size, size), Image.Resampling.LANCZOS)
        array = np.asarray(img)
        if array.tobytes() not in seen:
            seen.add(array.tobytes())
            images.append(array)
    if not images:
        raise FileNotFoundError(f"no images found in {folder}")
    return torch.from_numpy(np.stack(images)).float().unsqueeze(1) / 127.5 - 1


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """Map images from [-1, 1] back to 0-255, as image metrics expect."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
