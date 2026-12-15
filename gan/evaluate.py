"""Image quality and memorisation checks."""
import torch
import torch_fidelity
from torch.utils.data import Dataset

from .data import to_uint8


class Images(Dataset):
    """RGB uint8 view of [-1, 1] grayscale images."""

    def __init__(self, x):
        self.x = to_uint8(x).expand(-1, 3, -1, -1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def fid_kid(generated, real):
    """Lower is better. KID is the more reliable of the two for small datasets."""
    m = torch_fidelity.calculate_metrics(
        input1=Images(generated), input2=Images(real), fid=True, kid=True, cuda=False,
        kid_subset_size=min(len(generated), len(real)) // 2, batch_size=32, verbose=False,
        save_cpu_ram=True)
    return {"fid": m["frechet_inception_distance"], "kid": m["kernel_inception_distance_mean"]}


def nearest_distance(x, reference, exclude_self=False):
    """Pixel distance from each image to its closest (or mirrored) reference image."""
    flat = lambda t: t.flatten(1)
    d = torch.cdist(flat(x), flat(reference))
    if exclude_self:
        d.fill_diagonal_(float("inf"))
    return torch.minimum(d.min(1).values, torch.cdist(flat(x), flat(reference.flip(3))).min(1).values)
