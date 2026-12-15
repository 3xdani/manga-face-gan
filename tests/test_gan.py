"""Quick checks on random images; no dataset needed."""
import numpy as np
import pytest
import torch
from PIL import Image

from gan.data import load_images, to_uint8
from gan.evaluate import nearest_distance
from gan.models import Discriminator, Generator
from gan.train import METHODS, diff_augment, gradient_penalty, sample, train


def test_load_images_reads_jfif_and_drops_duplicates(tmp_path):
    rng = np.random.default_rng(0)
    a, b = (Image.fromarray(rng.integers(0, 255, (80, 90), dtype=np.uint8)) for _ in range(2))
    a.save(tmp_path / "a.png")
    a.save(tmp_path / "copy.png")
    b.save(tmp_path / "b.jfif", format="JPEG")
    x = load_images(tmp_path)
    assert x.shape == (2, 1, 64, 64) and x.min() >= -1 and x.max() <= 1


def test_to_uint8_covers_the_full_range():
    assert to_uint8(torch.tensor([-1.0, 0.0, 1.0])).tolist() == [0, 128, 255]


def test_shapes():
    x = Generator()(torch.randn(4, 100))
    assert x.shape == (4, 1, 64, 64)
    assert Discriminator()(x).shape == (4,)


def test_augmentation_keeps_shape_and_gradients():
    x = torch.rand(4, 1, 64, 64, requires_grad=True)
    y = diff_augment(x)
    y.sum().backward()
    assert y.shape == x.shape and x.grad.abs().sum() > 0


def test_gradient_penalty_of_unit_slope_is_zero():
    disc = lambda x: x.flatten(1).sum(1) / x[0].numel() ** 0.5
    assert gradient_penalty(disc, torch.rand(2, 1, 8, 8), torch.rand(2, 1, 8, 8)) < 1e-6


def test_copies_have_zero_distance():
    x = torch.rand(5, 1, 8, 8)
    assert nearest_distance(x.flip(3), x).max() < 1e-2


@pytest.mark.parametrize("method", METHODS)
def test_training_runs(method):
    gen = train(method, torch.rand(40, 1, 64, 64) * 2 - 1, images_shown=32 * 3, log=lambda s: None)
    assert torch.isfinite(sample(gen, 2)).all()
