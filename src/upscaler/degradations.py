"""Synthetic LR degradations and the conditioning vector that describes them.

Pipeline (applied to an HR image, in this order):
    1. Gaussian blur   (sigma in HR pixels)
    2. bicubic downsample by `scale`
    3. Gaussian noise  (sigma on the 0-255 scale)
    4. JPEG compression (quality 100 == none)

The conditioning vector fed to the model is these three strengths normalised to [0, 1],
so an all-zero vector means "clean bicubic LR". Keep COND_DIM and the ranges below the
same at train and inference time.
"""

import io
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

# Ranges the model is trained over (they also define the normalisation of the cond vector)
MAX_BLUR_SIGMA = 3.0  # Gaussian blur sigma, in HR pixels
MAX_NOISE_SIGMA = 25.0  # Gaussian noise std on the 0-255 scale
MIN_JPEG_QUALITY = 30  # worst JPEG quality seen in training; 100 means "no JPEG"
COND_DIM = 3

_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


@dataclass
class Degradation:
    blur_sigma: float = 0.0
    noise_sigma: float = 0.0
    jpeg_quality: int = 100  # 100 == no compression

    def to_cond(self) -> np.ndarray:
        """Normalised conditioning vector, shape (COND_DIM,), float32 in [0, 1]."""
        return np.array(
            [
                min(self.blur_sigma / MAX_BLUR_SIGMA, 1.0),
                min(self.noise_sigma / MAX_NOISE_SIGMA, 1.0),
                min((100 - self.jpeg_quality) / (100 - MIN_JPEG_QUALITY), 1.0),
            ],
            dtype=np.float32,
        )


def sample_degradation(prob: float = 0.5, rng=random) -> Degradation:
    """Randomly pick a degradation. Each of blur / noise / JPEG is applied
    independently with probability `prob`, with a uniformly sampled strength.

    `rng` is anything with .random() / .uniform() / .randint() (the `random` module
    or a `random.Random` instance).
    """
    deg = Degradation()
    if rng.random() < prob:
        deg.blur_sigma = rng.uniform(0.2, MAX_BLUR_SIGMA)
    if rng.random() < prob:
        deg.noise_sigma = rng.uniform(1.0, MAX_NOISE_SIGMA)
    if rng.random() < prob:
        deg.jpeg_quality = rng.randint(MIN_JPEG_QUALITY, 95)
    return deg


def apply_degradation(
    hr: Image.Image, scale: int, deg: Degradation, np_rng=None
) -> Image.Image:
    """Turn an HR PIL image into an LR PIL image of size (W // scale, H // scale)."""
    if np_rng is None:
        np_rng = np.random.default_rng()

    hr = hr.convert("RGB")
    width, height = hr.size
    width, height = width - width % scale, height - height % scale
    if (width, height) != hr.size:
        hr = hr.crop((0, 0, width, height))

    img = hr
    if deg.blur_sigma > 0:
        img = img.filter(ImageFilter.GaussianBlur(deg.blur_sigma))
    lr = img.resize((width // scale, height // scale), _BICUBIC)

    if deg.noise_sigma > 0:
        arr = np.asarray(lr, dtype=np.float32)
        arr = arr + np_rng.normal(0.0, deg.noise_sigma, arr.shape).astype(np.float32)
        lr = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8))

    if deg.jpeg_quality < 100:
        buf = io.BytesIO()
        lr.save(buf, format="JPEG", quality=int(deg.jpeg_quality))
        buf.seek(0)
        lr = Image.open(buf).convert("RGB")

    return lr
