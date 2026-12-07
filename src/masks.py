from hashlib import sha256

import numpy as np


def make_mask(size, shape, coverage, seed, sample_id):
    """Return a Boolean mask where True represents a missing pixel."""
    if not 0 < coverage < 1:
        raise ValueError("Coverage must be between 0 and 1.")
    case_key = f"{seed}:{sample_id}:{shape}:{coverage}"
    case_seed = int.from_bytes(sha256(case_key.encode()).digest()[:8], "big")
    rng = np.random.default_rng(case_seed)
    if shape in ("center", "square"):
        side = round(size * np.sqrt(coverage))
        margin = size - side
        top = left = margin // 2
        if shape == "square":
            top, left = rng.integers(0, margin + 1, size=2)
        mask = np.zeros((size, size), dtype=bool)
        mask[top:top + side, left:left + side] = True
        return mask
    if shape != "irregular":
        raise ValueError(f"Unknown mask shape: {shape}")

    # Rank pixels by distance from a randomly distorted closed contour.
    coordinates = (np.arange(size) + 0.5) / size - 0.5
    x, y = np.meshgrid(coordinates, coordinates)
    dx, dy = rng.uniform(-0.08, 0.08, 2)
    stretch = rng.uniform(0.85, 1.15)
    x = (x - dx) / stretch
    y = (y - dy) * stretch
    theta = np.arctan2(y, x)
    phase = rng.uniform(0, 2 * np.pi, 2)
    contour = 1 + 0.22 * np.cos(3 * theta + phase[0]) + 0.12 * np.cos(5 * theta + phase[1])
    distance = np.hypot(x, y) / contour
    count = round(size * size * coverage)
    mask = np.zeros(size * size, dtype=bool)
    mask[np.argsort(distance, axis=None)[:count]] = True
    return mask.reshape(size, size)
