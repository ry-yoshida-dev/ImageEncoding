import numpy as np
from PIL import Image


def random_images(*sizes: tuple[int, int]) -> list[Image.Image]:
    """
    Images of random pixels, by width and height.
    """
    generator: np.random.Generator = np.random.default_rng(0)
    return [Image.fromarray(generator.integers(0, 256, (height, width, 3), dtype=np.uint8)) for width, height in sizes]
