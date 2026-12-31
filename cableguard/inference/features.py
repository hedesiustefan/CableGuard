import numpy as np


def channel_mean(energy: np.ndarray) -> np.ndarray:
    return energy.mean(axis=-2)
