"""Warp-free surface measures for bucket-SAH costs."""
from collections.abc import Callable

import numpy as np

BoxMeasure = Callable[[np.ndarray, np.ndarray], float]
SahMeasure = Callable[[np.ndarray, np.ndarray], tuple[float, BoxMeasure]]


def _perimeter(lo: np.ndarray, hi: np.ndarray) -> float:
    e = np.maximum(hi - lo, 0.0)
    return float(2.0 * e.sum())


def _area(lo: np.ndarray, hi: np.ndarray) -> float:
    e = np.maximum(hi - lo, 0.0)
    return float(2.0 * (e[0] * e[1] + e[1] * e[2] + e[2] * e[0]))


def sah_measure2(lo: np.ndarray, hi: np.ndarray) -> tuple[float, BoxMeasure]:
    """Use perimeter for the parent and all children of a padded 2D box."""
    return _perimeter(lo, hi), _perimeter


def sah_measure3(lo: np.ndarray, hi: np.ndarray) -> tuple[float, BoxMeasure]:
    """Use area, or a length-based cost throughout a zero-area parent."""
    area = _area(lo, hi)
    if area <= 0.0:
        return sah_measure2(lo, hi)
    return area, _area
