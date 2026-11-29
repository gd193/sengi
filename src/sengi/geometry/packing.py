"""Host validation and packing for geometric arrays."""
from collections.abc import Callable, Iterable
from typing import Any, TypeVar, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.numpy import asarray  # pyright: ignore[reportUnknownVariableType]
from jax.typing import ArrayLike
from numpy.typing import NDArray

PayloadT = TypeVar("PayloadT")
ArrayPayloadT = TypeVar("ArrayPayloadT", bound=tuple[jax.Array, ...])


def validate_finite(arrays: Iterable[jax.Array | NDArray[np.float32]]) -> None:
    """Require finite float32 geometry after conversion or arithmetic."""
    if any(not np.isfinite(np.asarray(array)).all() for array in arrays):
        raise ValueError("primitive data must be finite float32")


def validate_arrays(
    arrays: tuple[ArrayLike, ...], dimension: int, count: int, name: str,
) -> tuple[jax.Array, ...]:
    """Convert and validate matching per-item arrays of coordinates."""
    if len(arrays) != count:
        raise ValueError(f"{name} expects {count} arrays")
    packed = tuple(asarray(array, jnp.float32) for array in arrays)
    if any(a.ndim != 2 or a.shape != packed[0].shape or a.shape[1] != dimension for a in packed):
        raise ValueError(f"primitive arrays must have matching shape (N, {dimension})")
    validate_finite(packed)
    return packed


def array_data(
    payload: Callable[..., PayloadT], dimension: int, count: int, name: str,
) -> Callable[..., PayloadT]:
    """Build a host constructor for a payload of per-item coordinates."""
    def prepare(*arrays: ArrayLike) -> PayloadT:
        return payload(*validate_arrays(arrays, dimension, count, name))

    return prepare


def indexed_items(
    vertices: ArrayLike, indices: ArrayLike, dimension: int, width: int,
) -> tuple[NDArray[np.float32], NDArray[np.integer[Any]]]:
    """Validate connectivity and gather float32 item vertices with shape (N, width, dimension)."""
    coordinates, connectivity = np.asarray(vertices, np.float32), np.asarray(indices)
    if coordinates.ndim != 2 or coordinates.shape[1:] != (dimension,):
        raise ValueError(f"vertices must have shape (V, {dimension})")
    if (connectivity.ndim != 2 or connectivity.shape[1:] != (width,)
            or not np.issubdtype(connectivity.dtype, np.integer)):
        raise ValueError(f"indices must contain integer tuples of length {width}")
    if connectivity.size and (np.any(connectivity < 0) or np.any(connectivity >= len(coordinates))):
        raise ValueError("primitive index outside vertices")
    return coordinates[connectivity], connectivity


def array_bounds(*coordinates: jax.Array) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Bound each item across its supplied coordinate arrays."""
    arrays = [np.asarray(array, np.float32) for array in coordinates]
    return np.minimum.reduce(arrays), np.maximum.reduce(arrays)


def array_pack(data: ArrayPayloadT, ids: NDArray[np.integer[Any]] | jax.Array) -> ArrayPayloadT:
    """Reorder a tuple payload whose fields are all per-item arrays."""
    payload = cast(Callable[..., ArrayPayloadT], type(data))
    return payload(*(array[ids] for array in data))
