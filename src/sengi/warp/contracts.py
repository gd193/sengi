"""Structural host contracts for statically specialized Warp operations.

These helpers preserve callable signatures while exposing Warp's runtime
Function markers to static checking. They return the actual Warp descriptors;
they never wrap a device callable.
"""
from dataclasses import dataclass
from functools import lru_cache
from inspect import get_annotations
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Generic, Literal, Mapping, ParamSpec, Protocol, TypeAlias, TypeVar, cast, get_args, overload, runtime_checkable
from weakref import WeakKeyDictionary

import jax
import numpy as np
import warp as wp
from warp.types import type_is_struct, type_size_in_bytes
from warp.types import types_equal  # pyright: ignore[reportUnknownVariableType]

from sengi.util.precision import Arithmetic, FP32
from sengi.util.headers import NativeHeaderProvider, NativeHeaders

P = ParamSpec("P")
R = TypeVar("R", covariant=True)
HostDataT = TypeVar("HostDataT")
DeviceDataT = TypeVar("DeviceDataT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
T_co = TypeVar("T_co", covariant=True)
StructT = TypeVar("StructT")
ElementT = TypeVar("ElementT")
ReferenceT = TypeVar("ReferenceT")

_struct_fields: WeakKeyDictionary[object, Mapping[str, Any]] = WeakKeyDictionary()

# Warp references describe argument passing, not a different Python value.
# Preserve the value's fields/signature for static checking while passing the
# actual reference descriptor to Warp's compiler at runtime.
if TYPE_CHECKING:
    WarpRef: TypeAlias = ReferenceT
else:
    WarpRef = wp.ref


class DeviceArray(Protocol[ElementT]):
    """Static view of a one-dimensional Warp array; runtime dtype stays explicit."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __getitem__(self, index: int) -> ElementT: ...
    def __setitem__(self, index: int, value: ElementT) -> None: ...


class DeviceArray2D(Protocol[ElementT]):
    """Static view of a two-dimensional Warp output buffer."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __getitem__(self, index: tuple[int, int]) -> ElementT: ...
    def __setitem__(self, index: tuple[int, int], value: ElementT) -> None: ...


class WarpFunction(Protocol[P, R]):
    """A genuine Warp Function with a statically known device signature."""

    @property
    def key(self) -> str: ...

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...


class WarpType(Protocol[T_co]):
    """Runtime Warp value/struct constructor, separate from its instance type."""

    def __call__(self, *args: Any, **kwargs: Any) -> T_co: ...


@overload
def warp_func(function: Callable[P, R], *, name: str | None = None,
              module: str | None = None, inline: bool | None = None) -> WarpFunction[P, R]: ...


@overload
def warp_func(function: None = None, *, name: str | None = None,
              module: str | None = None, inline: bool | None = None) -> Callable[[Callable[P, R]], WarpFunction[P, R]]: ...


def warp_func(function: Callable[P, R] | None = None, *, name: str | None = None,
              module: str | None = None, inline: bool | None = None
              ) -> WarpFunction[P, R] | Callable[[Callable[P, R]], WarpFunction[P, R]]:
    """Typed ``wp.func``, including ``@warp_func(module="unique")``.

    Only the host decorator is bridged. The returned device function is exactly
    the object created by Warp, with no extra callable on its execution path.
    """
    if function is None:
        def decorate(value: Callable[P, R]) -> WarpFunction[P, R]:
            return warp_func(value, name=name, module=module, inline=inline)
        return decorate
    if name is None and module is None and inline is None:
        return cast(WarpFunction[P, R], wp.func(function))
    return cast(WarpFunction[P, R], wp.func(name=name, module=module, inline=inline)(function))


def warp_struct(value_class: type[StructT]) -> type[StructT]:
    """Retain declared field types while returning Warp's actual descriptor.

    Sengi records the ordered field schema for host binding. Use this
    decorator for payload structs Sengi flattens into array arguments.
    The static class describes the constructed struct value. At runtime Warp
    replaces it with a Struct descriptor, not a Python type; do not use the
    result for Python inheritance or isinstance checks. This cast is confined
    to that constructor/annotation boundary and creates no runtime wrapper.
    """
    annotations = get_annotations(value_class, eval_str=True)
    value_class.__annotations__ = annotations
    fields = MappingProxyType(annotations.copy())
    struct_type = wp.struct(value_class)
    _struct_fields[struct_type] = fields
    return cast(type[StructT], struct_type)


def struct_fields(struct_type: object) -> Mapping[str, Any]:
    """Return the read-only, ordered schema recorded at struct declaration."""
    fields = _struct_fields.get(struct_type) if type_is_struct(struct_type) else None
    if fields is None:
        raise TypeError("expected a Warp struct declared with sengi.warp.contracts.warp_struct or make_struct")
    return fields


def validate_scalar_fields(struct_type: Any, role: str, **required: type) -> None:
    """Validate scalar declarations recorded by Sengi, or accept a plain Warp struct."""
    if not type_is_struct(struct_type):
        raise TypeError(f"{role} must be a Warp struct")
    fields = _struct_fields.get(struct_type)
    if fields is None:
        return
    for name, scalar in required.items():
        if name not in fields or not types_equal(fields[name], scalar):
            raise TypeError(f"{role} requires {name!r} with dtype {scalar.__name__}")


@lru_cache(maxsize=None)
def device_type_alignment(dtype: Any) -> int:
    """Return the natural alignment of a Warp element or struct."""
    layout = wp.struct(type("ElementAlignment", (), {
        "__annotations__": {"prefix": wp.uint8, "value": dtype},
    }))
    # A complete object's size is a multiple of its alignment, so the byte
    # before the value adds exactly one alignment unit to the struct size.
    return type_size_in_bytes(cast(Any, layout)) - type_size_in_bytes(dtype)


def as_warp_function(function: Callable[P, R]) -> WarpFunction[P, R]:
    """Recover a known signature after an upstream Warp decorator.

    A signature annotation on the input must supply the information lost by
    upstream typing. This checks Warp identity, not argument types at runtime.
    """
    if not isinstance(function, wp.Function):
        raise TypeError("expected a decorated Warp Function")
    return cast(WarpFunction[P, R], function)


def validate_warp_callbacks(*callbacks: Callable[..., object] | None) -> None:
    """Require each supplied device callback to be a decorated Warp function."""
    for callback in callbacks:
        if callback is not None:
            as_warp_function(callback)


@warp_struct
class Ray:
    origin: wp.vec3
    direction: wp.vec3
    inverse: wp.vec3
    fast: bool
    dominant_axis: int
    frame_origin: wp.vec3
    frame_direction: wp.vec3
    shear: wp.vec2


class PointPair(Protocol):
    """A device query matrix with two rows of point coordinates."""

    def __getitem__(self, index: tuple[int, int]) -> float: ...


BoxIntersect: TypeAlias = WarpFunction[[Ray, wp.vec3, wp.vec3, float, float], wp.vec2]
BoxMeasure: TypeAlias = Callable[[np.ndarray, np.ndarray], float]


SlabsT = TypeVar("SlabsT")


class RayBoxBinder(Protocol[R]):
    """Host visitor that specializes a query on its space's slab operations."""

    def direct(self, strategy: "DirectRayBox") -> R: ...
    def prepared(self, strategy: "PreparedRayBox[SlabsT]") -> R: ...


class RayBoxStrategy(NativeHeaderProvider, Protocol):
    """Geometry for bounding rays, selected before compiling a query."""

    @property
    def name(self) -> str: ...

    def bind(self, binder: RayBoxBinder[R]) -> R: ...


@dataclass(frozen=True)
class DirectRayBox:
    name: str
    intersect: BoxIntersect
    native: NativeHeaders | None = None

    def bind(self, binder: RayBoxBinder[R]) -> R:
        return binder.direct(self)


@dataclass(frozen=True)
class PreparedRayBox(Generic[SlabsT]):
    name: str
    slab_type: WarpType[SlabsT]
    prepare: WarpFunction[[Ray], SlabsT]
    needs_fallback: WarpFunction[[SlabsT], bool]
    intersect: WarpFunction[[Ray, SlabsT, wp.vec3, wp.vec3, float, float], wp.vec2]
    fallback: BoxIntersect
    native: NativeHeaders | None = None

    def bind(self, binder: RayBoxBinder[R]) -> R:
        return binder.prepared(self)


class SpaceSpec(NativeHeaderProvider, Protocol[PointT]):
    """Coordinate representation and geometry of a statically bound space."""

    @property
    def dimension(self) -> Literal[2, 3]: ...
    @property
    def point_type(self) -> WarpType[PointT]: ...
    @property
    def point_shape(self) -> tuple[int]: ...
    @property
    def point_pair_shape(self) -> tuple[Literal[2], int]: ...
    @property
    def point_pair_type(self) -> WarpType[PointPair]: ...
    @property
    def embed_point(self) -> WarpFunction[[PointT], wp.vec3]: ...
    @property
    def embed_direction(self) -> WarpFunction[[PointT], wp.vec3]:
        """Apply the linear part of the point embedding to a direction."""
        ...
    @property
    def project_point(self) -> WarpFunction[[wp.vec3], PointT]: ...
    @property
    def morton_bits(self) -> int: ...
    @property
    def morton_code(self) -> WarpFunction[[PointT, PointT, PointT], wp.uint64]: ...
    @property
    def point_pair_row(self) -> WarpFunction[[PointPair, int], PointT]: ...
    @property
    def prepare_ray(self) -> WarpFunction[[PointT, PointT], Ray]: ...
    @property
    def ray_box(self) -> RayBoxStrategy: ...
    @property
    def forward_ray_box(self) -> RayBoxStrategy: ...
    @property
    def valid_ray(self) -> WarpFunction[[PointT, PointT, float, float, int, int, bool, bool], bool]: ...
    @property
    def conservative_box_score(self) -> WarpFunction[[PointT, wp.vec3, wp.vec3], float]: ...
    @property
    def positive_x_ray_overlaps_box(self) -> WarpFunction[[PointT, wp.vec3, wp.vec3], bool]: ...
    def embed_points_np(self, points: np.ndarray) -> np.ndarray: ...
    def project_points_np(self, points: np.ndarray) -> np.ndarray:
        """Recover the space coordinates from host BVH coordinates."""
        ...
    def sah_measure_for(self, lower: np.ndarray, upper: np.ndarray) -> tuple[float, BoxMeasure]: ...


class DevicePrimitiveSpec(NativeHeaderProvider, Protocol[DeviceDataT, ItemT, PointT]):
    """Shared contract for built-in and external primitives; no registration."""

    @property
    def space(self) -> SpaceSpec[PointT]: ...
    @property
    def data_type(self) -> WarpType[DeviceDataT]: ...
    @property
    def item_type(self) -> WarpType[ItemT]: ...
    @property
    def load(self) -> WarpFunction[[DeviceDataT, int], ItemT]: ...
    @property
    def bounds_of_item(self) -> WarpFunction[[ItemT], tuple[wp.vec3, wp.vec3]]: ...


class PrimitiveSpec(DevicePrimitiveSpec[DeviceDataT, ItemT, PointT], Protocol[HostDataT, DeviceDataT, ItemT, PointT]):
    """A device primitive with host bounds and packing for BVH construction."""

    def bounds(self, data: HostDataT) -> tuple[np.ndarray, np.ndarray]: ...
    def pack(self, data: HostDataT, ids: np.ndarray | jax.Array) -> HostDataT: ...


ScoreQueryFamily = Literal["nearest", "knn", "radius"]


@dataclass(frozen=True)
class TraversalHints:
    """Scheduling defaults for a primitive or a bound metric and primitive."""

    grouped_leaves: bool = False
    cached_bounds_for: frozenset[ScoreQueryFamily] = frozenset(("nearest", "knn"))

    def __post_init__(self) -> None:
        grouped = cast(object, self.grouped_leaves)
        families = cast(object, self.cached_bounds_for)
        if not isinstance(grouped, bool):
            raise TypeError("TraversalHints.grouped_leaves must be a bool")
        if not isinstance(families, frozenset):
            raise TypeError("TraversalHints.cached_bounds_for must be a frozenset")
        if not families <= frozenset(get_args(ScoreQueryFamily)):
            raise ValueError("TraversalHints.cached_bounds_for must name score query families")


@runtime_checkable
class HasTraversalHints(Protocol):
    @property
    def traversal_hints(self) -> object: ...


def resolve_traversal_hints(primitive: object) -> TraversalHints:
    if not isinstance(primitive, HasTraversalHints):
        return TraversalHints()
    hints = primitive.traversal_hints
    if not isinstance(hints, TraversalHints):
        raise TypeError("traversal_hints must be a TraversalHints record")
    return hints


CapabilityT = TypeVar("CapabilityT")
ProviderT = TypeVar("ProviderT")


@dataclass(frozen=True)
class CapabilityFamily(Generic[CapabilityT]):
    """Factory for device callbacks specialized to the selected arithmetic."""

    build: Callable[[Arithmetic], CapabilityT]

    @lru_cache(maxsize=None)
    def specialize(self, arithmetic: Arithmetic) -> CapabilityT:
        return self.build(arithmetic)


@dataclass(frozen=True)
class Capability(Generic[ProviderT, CapabilityT]):
    """Runtime witness and record type for a declared primitive capability."""

    provider_type: type[ProviderT]
    read: Callable[[ProviderT], CapabilityT | CapabilityFamily[CapabilityT]]
    record_type: type[CapabilityT]
    specialized: bool = False


OtherProviderT = TypeVar("OtherProviderT")
OtherRecordT = TypeVar("OtherRecordT")


@overload
def resolve_capability(primitive: object, descriptor: Capability[ProviderT, CapabilityT],
                       explicit: CapabilityT | None = None, *, arithmetic: Arithmetic = FP32) -> CapabilityT: ...


@overload
def resolve_capability(primitive: object, descriptor: Capability[ProviderT, CapabilityT],
                       explicit: CapabilityT | OtherRecordT | None, *,
                       alternative: Capability[OtherProviderT, OtherRecordT], arithmetic: Arithmetic = FP32) -> CapabilityT | OtherRecordT: ...


def resolve_capability(primitive: object, descriptor: Capability[ProviderT, CapabilityT],
                       explicit: CapabilityT | OtherRecordT | None = None, *,
                       alternative: Capability[OtherProviderT, OtherRecordT] | None = None,
                       arithmetic: Arithmetic = FP32
                       ) -> CapabilityT | OtherRecordT:
    """Validate an explicit record or select the first declared capability."""
    expected = descriptor.record_type.__name__
    if alternative is not None:
        expected += f" or {alternative.record_type.__name__}"
    if explicit is not None:
        if isinstance(explicit, descriptor.record_type):
            return explicit
        if alternative is not None and isinstance(explicit, alternative.record_type):
            return explicit
        raise TypeError(f"expected a {expected} capability record")
    choices = (descriptor,) if alternative is None else (descriptor, alternative)
    for choice in choices:
        if not isinstance(primitive, choice.provider_type):
            continue
        record = choice.read(cast(Any, primitive))
        if choice.specialized:
            if not isinstance(record, CapabilityFamily):
                raise TypeError(f"primitive capability must specialize {choice.record_type.__name__}")
            record = cast(CapabilityFamily[CapabilityT | OtherRecordT], record).specialize(arithmetic)
        if not isinstance(record, choice.record_type):
            message = f"primitive capability must be a {choice.record_type.__name__} record"
            if alternative is not None:
                message += f" ({expected} supported)"
            raise TypeError(message)
        return record
    raise TypeError(f"primitive requires the {expected} capability")


def make_struct(name: str, fields: dict[str, Any]) -> WarpType[Any]:
    """Construct a device state type from a factory's resolved field schema."""
    return warp_struct(type(name, (), {
        "__module__": __name__, "__annotations__": fields,
    }))
