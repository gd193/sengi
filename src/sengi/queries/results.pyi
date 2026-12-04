"""Typed selected-result policy contract."""
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar
from sengi.util.headers import NativeHeaders
from sengi.warp.contracts import WarpFunction, WarpType

QueryT = TypeVar("QueryT")
ItemT = TypeVar("ItemT")
PointT = TypeVar("PointT")
ResultT = TypeVar("ResultT")

@dataclass(frozen=True)
class ResultPolicy(Generic[QueryT, ItemT, PointT, ResultT]):
    result_type: WarpType[ResultT]
    build: WarpFunction[[QueryT, ItemT, int, PointT, float], ResultT]
    native: NativeHeaders | None = None

@dataclass(frozen=True)
class IdPoint:
    pass

@dataclass(frozen=True)
class ResolvedResultBuilder(Generic[QueryT, ItemT, PointT, ResultT]):
    result_type: WarpType[ResultT]
    build: (WarpFunction[[QueryT, ItemT, int, PointT, float], ResultT]
            | WarpFunction[[int, PointT], ResultT])
    consumes_item: bool
    native: NativeHeaders | None = None

PointCo = TypeVar("PointCo", covariant=True)
class IdPointResult(Protocol[PointCo]):
    @property
    def id(self) -> int: ...
    @property
    def point(self) -> PointCo: ...
