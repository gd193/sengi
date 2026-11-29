"""Space type reaches primitive constructors and query calls."""
import jax
import numpy as np
import warp as wp

from sengi.bvh import IndexSpec
from sengi.bvh.device_tree import DeviceTree
from sengi.geometry.space import Space3
from sengi.primitives.points import Points
from sengi.primitives.points.types import PointsData2
from sengi.primitives.spec import Primitive
from sengi.queries import nearest
from tests.typing.warp_api.real_extension import (
    ExternalArrays, ExternalData, ExternalItem, ExternalPoints, external_bounds, external_load,
)


def wrong_geometry(tree: DeviceTree, geometry: PointsData2, point: wp.vec3) -> None:
    query = nearest.bind(IndexSpec(Points(2)))
    query.device(point, 1., tree, geometry)  # expect: reportArgumentType


from tests.typing.warp_api.extension import descriptor

external = ExternalPoints()
Primitive[ExternalArrays, ExternalData, ExternalItem, wp.vec3](  # expect: reportCallIssue
    data_type=external.data_type, item_type=ExternalItem, load=external.load, bounds_of_item=external.bounds_of_item,
    host_bounds=external.bounds, host_pack=external.pack, euclidean=descriptor.euclidean,
)
Primitive[ExternalArrays, ExternalData, ExternalItem, wp.vec2](
    space=Space3(),  # expect: reportArgumentType
    data_type=external.data_type, item_type=ExternalItem, load=external.load, bounds_of_item=external.bounds_of_item,
    host_bounds=external.bounds, host_pack=external.pack,
    euclidean=descriptor.euclidean,  # expect: reportArgumentType
)


class WithoutSpace:
    data_type = ExternalData
    item_type = ExternalItem
    load = external_load
    bounds_of_item = external_bounds
    def bounds(self, data: ExternalArrays) -> tuple[np.ndarray, np.ndarray]:
        return external.bounds(data)

    def pack(self, data: ExternalArrays, ids: np.ndarray | jax.Array) -> ExternalArrays:
        return external.pack(data, ids)


IndexSpec(WithoutSpace())  # expect: reportArgumentType


def bind_without_space(spec: IndexSpec[WithoutSpace]) -> None:  # expect: reportInvalidTypeArguments
    nearest.bind(spec)  # expect: reportArgumentType # expect: reportCallIssue
