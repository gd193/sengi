"""Reject region callbacks for other primitives and swapped metadata."""
from sengi.util.precision import FP32
from sengi import bvh
from sengi.boundary.data import BoundaryData
import warp as wp
from sengi.bvh.device_tree import DeviceTree, TreeData
from sengi.primitives.points import Points3
from sengi.primitives.points.types import PointsData3
from sengi.queries.region import bind as bind_region
from sengi.primitives.triangles import Triangles3
from tests.typing.warp_api.real_extension import ExternalArrays, ExternalData
from tests.typing.warp_api.query_extension import ExternalMetadata
from tests.typing.warp_api.region_valid import external, classified


def invalid(tree: DeviceTree, points: PointsData3, data: ExternalData,
            host_tree: TreeData, host: ExternalArrays, metadata: ExternalMetadata, p: wp.vec3) -> None:
    wrong = Triangles3().region.specialize(FP32)
    assert wrong is not None
    bind_region(bvh.IndexSpec(Points3()), wrong)  # expect: reportArgumentType # expect: reportCallIssue
    external.device(p, p, tree, points)  # expect: reportArgumentType
    external.device(wp.vec2(), p, tree, data)  # expect: reportArgumentType
    classified.device(p, p, tree, data, points)  # expect: reportArgumentType
    classified(BoundaryData(bvh.IndexData(host_tree, host), metadata, None), 0.0, 0.0)  # expect: reportArgumentType
