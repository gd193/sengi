"""Core packing must preserve the preparation's declared host schema."""
from sengi.boundary.data import BoundaryPreparationOps, BoundaryCoreData
from sengi.bvh.device_tree import TreeData
from tests.typing.warp_api.query_extension import MetadataArrays, prepare_core
from tests.typing.warp_api.real_extension import ExternalArrays


def wrong_pack(core: BoundaryCoreData, data: ExternalArrays, tree: TreeData,
               geometry: ExternalArrays) -> MetadataArrays:
    return MetadataArrays(geometry.positions)


BoundaryPreparationOps[ExternalArrays, BoundaryCoreData](
    prepare=prepare_core, pack_core=wrong_pack)  # expect: reportArgumentType
