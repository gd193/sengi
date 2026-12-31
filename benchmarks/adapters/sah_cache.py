"""Persist validated Sengi mesh and point hierarchies between benchmark processes."""

import inspect
import os
from functools import cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from benchmarks.assets import ASSET_ROOT
from benchmarks.results import array_digest, atomic_file, digest, file_hash
from sengi import bvh
from sengi.bvh import bounds, device_tree, sah, tree

# Shared between worktrees when SENGI_SAH_CACHE is set.
CACHE_DIR = Path(os.environ.get("SENGI_SAH_CACHE") or ASSET_ROOT / "sah")
_TREE_FIELDS = ("node_lower", "node_upper", "node_left", "node_right",
                "node_leaf_offset", "node_leaf_count", "prim_ids")


@cache
def _builder_version(space):
    # The SAH tree is a function of the primitive bounds, the leaf size and the
    # code that turns them into nodes: bounds validation, the build entry point,
    # the space's point embedding and SAH measure, the binned builder and payload
    # validation. The cached node numbering is assigned while packing the built tree.
    modules = (sah, bounds, tree)
    sources = [Path(module.__file__) for module in modules] + list(sah.NATIVE_SOURCES)
    return digest([file_hash(path) for path in sources] + [
        inspect.getsource(device_tree.build_device_tree),
        inspect.getsource(device_tree.pack_built_tree),
        inspect.getsource(space.embed_points_np),
        space.sah_measure,
    ])


def cached_index(primitive, source, config):
    lower, upper = primitive.bounds(source)
    key = digest((
        "sah-bounds-v4", _builder_version(primitive.space), primitive.space.dimension,
        config.leaf_size_threshold,
        array_digest({"lower": np.asarray(lower), "upper": np.asarray(upper)}),
    ))
    path = CACHE_DIR / f"{key}.npz"
    try:
        with path.open("rb") as stream, NpzFile(stream, allow_pickle=False) as archive:
            nodes = {name: archive[name] for name in _TREE_FIELDS}
            if archive["checksum"].item() != digest((key, array_digest(nodes))):
                raise ValueError("SAH index checksum mismatch")
    except (FileNotFoundError, BadZipFile, EOFError, KeyError, ValueError):
        index = bvh.build(primitive, source, config=config, builder="sah")
        nodes = {name: np.asarray(getattr(index.data.tree, name)) for name in _TREE_FIELDS}
        checksum = digest((key, array_digest(nodes)))
        atomic_file(path, lambda stream: np.savez(stream, checksum=checksum, **nodes))
        return index, "miss"

    spec = bvh.IndexSpec(primitive)
    data = bvh.IndexData(*device_tree.pack_device_tree(spec, source, **nodes))
    return bvh.Index(spec, data), "hit"
