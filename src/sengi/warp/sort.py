"""Warp Morton keys, point bounds and stable radix-sort permutations."""

from dataclasses import dataclass
from functools import partial

import jax
import warp as wp

from sengi.jax.ffi import QueryOrder, flatten_vector_queries
from sengi.util import morton
from sengi.util.headers import resolve_native_headers
from sengi.warp.arrays import validate_device_array
from sengi.warp.launch import cache_query


# Eric Volkmann approved fast_math=True for the sort module on 2026-12-04.
_SORT_OPTIONS = {"fast_math": True}
wp.set_module_options(_SORT_OPTIONS)
_BOX_THREADS = 128
_MAX_SORT_COUNT = 2**30 - 1
# The FFI callback receives the actual execution device from JAX.
_PRELOAD = wp.JaxModulePreloadMode.NONE


@dataclass(frozen=True)
class _MortonKernels:
    bounds: wp.Kernel
    scale: wp.Kernel
    keys: wp.Kernel
    pairs: wp.Kernel
    build_options: wp.ModuleBuildOptions


@cache_query
def _bind_morton(space):
    Vec = space.point_type
    code = space.morton_code
    bits = space.morton_bits
    build = morton.native.merged(resolve_native_headers(space)).to_build_options()
    options = {**_SORT_OPTIONS, "extra_build_options": build}

    @wp.kernel(module="unique", module_options=_SORT_OPTIONS)
    def reduce_bounds(points: wp.array[Vec], lower: wp.array[Vec], upper: wp.array[Vec]):
        block, lane = wp.tid()
        i = wp.min(block * wp.block_dim() + lane, points.shape[0] - 1)
        point = points[i]
        tile = wp.tile(point, preserve_type=True)
        local_lower = wp.tile_extract(wp.tile_reduce(wp.min, tile), 0)
        local_upper = wp.tile_extract(wp.tile_reduce(wp.max, tile), 0)
        if lane == 0:
            wp.atomic_min(lower, 0, local_lower)
            wp.atomic_max(upper, 0, local_upper)

    @wp.func_native("return bvh::morton_scale(lower, upper, bits);")
    def coordinate_scale(lower: Vec, upper: Vec, bits: int) -> Vec: ...

    @wp.kernel(module="unique", module_options=options)
    def morton_scale(lower: wp.array[Vec], upper: wp.array[Vec], scale: wp.array[Vec]):
        scale[0] = coordinate_scale(lower[0], upper[0], wp.static(bits))

    # This is an uncapped launch with one thread per point. Read its linear
    # index directly to avoid the coordinate division in wp.tid().
    @wp.func_native("""
        #if defined(__CUDA_ARCH__)
        const auto block = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        return static_cast<wp::int32>(block * blockDim.x + threadIdx.x);
        #else
        return index;
        #endif
    """)
    def key_index(index: int) -> int: ...

    def encoder(with_indices):
        @wp.kernel(module="unique", module_options=options)
        def encode_morton_keys(points: wp.array[Vec], lower: wp.array[Vec], scale: wp.array[Vec],
                               keys: wp.array[wp.uint64], indices: wp.array[wp.int32]):
            index = key_index(wp.tid())
            keys[index] = code(points[index], lower[0], scale[0])
            if wp.static(with_indices):
                indices[index] = index

        return encode_morton_keys

    return _MortonKernels(reduce_bounds, morton_scale, encoder(False), encoder(True), build)


def _vector_array(array, name, dtype, *, size=None, device=None):
    validate_device_array(array, name, device=device)
    if array.ndim != 1 or array.dtype != dtype or (size is not None and array.size != size):
        extent = " of length one" if size == 1 else ""
        raise ValueError(f"{name} must be a one-dimensional Warp array{extent} of {dtype.__name__}")


def _bounds_into(kernels, points, lower, upper):
    if not points.size:
        lower.zero_()
        upper.zero_()
        return
    wp.copy(lower, points, count=1)
    wp.copy(upper, points, count=1)
    block_dim = 1 if points.device.is_cpu else _BOX_THREADS
    blocks = (points.size + block_dim - 1) // block_dim
    wp.launch_tiled(kernels.bounds, dim=blocks, inputs=[points], outputs=[lower, upper],
                    block_dim=block_dim, device=points.device)


def _keys_into(kernels, points, lower, upper, keys, indices=None):
    if not points.size:
        return
    if lower is None:
        lower = wp.empty(1, dtype=points.dtype, device=points.device)
        upper = wp.empty_like(lower)
        _bounds_into(kernels, points, lower, upper)
    scale = wp.empty_like(lower)
    wp.launch(kernels.scale, 1, inputs=[lower, upper], outputs=[scale], device=points.device)
    encoder = kernels.keys if indices is None else kernels.pairs
    wp.launch(encoder, points.size, inputs=[points, lower, scale], outputs=[keys, indices],
              device=points.device)


def point_bounds_device(space, points):
    """Reduce points to a box in two length-one Warp vector arrays."""
    _vector_array(points, "points", space.point_type)
    lower = wp.empty(1, dtype=points.dtype, device=points.device)
    upper = wp.empty_like(lower)
    _bounds_into(_bind_morton(space), points, lower, upper)
    return lower, upper


def morton_keys_device(space, points, lower=None, upper=None):
    """Encode Warp vector points, with an explicit box or a reduced point box."""
    _vector_array(points, "points", space.point_type)
    _check_box_pair(lower, upper)
    if lower is not None:
        _vector_array(lower, "lower", space.point_type, size=1, device=points.device)
        _vector_array(upper, "upper", space.point_type, size=1, device=points.device)
    keys = wp.empty(points.size, dtype=wp.uint64, device=points.device)
    _keys_into(_bind_morton(space), points, lower, upper, keys)
    return keys


def _check_box_pair(lower, upper):
    if (lower is None) != (upper is None):
        raise ValueError("supply both lower and upper or omit both")


@wp.kernel
def _stage_radix_pairs(keys: wp.array[wp.uint64], key_buffer: wp.array[wp.uint64],
                       index_buffer: wp.array[wp.int32]):
    index = wp.tid()
    key_buffer[index] = keys[index]
    index_buffer[index] = index


def _validate_bit_range(begin_bit, end_bit):
    if (not isinstance(begin_bit, int) or not isinstance(end_bit, int)
            or not 0 <= begin_bit <= end_bit <= 64):
        raise ValueError("expected integer bit bounds with 0 <= begin_bit <= end_bit <= 64")


def _radix_order(count, device, begin_bit, end_bit, fill_pairs):
    index_buffer = wp.empty(2 * count, dtype=wp.int32, device=device)
    if not count:
        return index_buffer
    key_buffer = wp.empty(2 * count, dtype=wp.uint64, device=device)
    fill_pairs(key_buffer, index_buffer)
    with wp.ScopedDevice(device):
        wp.utils.radix_sort_pairs(key_buffer, index_buffer, count, begin_bit, end_bit)
    return index_buffer[:count]


def _sort_permutation(keys, begin_bit, end_bit):
    # Caller-owned keys must survive the destructive sort.
    def stage(key_buffer, index_buffer):
        wp.launch(_stage_radix_pairs, keys.size, inputs=[keys], outputs=[key_buffer, index_buffer],
                  device=keys.device)

    return _radix_order(keys.size, keys.device, begin_bit, end_bit, stage)


def _morton_indices(kernels, points, bits):
    def encode(key_buffer, index_buffer):
        _keys_into(kernels, points, None, None, key_buffer, index_buffer)

    return _radix_order(points.size, points.device, 0, bits, encode)


def _validate_sort_count(count):
    if count > _MAX_SORT_COUNT:
        raise ValueError(f"sorting supports at most {_MAX_SORT_COUNT} keys")


def sort_permutation_device(keys, *, begin_bit=0, end_bit=64):
    """Return original Warp key indices in stable order of the selected bits."""
    _vector_array(keys, "keys", wp.uint64)
    _validate_bit_range(begin_bit, end_bit)
    _validate_sort_count(keys.size)
    return _sort_permutation(keys, begin_bit, end_bit)


def morton_order_device(space, points):
    """Return stable Warp indices, encoding directly into the radix-sort buffers."""
    _vector_array(points, "points", space.point_type)
    _validate_bit_range(0, space.morton_bits)
    _validate_sort_count(points.size)
    return _morton_indices(_bind_morton(space), points, space.morton_bits)


def _jax_scratch_callable(func, *, vmap_method=None):
    # CUDA allocation nodes belong to a top-level graph. Let Warp capture
    # callbacks that allocate scratch and let JAX select the execution target.
    def bind(mode):
        return wp.jax_callable(func, graph_mode=mode, vmap_method=vmap_method, module_preload_mode=_PRELOAD)

    cpu = bind(wp.JaxCallableGraphMode.JAX)
    cuda = bind(wp.JaxCallableGraphMode.WARP)

    def invoke(*arrays, static_args=(), output_dims):
        def run(call, *inputs):
            return call(*inputs, *static_args, output_dims=output_dims)

        return jax.lax.platform_dependent(*arrays, cpu=partial(run, cpu), cuda=partial(run, cuda))

    return invoke


@dataclass(frozen=True)
class _MortonCallables:
    bounds: object
    keys: object
    keys_in_box: object
    order: object
    build_options: wp.ModuleBuildOptions


@cache_query
def _bind_jax_morton(space):
    kernels = _bind_morton(space)
    Vec = space.point_type

    def bounds(points: wp.array[Vec], lower: wp.array[Vec], upper: wp.array[Vec]):
        _bounds_into(kernels, points, lower, upper)

    def keys(points: wp.array[Vec], output: wp.array[wp.uint64]):
        _keys_into(kernels, points, None, None, output)

    def keys_in_box(points: wp.array[Vec], lower: wp.array[Vec], upper: wp.array[Vec],
                    output: wp.array[wp.uint64]):
        _keys_into(kernels, points, lower, upper, output)

    def order(points: wp.array[Vec], output: wp.array[wp.int32]):
        if points.size:
            wp.copy(output, _morton_indices(kernels, points, space.morton_bits), count=points.size)

    return _MortonCallables(
        wp.jax_callable(bounds, num_outputs=2, output_dims=(1,), vmap_method=None,
                        module_preload_mode=_PRELOAD),
        _jax_scratch_callable(keys),
        _jax_scratch_callable(keys_in_box),
        _jax_scratch_callable(order, vmap_method="sequential"),
        kernels.build_options,
    )


def morton_order(space, points):
    """Build a reusable stable order for (..., D) query anchors, with keys private to Warp."""
    rows, shape = flatten_vector_queries(points, space.dimension)
    _validate_sort_count(rows.shape[0])
    indices, = _bind_jax_morton(space).order(rows, output_dims=rows.shape[0])
    return QueryOrder(indices, shape)


def point_bounds(space, points):
    """Reduce a JAX point array to a pair of coordinate vectors."""
    lower, upper = _bind_jax_morton(space).bounds(points)
    return lower[0], upper[0]


def morton_keys(space, points, lower=None, upper=None):
    """Encode a JAX point array, with an explicit box or a reduced point box."""
    _check_box_pair(lower, upper)
    if not jax.config.x64_enabled:
        raise ValueError("JAX Morton keys require jax_enable_x64 for uint64 arrays")
    call = _bind_jax_morton(space)
    if lower is None:
        result, = call.keys(points, output_dims=points.shape[0])
    else:
        result, = call.keys_in_box(points, lower[None, :], upper[None, :],
                                  output_dims=points.shape[0])
    return result


def _jax_sort(keys: wp.array[wp.uint64], begin_bit: int, end_bit: int,
              output: wp.array[wp.int32]):
    order = _sort_permutation(keys, begin_bit, end_bit)
    if keys.size:
        wp.copy(output, order, count=keys.size)


def sort_permutation(keys, *, begin_bit=0, end_bit=64):
    """Return original JAX key indices in stable order of the selected bits."""
    _validate_bit_range(begin_bit, end_bit)
    if keys.ndim != 1:
        raise ValueError("keys must be one-dimensional")
    _validate_sort_count(keys.shape[0])
    result, = _jax_scratch_callable(_jax_sort)(
        keys, static_args=(begin_bit, end_bit), output_dims=keys.shape[0],
    )
    return result
