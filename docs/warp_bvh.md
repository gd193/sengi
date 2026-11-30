# Binary BVH queries

Sengi uses two objects to represent an index. `index.spec` contains the static
primitive specification and the binary layout. `index.data` is a JAX pytree
containing topology and leaf-ordered geometry. Bind a query once, then pass
the data into the bound query. The same specialization works with data built
by SAH and LBVH when both use the same primitive specification.
`bvh.build` retains the concrete primitive type in `index.spec` and infers the
packed geometry type from `source`. Static typing treats those two arguments
independently.

```python
import jax
import jax.numpy as jnp

from sengi import bvh, queries
from sengi.metrics.nearest import Euclidean
from sengi.primitives.points import Points

primitive = Points(3)
source = primitive.data(jnp.asarray([[0., 0., 0.], [2., 0., 0.]]))
sah = bvh.build(primitive, source)
lbvh = bvh.build(primitive, source, builder="lbvh")
nearest = jax.jit(queries.nearest.bind(sah.spec, Euclidean()))

points = jnp.asarray([[1.5, 0., 0.]])
point, distance, original_id, status = nearest(sah.data, points)
point, distance, original_id, status = nearest(lbvh.data, points)
```

The default leaf-size threshold is 4. Set it with `bvh.Config(leaf_size_threshold=...)`. Select
`builder="lbvh"` to partition in Morton order. Both builders pack geometry
into leaf order for traversal. Both support depths up to 64 edges from the root.
If a split would require a deeper tree, construction raises `ValueError`.
A larger leaf threshold or a different builder can produce a shallower tree.
Packed traversal reads one 32-byte record per node. The dynamic JAX leaf
`tree.packed_nodes` has shape `(nodes, 2, 4)` and dtype `float32`. Its two
rows hold the lower and upper XYZ bounds. Each fourth lane stores raw topology
bits for a child index or leaf range endpoint.
Query result IDs refer to the original input.
Batch points as `(..., D)`, where `D` is `primitive.space.dimension`. Caps are
scalar or match the query batch. Dynamic inputs, including the index arrays,
can cross JIT and vmap boundaries.

## Host binding interfaces

- `sengi.jax.ffi.flatten_vector_queries` converts `(..., D)` inputs to
  float32 rows and returns the original batch shape.
- `sengi.bvh.device_tree.TreeData.schema` holds an `IndexSchema` with the
  `IndexSpec` and the leaf-ordered geometry type. The schema is static JAX
  pytree metadata. `sengi.bvh.tree.validate_tree(tree, n_refs)` validates
  root-zero topology and packed leaf ranges and returns int32 index arrays
  and a node postorder. It accepts a host `BVHPayload` or a packed `TreeData`.
  `sengi.bvh.device_tree.pack_built_tree` validates a host builder payload
  against the embedded primitive bounds before packing it and its geometry.
- `sengi.boundary.data.resolve_boundary_policy` binds the adapter's
  `"classification"`, `"measure"`, or `"robin"` policy for a primitive. Pass an
  explicit adapter to override the primitive's declaration. A missing policy
  raises `TypeError`.
- `sengi.warp.contracts.validate_warp_callbacks` checks that each supplied
  callback is a Warp function and skips `None` entries for optional callbacks.
  `sengi.warp.launch.bind_query(check_batch=...)` accepts a host validator that
  receives the flattened query count before launch, including under `vmap`.

## Query families

| Binding | JAX inputs | Output |
| --- | --- | --- |
| `queries.nearest.bind(spec, metric)` | index data, points, optional distance cap | point, value, ID, status |
| `queries.knn.bind(spec, k, metric)` | index data, points, optional distance cap | values, IDs or points, count, status |
| `queries.radius.bind(spec, metric, mode="count")` | index data, points, radius | count, status |
| `queries.rays.bind(spec, "first")` | index data, origin, direction, optional maximum and minimum parameter | time, ID, hit flag, status |
| `queries.rays.bind(spec, "any")` | index data, origin, direction, optional maximum and minimum parameter | hit flag, status |
| `queries.rays.bind(spec, "count")` | index data, origin, direction, optional maximum and minimum parameter | count, status |
| `queries.rays.bind(spec, "all")` | index data, origin, direction, optional maximum and minimum parameter, static `max_hits` | times, IDs, full count, status |
| `queries.overlap.bind(spec)` | index data, box lower and upper corners | primitive-AABB overlap, status |
| `queries.region.bind(spec)` | index data, box lower and upper corners | exact geometric overlap, status |
| `queries.region_classify.bind(spec)` | boundary metadata, box lower and upper corners | box classification, status |
| `queries.classification.bind(spec)` | boundary metadata, points | sign, status |
| `queries.silhouette.bind(spec)` | boundary metadata, points, optional distance cap | point, distance, feature ID, status |
| `queries.star_radius.bind(spec)` | boundary metadata, points, cap | radius, status |
| `queries.boundary_sample.bind(spec)` | sampling metadata, points, radii, triples of uniform draws | point, normal, PDF, ID, status |
| `queries.robin_radius.bind(spec)` | Robin metadata, points, optional cap | radius, status |

Ordinary candidate queries use status `1` for a match, `0` for a miss and
`-1` for invalid inputs or traversal failure. Ray intervals and distance caps
are closed. A first-hit ray may return any face at the earliest hit time.
Ray origins and directions must have matching batch shapes. Ray interval
bounds and excluded face IDs broadcast over that shape.
Ray binders use the space’s slab strategy. The 3D first-hit strategy uses
inverse directions and selects division-based slabs for tiny nonzero
direction components. Use `exclude=True` when binding ray queries that
take an `exclude_face`. An all-hit query returns the full count even when capacity is
insufficient, with status `-2` for truncation. kNN specializes on a positive
static `k` and pads with infinite values and ID `-1`. Nearest, kNN and radius
use Euclidean distance by default. Nearest and kNN rank by internal metric score before conversion to the
reported distance. Any equally scoring primitive can win. kNN can return any
tied subset in any order within that score. Custom metrics can define the units of
the score and cap.
Exact region queries bind the primitive’s `region_policy`. Pass a
`RegionIntersectionPolicy` explicitly to override it. Closed-box classification
combines that operation with the boundary provider’s point classification.

## Indexed boundaries

A boundary provider supplies the primitive's classification, silhouette features,
sampling measure and Robin bounds. A query binds the operation supplied by the
provider. Two primitives with 3D coordinates can therefore use different
geometry and metadata in the same query. For example, an indexed quad can
sample its surface using its own area measure. `PrimitiveSpec` requires the
build and item-access operations. Each query checks its additional operations
when bound. A sampling-only boundary adapter is valid. Binding classification
to it raises `TypeError`. With an indexed triangle provider, classification
binds successfully and reports status `-1` for an open mesh.

Pass the same indexed source used to build the BVH to
`sengi.boundary.prepare.prepare_boundary`. The prepared boundary holds the
packed index data alongside its adjacency and core attributes. Pass it
directly to boundary queries.
The default also prepares silhouette features. Use `silhouettes=False`
for classification or sampling without silhouette features. For a primitive
without a declared boundary adapter, pass `adapter=` to prepare the boundary
and to bind queries that use adapter-supplied operations.

```python
import jax.numpy as jnp

from sengi import bvh, queries
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.robin import prepare_robin
from sengi.boundary.sampling import prepare_boundary_sample
from sengi.primitives.triangles import Triangles

primitive = Triangles()
source = primitive.indexed(
    [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
    [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
)
index = bvh.build(primitive, source)
boundary = prepare_boundary(index, source)
points = jnp.array([[0.1, 0.1, 0.1]])

sign, status = queries.classification.bind(index.spec)(boundary, points)
sampling = prepare_boundary_sample(boundary)
sample = queries.boundary_sample.bind(index.spec)
point, normal, pdf, face, status = sample(
    sampling, points, jnp.inf, jnp.array([[.2, .3, .4]]),
)
robin = prepare_robin(boundary, minimum=1.0)
radius, status = queries.robin_radius.bind(index.spec)(robin, points, 0.5)
```

Classification uses even-odd parity for closed indexed surfaces. The sign
is negative inside, positive outside and zero on the boundary. If a
boundary sample falls outside a restricted query region, the query reports
a null sample with zero PDF. Robin coefficients can be scalars or arrays in
source primitive order. Supply an optional maximum for interval bounds.
Prepare new coefficient metadata when coefficients change and reuse the same
index data and bound query.

## Extending queries

A custom primitive implements the typed
`PrimitiveSpec[HostDataT, DeviceDataT, ItemT, PointT]` protocol from
`sengi.warp.contracts`. It supplies host bounds and a pack operation, the
device data and item types, and device callbacks for loading items and accessing
item bounds. `IndexSpec` and device query bindings use the
`DevicePrimitiveSpec[DeviceDataT, ItemT, PointT]` view. `bvh.build` also
requires the host operations. Declare `space = Space2()` or `space = Space3()` using the frozen
records in `sengi.geometry.space`. The space supplies the Warp point type,
query shapes, coordinate embedding and projection, and geometry operations
for box scoring, rays and SAH measures. The point type flows through the
primitive's typed query signatures. The immutable `Primitive` descriptor
from `sengi.primitives.spec` takes these operations and the space as
constructor arguments. Ray callbacks use the `Ray` struct from
`sengi.warp.contracts`. Add a geometric callback only when a query needs it. Each built-in primitive defines its concrete host payload,
device data, and item types in its `types` module. For example, use
`sengi.primitives.triangles.types.TriangleItem3` for callbacks that access
original triangle vertices through `a`, `b` and `c`. The
`sengi.geometry.packing` module provides shared host validation and packing.

### Native provider headers

For callbacks implemented with `@wp.func_native`, ship the C++ headers in your
wheel and attach a `NativeHeaders` declaration to your primitive's `native`
attribute or the `native=` field of its `Primitive` descriptor. Each provider
must declare `native: NativeHeaders | None` to satisfy the
`NativeHeaderProvider` protocol. Set `native = None` when a provider has no
headers. Binding raises `TypeError` for a missing declaration or a value of
the wrong type. Use an ordinary filesystem installation so Warp can read the
headers directly.

```python
from pathlib import Path

from sengi.warp.native import NativeHeaders

include = Path(__file__).resolve().parent / "native"
quad_headers = NativeHeaders(
    include_dirs=(include,),
    headers=("quad.h",),
    dependencies=(include / "quad_helper.h",),
)
```

List entry headers in include order and declare every transitive package-local
file under `dependencies`. Use quoted, header-relative includes for adjacent
helpers or distinct package-qualified names for shared include directories.
Sengi passes the same declaration to Warp's CPU and
CUDA compilers and tracks both entry and dependency contents. Use your own C++
namespace and make the headers safe to include more than once. A metric can
declare its headers in the `MetricOps` returned by its `bind` method or in
`NearestCallbacks`. Static query operation descriptors such as `RayOps`,
`sengi.boundary.classification.ClassificationOps` and
`sengi.boundary.robin.RobinOps` also accept `native=`. The primitive, its space,
bound metric operations and node stages, metric, predicate, and result policy or radius
accumulator all contribute their declared build requirements to the query.

Query binders supply the shared traversal ABI, which contains the tree schema
and traversal's native build options. Device-only queries and
`TraversalPolicy` expose those requirements through `build_options` for
`configure_query_kernel`. `NativeHeaders.to_build_options()` converts a header
declaration to Warp module options.

Rebind affected queries after changing a header. Retrace their JAX functions or
call `configure_query_kernel` again with the rebound queries and existing
traversal policies before launching a caller-owned Warp kernel. The module
refreshes its compiled code and registers each shared native dependency once.

### Query policies

Metric and predicate policies provide a host-side `bind` method. Direct
evaluation, lower-bound and predicate callbacks must be decorated Warp
functions. A predicate policy also returns a decorated Warp function from
`bind`. Robin accepts a `RobinOps` record or a `RobinPolicy` that binds to one.
Custom selected-result policies and radius accumulators use decorated Warp
structs for their result and state types, respectively.

A metric binds a primitive to `MetricOps[Query, Geometry, Item, Candidate,
Point]` from `sengi.metrics.nearest`. Its `evaluate(query, geometry, slot,
limit)` and `evaluate_item(query, item, limit)` operations return one opaque
candidate and one float32 score. The item form receives an item already
loaded for a predicate, cull, or result policy. `finalize(query, geometry,
candidate)` produces a point for a retained or accepted candidate. kNN IDs
and radius any/count use the score alone.

Use the same float32 domain for bounds, limits, and scores. A bound must
never exceed the score of any eligible candidate in its subtree, including
rounding in the device evaluator. Finite negative evaluation scores reject
the candidate. Nonfinite scores fail the query. An early rejection requires
a score strictly above the active limit, so a closed cap includes ties.
`to_score` converts the public cap and `to_distance` converts the reported
value. Optional `NodeFilter` and `NodeRefinement` records run after the coarse
AABB test. Each refinement supplies an admissible bound in the same score
domain. Admission keeps the maximum bound seen so far and fails the query
on NaN. Recomputed restore uses the admissible coarse score, and cached
restore uses the admission score. A custom radius accumulator can tighten
its limit monotonically and can stop after any accepted item.

A primitive that supports default Euclidean queries declares `euclidean`
with an `EuclideanOps` record. `projected_euclidean` adapts an ordinary
point projection with the space's matching box score. Triangle Euclidean
queries and the distance component of Robin use a shared float32 projection
and conservatively rounded box bound. A predicate policy binds against a
`PredicateContext` containing the query type and its optional viewpoint
declaration.

`TraversalHints` in `sengi.warp.contracts` declares grouped leaves and the
score-query families that cache deferred bounds. Omitting it selects flat
leaves and cached bounds for nearest and kNN at the primitive level. A
metric's `bind` supplies the defaults for the pair in the required
`MetricOps.traversal_hints` field. Euclidean and callback metrics pass
through the primitive's hints. Angular selects flat leaves, caches deferred
bounds for nearest and kNN, and recomputes them for radius. The score query
binders apply explicit `group_leaves` and `cache_bounds` arguments over
those defaults. Every ray mode accepts `group_leaves`. First-hit rays
default to the primitive's hint. Other ray modes default to flat scheduling.

`NearestCallbacks` adapts an item evaluator and an AABB lower bound to this
interface. Its raw scores must be finite and nonnegative or the query fails.
Scores and caps use the callback's units.

```python
import warp as wp

from sengi import bvh, queries
from sengi.metrics.nearest import NearestCallbacks
from sengi.primitives.points.types import PointItem3
from sengi.primitives.points import Points
from sengi.warp.contracts import warp_func

@warp_func
def evaluate(point: wp.vec3, item: PointItem3) -> tuple[wp.vec3, float]:
    return item.a, wp.length_sq(point - item.a)

@warp_func
def lower_bound(point: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> float:
    delta = wp.max(wp.max(lo - point, wp.vec3(0.0)), point - hi)
    return wp.length_sq(delta)

primitive = Points(3)
index = bvh.build(primitive, primitive.data([[0., 0., 0.], [2., 0., 0.]]))
query = queries.nearest.bind(index.spec, NearestCallbacks(evaluate, lower_bound))
point, squared_distance, original_id, status = query(index.data, [[1.5, 0., 0.]])
```

Use `warp_struct` on device payload types and `warp_func` with concrete
device annotations to retain callback signatures in Python type checking.
See the [typed extension example](../tests/typing/warp_api/real_extension.py)
and [typing checks](../tests/typing/check_warp_api.py). For boundary
extensions, pair a primitive with a `BoundaryAdapter` from
`sengi.boundary.data` to prepare core and optional feature metadata.

### Calling from Warp kernels

A bound query exposes `query.device`. A nearest call in a kernel takes
`(point, cap, tree, geometry)` and returns the same four result fields as
the JAX call. Use the query's `device` callable in `wp.static(...)` and call
`configure_query_kernel(kernel, query)` from `sengi.warp.device` before
launch to configure native dependencies. Pass every bound query and traversal
policy the kernel uses, including those called indirectly. A `TraversalPolicy`
from `make_traversal` supplies a device walk and state type. Bound queries and
traversals expose their native requirements through the read-only
`build_options` attribute. The JAX array entry points use the query's stored
options to build their kernels. Nearest and kNN queries with a `result_policy`
and radius queries in `accumulate` mode bind device functions for use in your
own kernel. Silhouette and star-radius JAX calls share the underlying
nearest query's kernel and build requirements. Upload arrays into the device structs before
launching the kernel. For kNN in a caller-owned Warp kernel, call
`sengi.queries.knn.validate_batch_size(rows, k)` on the host before launch.
JAX checks this automatically at trace time, including rows combined by `vmap`.
The row count must fit a signed 32-bit integer and `rows * k` may be at most
`2**31`, so the last zero-based offset fits. Allocate dense `(rows, k)`
value and neighbor arrays and pass them and the row index to the device
call. Device examples are exercised in the
[Warp kernel tests](../tests/integration/test_warp_device_queries.py).

For CPU validation set `JAX_PLATFORMS=cpu` before starting Python. GPU
validation can select a device through `CUDA_VISIBLE_DEVICES`. Set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` to disable JAX memory preallocation
when sharing the GPU with Warp or other benchmarks.
