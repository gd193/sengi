# Binary BVH queries

Sengi uses two objects to represent an index. `index.spec` contains the static
primitive specification and the binary layout. `index.data` is a JAX pytree
containing topology and leaf-ordered geometry. Bind a query once, then pass
the data into the bound query. The same specialization works with data built
by SAH and LBVH when both use the same primitive specification.
`bvh.build` retains the concrete primitive type in `index.spec` and infers the
packed geometry type from `source`. Static typing treats those two arguments
independently. Bind from the enclosing `index.spec`. The dynamic
`IndexData(tree, geometry)` exposes only those two fields.

```python
import jax
import jax.numpy as jnp

from sengi import bvh, queries
from sengi.metrics.nearest import Euclidean
from sengi.primitives.points import Points3

primitive = Points3()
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

## Morton keys and stable radix sorting

The LBVH builder computes and sorts centroid keys on the active Warp
device (CPU or CUDA), then solves and refits the binary tree on the host.
For raw bounds, use
`bvh.build_lbvh(lower, upper, space=...)` with a space record and two
`(N, D)` arrays in its coordinates. `bvh.build` takes the space from the
primitive. The space's host `project_points_np` operation converts embedded
BVH bounds back to its coordinates before centroid calculation.

`sengi.warp.sort.morton_keys(space, points, lower=None, upper=None)`
returns one `uint64` key per float32 point in a JAX array of shape `(N, D)`.
Supply an ordered box as two `(D,)` vectors or omit both to reduce the
point bounds on the input device. `point_bounds(space, points)` exposes that
reduction and returns two zero vectors for empty input. Each axis uses
scale equal to the number of cells divided by its span. Coordinates are
clamped to the grid, and an axis with zero span maps to cell zero.
`Space2` interleaves 24 bits per axis and `Space3` interleaves 21.
The space record declares its key width as `morton_bits` and supplies the
Warp device callback `morton_code(point, lower, scale)`.

`sort_permutation(keys, begin_bit=0, end_bit=64)` accepts one-dimensional
`uint64` keys and returns an `int32` permutation. The maximum count is
`2**30 - 1` keys because both radix-sort buffers reserve twice the count.
The sort compares bits in `[begin_bit, end_bit)` and keeps equal keys in
original index order.
For Morton keys, pass `end_bit=space.morton_bits`. The JAX entries support
`jax.jit` with the space and bit range static. Enable `jax_enable_x64`
for the JAX `uint64` key dtype.

The corresponding `point_bounds_device`, `morton_keys_device`, and
`sort_permutation_device` entries use Warp arrays on CPU or CUDA and apply
the same sort count limit. Points are one-dimensional arrays with the
space's Warp vector dtype. Bounds use the same dtype in arrays of length one.

Morton quantization uses float32 with fast math on CUDA. Centroid sums,
scene spans, and scales must be finite in float32. Outside that domain,
key and tree results are unspecified. For normal arithmetic, float32
rounding can move a coordinate by at most four grid cells per axis in 2D
and one per axis in 3D compared with exact quantization.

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
- Boundary binders resolve the primitive’s declared capability records through
  `sengi.warp.contracts.resolve_capability`. Pass a `ClassificationOps` or
  `MeasureOps` record to override the declaration. Robin radius accepts a
  `RobinMetric` or bound `RobinOps`. A missing required capability raises
  `TypeError`.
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
are closed. A first-hit ray may return any face tied for the earliest
computed hit time. Reported times use float32.

Triangles3 and Segments2 decide crossings in a computed float32 ray
frame. The ray determines the dominant axis, shear and translated origin.
Every incident primitive transforms a bit-identical shared vertex to the
same coordinates.

- A triangle edge value is `x_p*y_q - y_p*x_q`, computed with two separately
  rounded products and a rounded subtraction. When the rounded products
  agree, their common part cancels. Two fused multiply-add operations recover
  the product remainders, and their difference supplies the edge value.
  Reversing the edge negates the value. Mixed strict signs give a miss.
  For count and all, a zero edge uses the top-left rule on the projected
  edge vector, mirrored by the triangle's orientation. First and any
  include zero edges.
- Within the arithmetic range below, the edge signs are exact for the
  computed projected vertices. At a shared edge or vertex of a closed,
  consistently oriented triangle mesh, front-facing owners minus
  back-facing owners equals the inside/outside change in that projected
  geometry. Each event in an unfolded projected fan has exactly one owner.
  In a folded fan, count and all can report the same edge or vertex event
  more than once while preserving parity, as in Embree's watertight test.
- A segment uses the two projected endpoint sides. Strict opposite signs
  give an interior crossing. For count and all, a zero side belongs to
  the segment whose other side is positive.
- A zero computed determinant gives no isolated crossing. A triangle with
  zero computed determinant owns no events. Its edges act as boundary
  edges for neighbouring faces, so an open mesh can miss a crossing there
  when the surviving face excludes that edge under the top-left rule.
  Interpolate the depths with the same edge values or endpoint sides.
  In the normal range, divide the weighted depth by the determinant times
  the dominant direction.
  If the quotient is nonfinite or a weighted sum overflows, recompute in
  float32 with separate powers of two for weights and depths. Restore the
  depth scale in the final quotient. Clamp this time to the independently padded
  entry and exit of the primitive's own AABB. A crossing is eligible at both ends of
  `lo <= t <= hi` for the clamped time `t`. An empty padded slab interval
  vetoes a computed event, including one accepted by the top-left rule.
  A real crossing lies inside the primitive's exact box interval, so this
  veto drops only rounding-induced events.

PlanarQuads3 and Discs2 use their existing ray predicates and closed
intervals. See their primitive capability descriptions below.

**Arithmetic range.** Let `R` be the largest absolute coordinate after
subtracting the ray origin and `d` the dominant direction component.
The shear magnitude is at most 1, so projected coordinates are bounded
by `2R`. For triangles, `R <= 2^62` suffices to keep both products and
their difference finite. The sign of a tied product pair is exact when
both FMA remainders are representable. For normal nonzero factors with
unbiased exponents `e_a` and `e_b`, `e_a + e_b >= -103` suffices:
the product's lowest possible bit is `2^(e_a + e_b - 46) >= 2^-149`.
Products with a zero factor have zero remainder. At smaller scales a
remainder can round to zero even when the exact edge is nonzero.

For unscaled interpolation, each triangle weight is bounded by `8R²`
and each segment weight by `2R`. Thus `24R² max(R, |d|) < FLT_MAX`
for triangles or `4R max(R, |d|) < FLT_MAX` for segments suffices to bound
the exact weighted sums and denominator in magnitude. The time bound
below requires the nonzero interpolation intermediates, including the
denominator, to be normal. There is no lower bound in terms of just
`R` and `|d|`, since shear, edge products and weighted sums can cancel.
The overflow recovery extends the upper range when its scaled terms
remain informative. A scaled factor of magnitude at most `2^-150` can
round to zero, and near-cancelling depth terms can expose that loss.
Outside this arithmetic range, a crossing may be missed or have an
inaccurate time. A successful result with a stored time always reports
a time inside the closed interval.

**Time error.** Let `u = 2^-24` and `gamma(k) = ku/(1-ku)`. The bound below
assumes round-to-nearest, normal nonzero intermediates and finite results.
It applies to an isolated real crossing with exact parameter `t*`.
Translate each vertex by the ray origin and denote its exact transverse
components by `X,Y` and dominant depth by `Z`. Let `s` be the exact
corresponding shear component. Rounding the shear division, translation
and fused shear gives projected coordinate error at most
`gamma(3)(|X| + |s Z|)`, and analogously for `Y`. The depth error is at
most `H_i = u |Z_i|`.

Write `w_i` for the exact opposite edge, or for the signed opposite
endpoint side in 2D. If the coordinate errors of two factors `a,b` are
`A,B`, their product before rounding can differ from `ab` by at most
`|a|B + |b|A + AB`. Sum these terms for the two products of a triangle
edge to obtain `P_i`. The full edge error is bounded by
`E_i = P_i + gamma(2)(|x_p y_q| + |y_p x_q| + P_i)`. For a segment,
`E_i` is the coordinate error of the signed opposite endpoint side.

Let `m` be the number of vertices, `d` the dominant direction component,
`W_i = |w_i| + E_i`, and `M_i = |Z_i| + H_i`. The exact numerator and
denominator are `N = sum(w_i Z_i)` and `D = d sum(w_i)`. Bounds on their
computed errors are

```text
EN = sum(E_i |Z_i| + W_i H_i + gamma(m) W_i M_i)
ED = |d| sum(E_i + gamma(m) W_i)
```

The `gamma(m)` terms bound the depth accumulation and the determinant
sum followed by multiplication by `d`. When `|D| > ED`, the quotient
and its rounding give

```text
|t - t*| <= (EN + |t*| ED + u (|N| + EN)) / (|D| - ED).
```

The bound grows with cancellation in projected edge products or the
exact determinant. In this arithmetic range the padded AABB interval
contains the true crossing time, so clamping can only decrease the
error. A crossing within this error of a cap can fall on either side of it.

The clamp uses the same translated-coordinate slab endpoints as interval
traversal. It expands each finite endpoint by `8u |endpoint| + 1e-37`.
Both endpoint maps are monotone, so containment of the primitive AABB in a
node AABB preserves the padded interval. At an eligible time, any
unexpanded node entry above the time or exit below it comes from a slab
endpoint. The interval traversal's allowance of
`16u max(|enter|, |leave|) + 1e-37` on each side covers the clamp's
expansion and its rounding.

First-hit traversal may replace a slab division by reciprocal
multiplication. For a finite direction, rounding its reciprocal
contributes at most `4u` relative error, including subnormal reciprocals.
Multiplication and division contribute at most `u` each for normal
results. Together with the clamp's `8u` and rounding of the expansion,
this gives less than `16u` relative error per endpoint. When `enter > leave`
in a forward query, the combined relative allowance is bounded by
`32u enter`. The first-hit test allows `36u enter + 2.1e-37` to cover both
endpoint allowances and the comparison's rounding. The absolute terms
cover rounding near zero. Parallel slabs use containment, and traversal
conservatively admits boxes on endpoint overflow.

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
Exact region queries bind the primitive’s `region` capability. Pass a
`RegionIntersectionPolicy` explicitly to override it. Closed-box classification
combines that operation with the boundary provider’s point classification.
The triangle region capability uses certified FP32 filtering
before its FP64 predicate. See the [error bounds and fallback rules](region_filter_numerics.md).

A box walk tests immutable node bounds against a fixed query box, so an
accepted child can resume from its packed metadata. Exact region queries
group leaves. On the 1.3M Bunny and Armadillo meshes at 131K and 1M
near-surface boxes, grouping reduced median time by 16–19% for any-hit,
5–6% for counts, and 11–14% for box classification versus the flat packed
walk. Broad-phase overlap uses the flat packed walk. Grouping increased its
8K median by 22% on Bunny and 30% on Armadillo. The selected schedules are
reported by `describe()["components"]`. For 4,096 planar segments, grouping
cost 7% at 8K default-sized boxes and saved 10–12% at 131K and 1M.
At 8K with smaller boxes on the same fixture, grouping saved 10%.

## Indexed boundaries

Boundary preparation, classification, sampling, silhouette features, and
Robin geometry are independent capabilities. A primitive can supply
preparation and sampling measure for a sampling-only index. Binding any
query that needs an absent capability raises `TypeError`. Classification
binds for indexed triangles and segments and reports status `-1` for an
open boundary.

Pass the same source used to build the BVH to
`sengi.boundary.prepare.prepare_boundary`. Preparation uses
`BoundaryPreparationOps` to compute source-order core attributes and pack
them in BVH leaf order. By default it builds silhouette features from the
source-order core. Use `silhouettes=False` for classification or sampling
alone. Supply explicit preparation and feature records via `preparation=`
and `features=`. During preparation, `features=` requires
`silhouettes=True`. Silhouette and star query binding also accept `features=`.

Sampling uses `MeasureOps.sample` for the conditional sample and density
and `MeasureOps.weights` for the packed core's leaf weights. When overriding
the measure, pass the same record as `measure=` to both
`prepare_boundary_sample(index.spec, boundary)` and the query binder.
The conditional density is a float32 value. A face whose conditional
density overflows float32 is outside the supported sampling domain. For the
built-in uniform measures, whose density is the reciprocal face measure,
this happens for a face whose measure is below about `2^-128`. A draw
that selects such a face returns status `-1`, ID `-1`, and PDF `0`, even
when the final PDF would be representable.

Boundary sampling passes its subtree weights and conservative region
predicate to `sengi.bvh.traversal.weighted.make_weighted_descent`. The
factory binds a Warp query context type and a Warp predicate
`(context, lower, upper) -> bool`. Bounds are packed `wp.vec3` values
in either dimension. Call `descent.device(tree, context, weights, u)`
with one finite nonnegative float32 weight per packed node and a
validated uniform in `[0, 1)`. The raw weights of each pair of children
must have a finite float32 sum. The result is the half-open leaf slot
range, the remapped uniform, and the path probability. An empty tree,
an ineligible or zero-weight root, or a path with no eligible positive
child returns `(0, 0, 0.0, 0.0)`. Boundary sampling returns a null
sample on a rejected path and keeps the original proposal probability.
For a caller-owned kernel, pass predicate headers through `native=`
and use `configure_query_kernel(kernel, descent)`.

```python
import jax.numpy as jnp

from sengi import bvh, queries
from sengi.boundary.prepare import prepare_boundary
from sengi.boundary.robin import prepare_robin
from sengi.boundary.sampling import prepare_boundary_sample
from sengi.primitives.triangles import Triangles3

primitive = Triangles3()
source = primitive.indexed(
    [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
    [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
)
index = bvh.build(primitive, source)
boundary = prepare_boundary(index, source)
points = jnp.array([[0.1, 0.1, 0.1]])

sign, status = queries.classification.bind(index.spec)(boundary, points)
sampling = prepare_boundary_sample(index.spec, boundary)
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

For Euclidean planar curves and flat surfaces, Robin radius returns the
minimum of the cap, eligible feature distances, and the element objectives.
Each objective is minimized over the distances reachable on that element.
The radius can round in either direction. On ordinary-scale inputs, objective
rounding is within a few float32 epsilons (epsilon = 2^-23) relative to the radius.
As with the Euclidean projection, displacements below one epsilon times
the input coordinate magnitude may be unresolved. Conservative factors
apply to traversal bounds.

The calculation requires finite float32 squared distances, including the
farthest endpoint or vertex of a tested element. The precision target excludes
extreme inputs, including underflow of squared separations, coefficient products,
or the height-to-coefficient ratio, overflow of squared distances, and
far-endpoint denominators arbitrarily close to zero.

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
primitive's typed query signatures. Define custom providers as frozen
dataclasses with read-only capability records. Ray callbacks use the
`Ray` struct from `sengi.warp.contracts`. Each built-in primitive defines its concrete host payload,
device data, and item types in its `types` module. For example, use
`sengi.primitives.triangles.types.TriangleItem3` for callbacks that access
original triangle vertices through `a`, `b` and `c`. The
`sengi.geometry.packing` module provides shared host validation and packing.

### Built-in primitive capabilities

| Primitive | Euclidean | Endpoints | Adjacent normals | Single-event rays | Exact region | Boundary preparation, classification, sampling, features, Robin geometry |
| --- | --- | --- | --- | --- | --- | --- |
| `Points2`, `Points3` | Yes | Yes | | | Yes | |
| `Segments2` | Yes | Yes | | Yes | Yes | Yes |
| `Discs2` | Yes | | | Yes | Yes | |
| `Segments3` | Yes | Yes | | | Yes | |
| `Triangles3` | Yes | | | Yes | Yes | Yes |
| `PlanarQuads3` | Yes | | | Yes | Yes | Yes |
| `SilhouetteEdges3` | Yes | Yes | Yes | | | |

`Discs2().data(centers, radii)` takes finite float32 centers of shape
`(N, 2)` and nonnegative radii of shape `(N,)`. Zero radius represents a
point. Each disc must fit in a finite float32 node box. For Euclidean
queries exact containment, including the boundary, projects a point to
itself with zero distance. An exterior projection is rounded to float32.
Each coordinate differs from the exact closest point by at most
`32uM + 2^-149`, where `u = 2^-24` and `M` is the largest absolute input
coordinate or the radius. Closed caps apply to the computed float32
score. A cap at the exact real distance can miss within projection and
score rounding error. Exact region queries include edge, corner, and
point contact with a closed query box. Each overlapping disc is counted
independently.

Ray queries report one event per disc at the first occupied parameter of
the closed query interval. If the ray is already in the disc at `min_t`,
that parameter is the event time. Tangency and an occupied zero-length
interval each produce one event. First and all report a float32 time
within one representable step of the correctly rounded time and clamp
it to the interval. Overflow follows the exact event time at the
round-to-nearest-even boundary. An overflowing time on an unbounded
side yields status `-1`. Any and count can report the event without
storing its time. Overlapping discs produce
separate events with their original input IDs.

`PlanarQuads3().indexed(vertices, faces)` takes shape `(V, 3)` vertices
and shape `(N, 4)` connectivity. The four corners must form a strictly
convex cyclic polygon and must be exactly coplanar after conversion to
float32. Either cyclic winding works. Empty meshes are valid. The
constructor preserves shared packed vertices. A face that fails the
coplanarity or convexity test raises `ValueError`.

Euclidean queries project to the face plane and use the closest of the
four closed edges for exterior projections. As with `Triangles3`, the
point and its squared score are float32. With `u = 2^-24` and `M` the
largest absolute coordinate of the query or corners, the projection
coordinate error is bounded by `512uM + 2^-149`. The score uses the rounded
point inside the corner AABB and caps are closed in the computed score
domain. A cap at the exact real distance can miss within the projection
and score rounding error.
A score that overflows float32 produces status `-1`.

A nonparallel ray can report one event for each intersected face. The
parameter interval is closed, coplanar rays report no isolated event, and
count/all use the same top-left ownership rule as triangles on shared
edges and corners. When a projected hit is indistinguishable from the edge
or corner at float32 precision, the owning face can differ between
primitive types. Signs for the projected edges and interval comparisons
are refined on ambiguous inputs. Before rounding, the fast time estimate
has relative error at most `2^-10`. Refined times are within one float32
step of the correctly rounded time. Stored times are clamped to the
closed interval. A time that rounds to infinity produces status `-1`
when the query stores times. Exact region queries include contact with any of the
four edges, the polygon interior, and boxes with zero extent.

Boundary preparation counts the four external edges. Classification uses
positive-X parity on closed indexed meshes, with separate face, edge, and
corner contact detection. Area sampling uses a diagonal as a partition
and samples each subregion in proportion to its area. The conditional PDF
is the reciprocal of the whole face area. Silhouette and Robin queries
use only the external edges. Robin uses the flat-surface objective over
the interval from the closest point to the farthest of the four vertices.

Bilinear `Quads3` is gated on its precision proof, closed-cap and ray
behavior, and GPU cost. Exact box intersection and area sampling for
bilinear quads are deferred.

Former `Points(2)` and `Points(3)` calls become `Points2()` and
`Points3()`. Former `Segments(2)` and `Segments(3)` become
`Segments2()` and `Segments3()`. The no-argument point and segment
constructors previously used 3D. Use `Triangles3()` and
`SilhouetteEdges3()` for the former `Triangles()` and
`SilhouetteEdges()` constructors. Host `data` and `indexed` are ordinary
methods. Read the dimension from the primitive's `space`.

`EuclideanOps` supplies the fused metric's node bound, evaluators and
finalizer. `Angular` requires `EndpointOps`, and the `Silhouette` predicate
requires `AdjacentNormalOps` and a metric viewpoint. Use
`Euclidean.with_ops(ops)`, `Angular.with_endpoints(ops)` or
`Silhouette.with_adjacent_normals(ops)` for explicit records.
Angular embeds the viewpoint with `space.embed_point` and transforms the
direction with `space.embed_direction`, the linear part of the point
embedding. A translated space applies its offset only to points.

A primitive can supply `SingleRayOps` as `ray` and independently supply
`RayIteratorOps` as `ray_iterator`. First/any prefer single-event
intersection. Count/all prefer iteration. If the preferred capability is
absent, binding uses the other declared capability. An explicit `ops=`
selects the record directly. Each iterator starts with zero-initialized state
and returns `(state, time, flag)`, where `1` is a hit, `0` is exhaustion
and `-1` is failure. Emit distinct item events in ascending time. A
single-event record used in count/all must describe the item's sole reportable
event.

### Native provider headers

For callbacks implemented with `@wp.func_native`, ship the C++ headers in your
wheel. Attach the declaration to the primitive for its core callbacks and to
the owning capability or strategy record for each reusable callback. An
explicitly bound record must supply its headers when used with another
primitive. Each provider
must declare `native: NativeHeaders | None` to satisfy the
`NativeHeaderProvider` protocol. Set `native = None` when a provider has no
headers. Binding raises `TypeError` for a missing declaration or a value of
the wrong type. Use an ordinary filesystem installation so Warp can read the
headers directly.

```python
from pathlib import Path

from sengi.util.headers import NativeHeaders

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
`NearestCallbacks`. Records such as `SingleRayOps`, `RayIteratorOps`,
`sengi.boundary.classification.ClassificationOps` and
`sengi.metrics.robin.RobinOps` also accept `native=`. The primitive, its space,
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

CUDA callbacks can declare `sengi.util.precision.HEADERS` for the shared
binary32 operations. A native template can default its precision parameter to
`bvh::Fp32` and specialize it with `bvh::Cfp32` to carry compensated pairs.
`round_value` rounds the stored result. Use the enclosure functions with a
proven arithmetic error bound to enclose the mathematical result.

The sign predicates are independent of the arithmetic policy. They preserve
the exact sign through per-axis scaling when each axis fits the supported
exponent span. A wider axis has its smallest coordinates set to zero before
sign evaluation. The cutoff is 95 binades in 2D and 54 in 3D. A cutoff can
change the sign of the original determinant. This is a documented domain
limit: the discarded coordinates are smaller than the axis maximum by more
than the cutoff span, far below binary32 precision of the input scale.
The refinement stages are inlined into the caller.

### Query policies

Metric and predicate policies provide a host-side `bind` method. Direct
evaluation, lower-bound and predicate callbacks must be decorated Warp
functions. A predicate policy also returns a decorated Warp function from
`bind`. Robin binds a `RobinMetric` via its `bind_robin(primitive)` method
or accepts an already-bound `RobinOps` via `policy=`. The default
`Euclidean()` requires Euclidean projection and `RobinGeometryOps`.
Use `Euclidean.with_robin_geometry(geometry)` to provide explicit geometry.
The geometry record declares a `PlanarCurve` or `FlatSurface` model alongside
typed face and feature accessors. Euclidean binds planar curves with two
vertices per element in 2D and flat surfaces with at least three vertices
per face in 3D. For a planar curve, the squared objective is
`d * exp(2*h/(mu*d))` for squared distance `d`, unsigned height `h`, and
coefficient `mu > 0`. The curve leaf clamps the stationary distance squared
`2*h/mu` to the segment's distance interval and evaluates the unscaled
objective. Its compensated determinant uses the packed endpoints to
certify the height and score rounding. Axis-aligned segments obtain the
height from the perpendicular coordinate. An infinite coefficient uses the
Euclidean nearest-item score. Competitive witnesses outside the float32
certificate recompute the height and distance interval in float64. A surface model instantiates the metric's native templates
with policies for its face and feature layouts and declares their headers.
The Euclidean leaf template uses the packed unit normal to bound the height
and tests the effect of height and endpoint rounding on the radius. The
witness uses the unscaled objective. The template calls `refine_height`
when the packed data cannot certify the witness or the closest score rounds
to zero. This policy operation accepts a relative error
budget and computes the unsigned height in float64 from the original face
coordinates, preserving exact contact. The
template also uses three distance operations.
`closest_score` returns the float32 squared distance to the face,
`vertex_distances` returns the minimum and maximum float32 vertex squared
distances, and `farthest_score<T>` returns the maximum vertex squared
distance in the requested precision (float32 by default). The refined
witness evaluates the objective and compares it with the current squared
cap in float64 before returning a float32 score.
Node refinement uses the space's embedded query so it shares the frame of
the BVH boxes and feature cones. The curve model's `ConeGeometry` provides
the node's cone angles, axis, and enclosing radius. In both dimensions, the
Euclidean metric subtracts the query from the box corners before averaging.
The reduced cone height includes a rounding allowance and must be positive
for cone-based feature skips or bound tightening. A surface node whose
coefficients are all infinite can skip its features before evaluating the
cone because the nearest incident face distance dominates.
Leaf bounds use the primitive's coordinates.
A custom metric can read the model and use the raw accessors to construct
its own `RobinOps`.
`RobinOps` and the Warp `CoefficientMeta` schema live in
`sengi.metrics.robin`. Coefficient preparation stays in
`sengi.boundary.robin`. Select the node, leaf, feature, and score strategy
when constructing bound operations.

Custom Robin policies migrating from `RefinedNode` use
`ResumableFusedNode(visit, coarse, native=headers)`. Pass the same
`CoarseNode` as `coarse` so deferred nodes can resume from its admissible
score. The new Warp `visit` callback receives the box and current limit.
It runs the coarse test, then refines eligible nodes. A policy whose
refinement supplies only a lower bound can use the following callback body.

```python
score = coarse_bound(query, lower, upper, meta.node_bounds[node])
if score > best:
    return score, best, False, False
score = refine(query, tree, geometry, core, feature, meta, node)
return score, best, False, score < wp.inf
```

The four results are the node score, the updated limit, whether the
traversal can skip feature tests, and whether the node is eligible.
Declare the refinement's native headers in `headers`.

Declare custom radius accumulator and traversal states with
`sengi.warp.contracts.warp_struct` to validate their fields at bind time,
or build traversal states with `make_traversal_state`. A traversal state
declares `limit: wp.float32`, `failed: wp.bool`, and `stop: wp.bool`.
A radius accumulator state also declares `matched: wp.bool`. Plain
`warp.struct` states are supported. When using that decorator, callers
must ensure the state declares the required fields with these types.
Selected-result structs and structs returned by an accumulator's
`finish` callback can also use `warp.struct`.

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
through the primitive's hints. Angular selects flat leaves and hints that
nearest and kNN cache deferred bounds. Explicit `group_leaves` and
`cache_bounds` arguments override the corresponding hints. With packed
nodes, a radius count saves the deferred child's metadata when
`cache_bounds` is omitted or `False`. This default takes precedence over
the metric's radius cache hint. An explicit `cache_bounds=True` saves the
child's score and descends in score order. Metadata deferral descends in
child order. The count cap stays fixed, so an admitted child saved as
metadata can resume directly.

The `stack_capacity` a query needs depends on its schedule, tree, and
input. Different schedules can leave different numbers of children
deferred at the same point in the walk. A capacity that suffices in score
order can exhaust the stack in child order for the same query. Stack
exhaustion returns status `-1`.

Bounds callbacks receive the node index and tree during admission,
including when a metric declares node filters or refinements. Indexed
counts, any-hit and accumulation use the radius cache hint when
`cache_bounds` is omitted and recompute deferred bounds when the resolved
choice is false. An accumulator's update
callback may tighten its cap, so its indexed walk uses the current cap
when revisiting a deferred child. Every ray mode accepts `group_leaves`. First-hit rays
default to the primitive's hint. Other ray modes default to flat scheduling.

`NearestCallbacks` adapts an item evaluator and an AABB lower bound to this
interface. Its raw scores must be finite and nonnegative or the query fails.
Scores and caps use the callback's units.

```python
import warp as wp

from sengi import bvh, queries
from sengi.metrics.nearest import NearestCallbacks
from sengi.primitives.points.types import PointItem3
from sengi.primitives.points import Points3
from sengi.warp.contracts import warp_func

@warp_func
def evaluate(point: wp.vec3, item: PointItem3) -> tuple[wp.vec3, float]:
    return item.a, wp.length_sq(point - item.a)

@warp_func
def lower_bound(point: wp.vec3, lo: wp.vec3, hi: wp.vec3) -> float:
    delta = wp.max(wp.max(lo - point, wp.vec3(0.0)), point - hi)
    return wp.length_sq(delta)

primitive = Points3()
index = bvh.build(primitive, primitive.data([[0., 0., 0.], [2., 0., 0.]]))
query = queries.nearest.bind(index.spec, NearestCallbacks(evaluate, lower_bound))
point, squared_distance, original_id, status = query(index.data, [[1.5, 0., 0.]])
```

Declare device payloads flattened by JAX queries with
`sengi.warp.contracts.warp_struct`. This includes custom primitive
`data_type` structs and boundary metadata structs passed to array queries.
Sengi uses the recorded field names and types in declaration order when
building the array kernel. Binding raises `TypeError` if a payload flattened
by an array kernel was declared with `warp.struct` directly.
Use `warp_func` with concrete device annotations to retain callback
signatures in Python type checking.
See the [typed extension example](../tests/typing/warp_api/real_extension.py)
and [typing checks](../tests/typing/check_warp_api.py). For boundary
extensions, declare `BoundaryPreparationOps` and separately declare any
classification, sampling, feature, and Robin operations the primitive
supports. A silhouette feature record carries the feature index spec and
host and device readers for its feature ranges and references. A cone can
reject a node only if every feature within it fails the predicate declared
with the cone. Pass `predicate=` to `silhouette.bind` to supply a Warp
predicate with the selected metric's concrete query type. An explicit
predicate override disables the declared cone. To supply a custom predicate
with an admissible cone, declare both in a `ConePredicateFeatures` record.

### Calling from Warp kernels

A bound query exposes `query.device`. A nearest call in a kernel takes
`(point, cap, tree, geometry)` and returns the same four result fields as
the JAX call. Use the query's `device` callable in `wp.static(...)` and call
`configure_query_kernel(kernel, query)` from `sengi.warp.device` before
launch to configure native dependencies. Pass every bound query and traversal
policy the kernel uses, including those called indirectly. When editing the
module preamble, preserve the markers around Sengi's requirements so
reconfiguration can replace that block in place. A `TraversalPolicy`
from `make_traversal` supplies a device walk and state type. A `WeightedDescent`
from `make_weighted_descent` supplies a weighted root-to-leaf selection. Bound queries,
traversals and weighted descents expose their native requirements through the read-only
`build_options` attribute. The JAX array entry points use the query's stored
options to build their kernels. Nearest and kNN queries with a `result_policy`
and radius queries in `accumulate` mode bind device functions for use in your
own kernel. Silhouette and star-radius JAX calls share the underlying
nearest query's kernel and build requirements. The star-radius device wrapper
also declares its quiet NaN helper for caller-owned kernels. Arrays passed to device
queries, including fields of device payload structs and output buffers, must
be concrete Warp arrays on the launch device. Nonempty buffers must have
naturally aligned base addresses and dense C-order strides along axes with
more than one element. Convert external array interface objects to Warp arrays
before validation and launch with the same arrays.

The `Triangles3` FP32 region certificate requires round-to-nearest arithmetic
with gradual underflow. Compile caller-owned kernels that use this capability,
including through box classification, with fast math and flush-to-zero disabled.
Keep Warp's default `fast_math=False`. See the
[certificate error bounds](region_filter_numerics.md).

Use `validate_device_array(array, device=...)` for an individual buffer and
`validate_device_payload(value, struct_type, device=...)` for a host struct
value. Pass the launch device and the value's actual struct type. Declare the
payload and its nested structs with `sengi.warp.contracts.warp_struct` and set
every array field to a buffer of its declared type. The individual array
validator checks the array's own storage. For an array of structs containing
buffer fields, use `pack_device_payload_array(values, struct_type, device=...)`
to check the member buffers before Warp packs the descriptors. Packing through
`wp.array` requires fields that Warp can represent as a NumPy structured dtype.
These helpers are in `sengi.warp.arrays`. Keep the arrays and embedded member
buffers alive through execution. Their storage must cover the declared extents
and the query's accesses. For kNN and every other device query, the storage
written by a call must be disjoint across outputs and across concurrent calls.
Output writes must avoid any input storage still in use.

Use `validate_device_tree(tree, device=...)` from `sengi.bvh.device_tree` for
caller-owned trees. The six node arrays must have the same node count.
`packed_nodes` must have shape `(node_count, 2)` and a 16-byte aligned base
address when nonempty. The JAX entry points check the six node array shapes
and require `packed_nodes` of shape `(node_count, 2, 4)` and a one-dimensional
`prim_ids` array before FFI dispatch. In either representation, tree contents
must follow the packed BVH layout and agree with the associated geometry and
primitive IDs, with one ID per leaf-ordered primitive.

For the ray all-hit device call, use
`sengi.queries.rays.validate_all_hit_outputs(times, faces, counts, statuses, device=...)`
before launching. The float32 `times` and int32 `faces` buffers must share the
same `(rows, capacity)` shape. The `counts` and `statuses` buffers are
one-dimensional int32 arrays. Preflight rejects overlapping output buffers.
The caller must pass a zero-based `row` in
bounds for all four outputs and ensure concurrent calls write disjoint rows.

For kNN in a caller-owned Warp kernel, call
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
