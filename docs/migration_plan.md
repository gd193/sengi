# Architecture migration plan

This plan moves Sengi from its current state to the architecture in
`AGENTS.md`. The release is 0.5.1. It includes public API breaks, and the
release notes list each one. No compatibility aliases are kept. The owner
accepts large changes whenever they improve the design.

## Decisions (owner, 2026-11-29)

**Capabilities**
- Capabilities are type classes. A capability is a protocol extending
  `PrimitiveSpec`, plus a frozen, hashable instance record with no optional
  `None` operations. A record's `native` header field is metadata and may be
  `None`. A capability is absent, never `None`.
- One resolver in `warp/contracts.py` resolves capabilities through typed
  descriptors, never attribute-name strings. Binders type the
  implicit-instance and explicit-instance forms (AGENTS.md invariant 2).
- `PrimitiveSpec` becomes `space`, `data_type`, `item_type`, `load`,
  `bounds_of_item`, `bounds`, and `pack`. The space record replaces
  `dimension` and `point_type`. `IndexData.spec` is deleted; callers use
  `index.spec`.
- Boundary capabilities are generic in the metric. Boundary code never tests
  for a concrete metric. Robin bounds come from a `RobinMetric` protocol
  (`bind_robin(primitive)`). `Euclidean` implements it, and metrics without
  it, such as `Angular`, are rejected by the type checker and at bind time.
- `BoundaryAdapter` splits into separate capabilities (classification,
  sampling measure, Robin geometry, silhouette features) and covers
  preparation, core packing, and connectivity. `RayOps` splits into
  single-hit intersection and stateful multi-hit iteration.
- Host constructors (`data`, `indexed`) are ordinary methods on primitive
  classes, not capabilities.

**Metrics**
- Every metric is fused. Nearest, kNN, and radius call one metric interface
  through one leaf loop each (invariant 7).
- Only fast paths exist. Each primitive implements each capability once.
- Triangle scoring is float32 in every query family, including kNN, radius,
  and the closest-point routine in `triangle_robin.h`.

**Primitives**
- There is no built-in versus external distinction. Every primitive is a
  frozen dataclass class implementing the protocols.
- Primitives are concrete 2D and 3D classes, called as `Points2()`.
  Statically declared generic bases are specialized per space.
- The primitive set:
  - 2D: `Points2`, `Segments2`, `Discs2` (filled discs)
  - 3D: `Points3`, `Segments3`, `Triangles3`, `Quads3`, `PlanarQuads3`,
    `SilhouetteEdges3`
- `Quads3` is a true quad: the bilinear patch through its four corners, with
  no triangulation.
- `PlanarQuads3` implements the same capabilities as `Triangles3`, for
  convex planar quadrilaterals.

**Package structure**
- Shared geometry infrastructure and shared math headers move into
  `geometry/`. Concrete payload and item types move into their primitive
  modules. `SilhouetteEdges` moves into `primitives/`.
- Package import cycles are removed, and C++ `#include` paths follow the
  same rules. The cycle baseline in `tests/test_architecture.py` ends empty.
- `kd/` and `octree/` are experimental and out of scope.

**Process**
- Agents stop and wait for owner approval before introducing a new
  abstraction or changing a contract. Phases 5, 6, 7, and 10 start with a
  short proposal.
- Every compiler option change is reported to the owner with benchmark
  evidence.

**Speed**
- The speed target is parity with cuBQL and FCPW. A regression is an
  increase in median time larger than max(2 × MAD, 3%) of the baseline
  median, confirmed across 3 independent benchmark runs. It applies to every
  affected case, including unchecked ones, and to uncached build time.

## Phase gates (every phase)

- Full GPU pytest suite with `/system/apps/userenv/volkmann/jax_env/bin/python`.
- `python tests/typing/check_warp_api.py <pyright>`.
- `tests/test_architecture.py`, with baselines only shrinking. Review every
  added probe, dependency, and `#include` individually.
- Search source, stubs, tests, examples, benchmarks, packaging, and usage
  documentation for retired interfaces. Update the migration-status prose in
  AGENTS.md and this plan in the same change.
- Update, for every changed interface:
  - `docs/warp_bvh.md`, `.pyi` stubs, and `pyrightconfig.json` (modules
    that are strictly typed today stay strictly typed after they move)
  - the typing fixtures
  - `benchmarks/adapters/sengi.py` and `benchmarks/adapters/sah_cache.py`,
    including its builder-version inputs
  - the README
- **Kernel inspection.** After each phase, a review agent compares the
  generated Warp CUDA source and PTX of representative bound queries against
  the previous phase's commit. The set covers nearest, kNN, radius, rays,
  region, and the boundary queries, for every built-in primitive in each
  dimension. The agent reports red flags:
  - higher register counts, local-memory spills, or stack frame growth
  - extra global loads or stores per item
  - new branches or loops in leaf loops
  - indirect or non-inlined calls across interface boundaries
  - extra item evaluations, or lost fusion
  - changed float precision or changed compiler options

  Each red flag needs an explanation or a fix before the phase is
  committed. Phases that should not change generated code must show
  identical code up to names. No per-phase speed benchmark runs.

## Benchmarks

Speed is measured end to end once, after all phases, and again for the
release (see "Release 0.5.1"). The final run is interleaved with the phase 1
baseline commit fd061d1 on the same GPU, so machine load affects both
equally. During the migration, the kernel inspection gate replaces
per-phase benchmarks.

`benchmarks.adapters.native.support` is the authoritative list of cases
that cuBQL or FCPW support. The parity gate covers every affected case it
accepts. All other cases are compared against Sengi's own baseline and
reported as unchecked.

The baseline runs:
- the supported triangle rows on Bunny and Armadillo at every mesh tier
- point kNN on the configured `point_knn` geometries and sizes
- unchecked workloads on their declared fixtures
- uncached SAH `build_ms` (bypassing the SAH cache)

It keeps per-run samples, the median, and MAD.

## Phases

### 0. Guardrails (done)

AGENTS.md and `tests/test_architecture.py`, with violation and cycle
baselines.

### 1. Native headers for device-only queries (implemented)

- Every bound query stores its native `build_options`, computed at bind time
  from the primitive and every native provider. `cache_query` fingerprints
  the headers listed there.
- `ArrayQuery` adds the launchable kernel for queries with a JAX entry point.
  Device-only queries (`RadiusReduction`, `SelectedNearestQuery`,
  `SelectedKnnQuery`) are bound through `bind_device_query`, which compiles
  no kernel.
- `configure_query_kernel` merges the `build_options` of every bound query
  and traversal passed to it. `TraversalPolicy` supplies its traversal
  headers and stack options without a kernel.
- `_device_kernel` and the traversal placeholder kernel are deleted.
- `SilhouetteQuery` and `StarRadiusQuery` are bound queries that share the
  build options of the query they wrap. The silhouette metric wrapper and
  `robin_radius` carry the native headers of their metric and policy.
- Tests cover provider completeness, binding without kernel creation,
  standalone traversal kernels on CPU and CUDA, and rebinding plus
  reconfiguring a caller-owned kernel after a transitive header edit.

### Baseline measurement (after phase 1, before any other device change)

Run the baseline defined above with 3 independent runs.

### 2. Shared geometry infrastructure into `geometry/` (implemented)

- Create `geometry/` with public modules:
  - primitive-neutral host validation and packing from
    `primitives/packing.py`
  - box math from `primitives/geometry.py` (`boxes_overlap`)
  - coordinate embedding later moved into `geometry/space.py` in phase 5
  - `geometry/native/` for math headers shared by more than one package or
    primitive: `segment_distance.h`, `determinant.h`, the rounding header,
    and the box-distance header
- Move the primitive-specific code into its primitive module:
  - segment packing and empty-index padding from `packing.py`
  - triangle edge and frame packing from `packing.py`
  - the concrete types from `primitives/data.py` and `items.py`
  - the per-primitive region tests from `primitives/region.py`, which
    otherwise create circular imports
  - crossing predicates in `primitives/triangles/native/triangle_crossing.h`
    and `primitives/triangles/triangle_frames.py`
  - boundary operations in `primitives/segments/boundary.py` and
    `primitives/triangles/boundary.py`
  - primitive-owned headers in `primitives/segments/native/` and
    `primitives/triangles/native/`
- Dissolve `primitives/device.py`'s `item_functions(kind: str, ...)`. Each
  primitive defines its own `load` and `bounds_of_item`.
- Move `boundary/silhouette_edges.py` and its types into `primitives/`.
- Delete `Primitive.payload_type`, which is never read.
- Update the checker:
  - every module in `primitives/` except `spec.py` is a primitive module;
    remove the registration lists and `SHARED_TYPE_MODULES`
  - generic code may import `geometry/`
  - add a rule that `#include` paths in `native/` headers follow the
    package dependency rules
- Migrate `benchmarks/adapters/sah_cache.py`, which imported
  `primitives.packing` and now fingerprints `geometry/packing.py` and the
  owning primitive's modules.
- The shared modules are `geometry/packing.py`, `geometry/boxes.py`, and
  the coordinate embedding operations now in `geometry/space.py`.
  Each of the four built-in primitives owns a `types.py` with its strictly
  checked host payload, device data, and item declarations. Its region
  tests and load and bounds operations live with its constructor. The
  SAH builder version hashes the shared packing, the corresponding primitive
  and its types, and the triangle frame packing code for triangle builds.
- Interleaved GPU timings of the cases flagged by an uncontrolled run (Bunny
  1.3M rays, sphere boundary sampling) matched fd061d1.

### 3. Remove package import cycles (implemented)

- Query binders supply `DeviceTree` to `bind_query` and
  `ArrayQuery.launch`. Traversal owns the stack ABI and header options in
  `bvh/traversal/abi.py`, using `STACK_CAPACITY` from `bvh/device_tree.py`.
  Traversal converts its header declaration with `NativeHeaders.to_build_options()`.
  Array and device-only binders use header utilities from `sengi.util.headers`.
  Caller-owned kernels receive them through bound queries and
  `TraversalPolicy.build_options`.
- `boundary.prepare.prepare_boundary` validates the source and prepares
  metadata over the packed index. `bvh.build` returns `Index[P, GeometryT]`
  with the concrete primitive type and the source argument's type. Python
  typing cannot express the relationship between the independently inferred
  types in this signature.
- `ClassificationOps` moved from `queries.domain` to
  `boundary.classification`, and `RobinOps` moved from `queries.robin_radius`
  to `boundary.robin`, with no aliases.
- The checker requires an acyclic package graph across Python source, typing
  stubs, and native includes. `CYCLE_EDGE_BASELINE` is empty.

### 4. Ray spilling rule (implemented)

All ray modes use Warp's default, with `enable_cuda_smem_spilling`
disabled. This removes the compiler gate based on launch dimensions and
intersection callback identity, and the now unused `kernel_options`
forwarding in `array_kernel` and `bind_query`. None of the ray kernels spill
registers on sm_86 with CUDA 13.4: the SASS of every ray mode is
byte-identical with and without the option, so the pragma had no effect.
Register, stack, and spill counts are unchanged (triangle first-hit: 70
registers, 512 bytes of stack, no spills).

Three interleaved ON/OFF pairs on an RTX 3090 covered first, any, count, and all
hits on both Bunny and Armadillo at 328k and 1.3m triangles. None of the 16
cases exceeded max(2 × MAD, 3% of the OFF median) in the same direction in
all three pairs. Count and all exercised the exclusion-enabled kernels with
the no-exclusion sentinel.

### 5. Space records (implemented)

Proposal approved by the owner on 2026-11-29
(`sengi-assets/proposals/phase5-space-records.md`), with three amendments:

- Each space supplies complete `ray_box` and `forward_ray_box` strategies.
  `Space2` uses the direct two-axis slab test for both. `Space3` uses the
  direct interval test for general rays and a prepared inverse-direction
  test with a division fallback for first hits. The strategy records pass
  typed geometry operations to the binder in `queries/rays.py`, which
  owns the context, traversal callbacks, and whole-ray fallback.
- The two box score operations are `box_score` and
  `conservative_box_score`. Both 2D operations use the directed score
  so Euclidean item and slot evaluation get the conservative 2D bound
  through their existing bind paths. The existing 3D arithmetic and
  operation order are preserved.
- Compare SAH and LBVH payloads bitwise against phase 4 for Bunny,
  Armadillo, planar and collinear 3D inputs, and 2D points and segments.
  The final end-to-end run covers build timing.

- Define a structural `SpaceSpec` protocol in `warp/contracts.py`. This
  keeps `warp` free of `geometry` imports.
- Add `geometry/space.py` with `Space2` and `Space3` implementing
  `SpaceSpec`.
- `PrimitiveSpec` gains `space` and drops `dimension` and `point_type`.
  Migrate every reader, every primitive including the test quad and the
  boundary feature primitive, the typing fixtures, and the documentation.
- Inventory every dimension-dependent operation by owner and execution
  stage, and migrate it:
  - embedding bounds in node boxes (`bvh/device_tree.py`)
  - the SAH surface measure, including the collinear 3D fallback to the
    perimeter (`geometry/surface.py`, shared by the Warp-free host builder)
  - ray preparation and embedding of origin and direction
    (`geometry/space.py`, with `Ray` in `warp/contracts.py`)
  - native `ray_box<D>`, `divide_ray_box<D>`, and `ray_interval` (`geometry/native/rays.h`)
  - slab operation records (`warp/contracts.py` and `geometry/space.py`)
    and traversal composition (`queries/rays.py`)
  - directed box scores (`geometry/native/box_distance.h`), selected
    through the space by the Euclidean metric
  - the viewpoint embedding of the Euclidean metric
  - the dimension branches of the Angular metric (`metrics/nearest.py`,
    `metrics/native/angular.h`)
  - point embedding in `queries/region.py` and `queries/overlap.py`
  - the dimension loops in `queries/classification.py` and
    `queries/boundary_sample.py`
  - the 2D path, `robin_bounds`, and `len(Vec())` in `boundary/indexed.py`
- Reading `space.dimension` for host array-shape validation is allowed.
- Include the space's point embedding and SAH measure, and
  `geometry/surface.py`, in the SAH cache's builder version.
Verification against phase 4:

- The full suite passed 760 tests on CUDA GPU 0. The architecture checker
  passed with the stale point-type identity baseline entry removed.
  Strict typing produced zero valid-fixture diagnostics and all 112
  expected negative diagnostics.
- SAH and LBVH matched all nine payload fields, including packed nodes,
  byte for byte in all 16 cases. The fixtures covered Bunny and Armadillo
  at 81,920 triangles, 2D points and segments, and planar and
  axis-aligned collinear 3D points.
- On sm_86 with Warp 1.18.0 and CUDA 13.4, the standard comparison against
  the phase 4 report found identical normalized PTX for 52 of 69 compiled
  cases. The extended comparison against `a97d60b` found identical PTX
  for 54 of 78 cases, including every ray mode and both exclusion-enabled
  first-hit cases. The generated CUDA reflects the moved helpers and
  native includes.
- Directed rounding changes nearest, both kNN outputs, and radius
  any, count, and accumulation for 2D points and segments. It also
  changes planar silhouette, both star-radius entry points, and Robin,
  which reuse a 2D Euclidean bound. CUDA subtracts toward zero, then
  rounds the square and fused accumulation down. The 2D implementation
  uses the first two axes of the shared native routine. In the singleton
  box regression, nearest rounding gives 16,777,218 and the directed
  bound gives 16,777,216 for the exact score 16,777,217.5625. The 3D
  analogue returns the same directed bound.
- Points2 nearest and radius accumulation and Segments2 radius any use one
  additional register each. Segments2 Robin uses two additional registers.
  Segments2 nearest uses five fewer registers. Its revised compilation has
  106 fewer FP32 instructions, ten fewer global loads, and twelve fewer
  branches, all in control-flow cycles. Its bound query selects the same
  traversal and item evaluator. The other affected 2D kernels retain their
  instruction counts. No case adds spills, stack space, or non-inlined
  calls.
- Seven Angular cases have FP64 instruction rescheduling or register
  renaming after moving the coordinate conversions. Triangle Robin moves
  one integer increment earlier in its block. Per-block opcodes and
  branch targets, resource metrics, and instruction counts match for these
  eight cases. Both raw comparisons flag register, branch, or FP64 text
  changes. Reports are under `sengi-assets/kernel-inspect/phase5/`.

### 6. Fused metric interface and traversal hints (implemented)

The owner approved traversal hints on the bound metric pair on 2026-11-30.
Score query binders use these defaults and honor explicit traversal options.

This lands before the capability classes, so every primitive is written once
against the final metric contract.

Proposal approved by the owner on 2026-11-29
(`sengi-assets/proposals/phase6-fused-metric.md`), approval points 1–6 as
recommended, with these decisions:

- No per-phase timing gate. The implementation passes kernel inspection (no
  spills, no extra item evaluations, nearest registers no higher than phase
  5), and timing is measured end to end.
- Raw `NearestCallbacks` scores must be finite and nonnegative; invalid
  scores fail. This public extension change goes into the 0.5.1 release
  notes.
- `IndexSpec` and query binders accept a device-facing view of
  `PrimitiveSpec` (space, data and item types, load, item bounds);
  `bvh.build` keeps requiring the full protocol.
- The traversal hint default resolver lives in `warp/contracts.py` next to
  the capability resolver. No other code probes for hints.

The proposal had to specify:

- **Interface.** The interface operations, and which score type is used for
  bounds and limits.
- **Rejection and failure.** How a rejected candidate differs from a
  failure. Today kNN treats negative scores as failure, radius accepts them
  as matches, and the fused triangle routine uses them for rejection.
- **Node pruning.** How data-aware node pruning (`node_filter`,
  `node_bound_with_data`) and deferred bound restore compose with the
  metric.
- **Loaded items.** How predicates (such as the silhouette predicate) and
  result policies reuse a loaded item without loading it twice.
  `item_type` joins `PrimitiveSpec`.
- **Candidate storage.**
  - kNN without points stores no candidate.
  - kNN with points or results stores a slot or point, chosen so that large
    `k` causes no register spill.
  - Nearest stores what keeps parity.
- **Limits.**
  - kNN uses the query cap until it holds `k` candidates, then tightens to
    the worst retained score.
  - Radius accumulation passes every accepted item to `update` and honors
    the accumulator's stop.
  - Radius count and any need no point.
- **Hint record.** The hint record that replaces `point_bounds`,
  `group_leaves`, and `cache_nearest_bounds`. Query `bind` arguments
  override it.

Implementation, on today's primitive structure:

- Interim step: the triangle's three Euclidean fields (`closest_euclidean`,
  `score_euclidean_at`, `closest_euclidean_at`) and `bind_fused_euclidean`
  become one Euclidean field holding the fused routine. Delete the identity
  chain in `triangles.py`. This shrinks the existing `Primitive` debt that
  phase 7 removes.
- Every metric's `bind` returns the fused interface:
  - Euclidean
  - Angular
  - item-level callbacks (`NearestCallbacks`), through the adapter
  - the silhouette wrapper around a metric (`queries/silhouette.py`)
- The silhouette predicate stays a composable predicate.
- Migrate the consumers:
  - the predicate and result-policy binders
  - `queries/output.py`
  - `robin_bounds` in `boundary/indexed.py`
  - the boundary feature primitive
  - `benchmarks/adapters/sengi.py`, which stops reading `ops.closest` and
    `primitive.point_bounds`
- Triangles use the float32 fused routine for every family.
  `triangle_robin.h` switches to the float32 closest-point routine.
- Delete everything this replaces:
  - `FusedNearestOps`
  - `NearestOps` and its `score_at`, `point_at`, and `bind_fused` fields
  - the second leaf loop in `nearest.py`
  - the `defer_point` branches in `nearest.py` and `radius.py`
  - the `score_at` branches in `knn.py` and the `point_at` branches in
    `queries/output.py`
  - the `ops == bound` comparison
  - the triangle-frame code (`triangle_frames.py`, the `.frame` fields, and
    the frame and float64 routines in `triangle_distance.h`), keeping
    `TriangleFloatPair` and `triangle_float_sum`, which the float32 helpers
    use
  - the `FloatOnly = false` branch of `box_distance.h`
  - the old hint fields
- Update the benchmark precision labels for triangle kNN, radius, and Robin
  to float32.
- Tests:
  - ties and values exactly at closed caps for every family
  - a partially filled kNN result
  - an accumulator that consumes the point and stops
  - analytic and oracle checks per primitive
  - a result policy on a primitive without built-in fast routines
- Kernel inspection must show the fused triangle routine inlined in the
  nearest, kNN, and radius leaf loops, with no extra item evaluation, and
  register counts no higher than phase 5 for nearest. Speed is measured in
  the final end-to-end run.

The full suite passed on GPU 0 (772 tests), the architecture checker passed
(10 tests), and strict typing matched all 130 expected negative diagnostics.
The GPU inspector compiled 82 cases across 80 unique entries on GPU 0,
with zero spills. Default nearest register and stack counts match phase 5.
The `triangles3/nearest_custom` specialization uses 93 registers, up from
91 in phase 5, with the same 256-byte stack. Its float32 projection in
`triangle_distance.h` selects the two shortest edges in the max norm for
the normal calculation. This reduces cancellation and preserves the
existing thin-triangle oracle tolerance. Triangle nearest, kNN, and radius
inline the shared float32 evaluator, with one geometry load per candidate
and retained winner payloads. Timing is part of the end-to-end gate.
The verification commands, per-kernel comparisons, and release notes are in
`sengi-assets/kernel-inspect/phase6/implementation-report.md`.

### 7. Capabilities and per-dimension primitive classes

Proposal approved by the owner on 2026-11-30. Quads3 lands only after the
precision proof, closed-cap and ray behavior, and practical GPU cost gates
pass. Otherwise phase 7 ends after sub-commit 3 and Quads3 is follow-up work.
Exact box intersection and area sampling for bilinear quads are deferred.

Sub-commit 1 migrates the existing primitives and consumers. It replaces
the descriptor hierarchy and boundary adapter, types the implicit and
explicit capability forms, and threads one `IndexSpec` through each build.
The existing geometry support is exercised through the public binders and
the foreign extension tests.

Verification passed 883 tests and all 14 architecture checks. Strict Pyright
reported zero valid diagnostics and 215 expected negative diagnostics.
Of 103 compiled cases, 88 match the normalized CUDA and 101 match the
normalized PTX from `e972b10`. The owner accepted the two Robin PTX differences
and the two device star-radius CUDA-only differences. All 103 normalized CUDA
and PTX outputs match the sixth-round candidate. The focused GPU timings for
the accepted kernels found no regression under the three-run threshold.

Sub-commit 2 adds `Discs2`. Typed Warp functions implement the Euclidean,
single-ray, and exact region records in `primitives/discs/`. The primitive
reuses Space2 embedding and directed scores. Its reported projection lies
in the outward-rounded item box, so the same score arithmetic makes a
containing node's bound admissible. Region and ray predicates filter in
binary32 and widen when needed. Both use
error-free expansions for ambiguous binary64 results. Ray events use the
first occupied parameter, including closed interval endpoints and interior
starts.

Verification passed 910 tests, all 14 architecture checks, and strict
Pyright with zero valid diagnostics and 227 expected negative diagnostics.
The 2D oracles run on SAH and LBVH through public JAX binds and configured
Warp device kernels. All 103 existing bindings match the normalized CUDA
and PTX from `1c96d53`. All 12 disc kernels assemble without spills. The
highest disc-to-segment timing ratio was 1.99× across the three GPU trials.
The resource inventory, timings, and comparisons are in
`sengi-assets/kernel-inspect/phase7-2/report.md`.

Sub-commit 3 adds indexed `PlanarQuads3` in `primitives/planar_quads/`.
It uses the existing Euclidean, single-ray, exact region and indexed
boundary interfaces. Planarity and cyclic convexity are validated on packed
float32 vertices. The four external edges supply topology and silhouette
features. Robin supplies four vertex witnesses to the existing flat-surface
metric templates. The widened quad projection certifies edge sides before
selecting the plane projection or the closest boundary point. The sampling
diagonal partitions the face by area.

Verification passed 936 tests, including all 14 architecture checks.
Strict Pyright reported zero valid diagnostics and 230 expected negative
diagnostics. All 115 existing configurations match the normalized PTX
from `75d1522`, including triangle Robin. This covers the 94 query
configurations and 21 supplemental score configurations. The 19 new
quad configurations assembled without spills. Three independent GPU
runs per mesh compare quads with their diagonal splits on Bunny,
Armadillo, and the sheared cube. The numerical derivations, timings,
and resource inventory are in `sengi-assets/kernel-inspect/phase7-3/report.md`.

The proposal also covers:
- the protocol list and attribute names
- the typed capability descriptors used by the resolver
- the boundary split, including who owns source preparation, core packing,
  feature construction, connectivity, and sampling weights, and how a
  sampling-only primitive and an explicit instance reach preparation and
  query binding
- `RobinOps` node, leaf, feature, and score strategies
- the `Quads3` methods listed below

Implementation:

- Add the capability resolver in `warp/contracts.py`, and delete
  `resolve_boundary_adapter` and `resolve_boundary_policy` in the same change.
- Capability protocols with frozen, hashable instance records:
  - Euclidean (the fused form from phase 6)
  - single-hit ray intersection, and stateful multi-hit ray iteration
  - exact region tests
  - boundary classification, sampling measure (with weight selection as a
    required host operation), Robin geometry, and silhouette features,
    generic in the metric
  - segment endpoints (Angular metric)
  - adjacent normals (silhouette predicate)
- Add the `RobinMetric` protocol (`bind_robin(primitive)`). `Euclidean`
  implements it. Replace the concrete-metric dispatch in
  `queries/robin_radius.py` (`isinstance` and `type(...) is Euclidean`, and
  the `getattr` of `bind_robin`). Migrate the external Robin metric test,
  and keep a test that `Angular` is rejected statically and at bind time.
- Replace the boundary connectivity probes (`getattr(data, "indices")`,
  `hasattr(geometry, "indices")`) with the declared connectivity from the
  split. Keep the source-vertex aliasing that avoids storing connectivity
  twice.
- Typing:
  - parameterized metric and predicate protocols
  - implicit and explicit binder forms for each result form
  - delete `IndexData.spec`
  - an invalid fixture and a runtime `TypeError` test for each capability
- Write every primitive once, as a statically declared frozen dataclass
  class over a generic base and its space:
  - `Points2`, `Points3`, `Segments2`, `Segments3`, `Triangles3`
  - `PlanarQuads3`: convex planar quadrilaterals with the full capability
    set of `Triangles3`. Validation requires exact coplanarity and strictly
    convex cyclic turns on the packed float32 corners. The foreign test
    quad continues to exercise external native headers.
  - `Quads3`: bilinear patches. The proposal covers:
    - which capabilities it provides, each with an exact or provably bounded
      method
    - ray intersection (Reshetov, Ray Tracing Gems 2019, as in pbrt-v4)
    - the closest-point solver, with a proven float32 error bound
    - its benchmark cost against `PlanarQuads3` and two triangles
  - `Discs2`: filled discs with a center and radius per item. It implements
    Euclidean distance (zero inside), rays, and region with typed Warp
    geometry functions. A ray that starts inside hits at its start parameter.
  - `SilhouetteEdges3`
  - the boundary feature primitive in `boundary/indexed.py`
- `data` and `indexed` become ordinary methods.
- Delete `primitives/spec.py` (`Primitive`, `ArrayPrimitive`,
  `IndexedBoundaryPrimitive`, `ArrayBoundaryPrimitive`).
- Migrate the constructors: `Points(dim)`, `Segments(dim)`, and
  `Triangles()` have about 189 call sites in src, tests, benchmarks, docs,
  and the README.
- `benchmarks/adapters/sengi.py` checks capabilities through the protocols,
  and `sah_cache.py` stops reading `primitive.name`.
- Replace `tests/primitives/test_warp_external_quad.py` with an
  extension-mechanism test that uses a separately importable fixture
  package. It covers foreign `NativeHeaders`, edits to transitive headers,
  rebinding, and reconfiguring the same caller-owned kernel.
- Genericity tests: two distinct layouts per consumer and dimension, with
  test primitives whose field names differ from the primitive they are
  paired with.
- Disc tests cover closed contacts, interior points, tangency and nearby
  misses, zero-radius discs, and exact high-precision oracles.
- Kernel inspection.

### 8. Probe cleanup and remaining pre-existing violations

Implemented after phase 6.

- Native header collection requires the structural `NativeHeaderProvider`
  protocol. Each provider declares `native` explicitly and supplies
  `NativeHeaders` or `None`. Declarations reach the shared build-option
  merger and `cache_query` fingerprinting.
- Metric, predicate and Robin inputs use their declared policy protocols.
  Metric binders require `MetricOps` results, including for silhouette
  queries. Device callbacks are checked as Warp functions. Launch payloads,
  traversal states, selected results, radius states and Robin metadata use
  Warp's struct-type check. Robin metadata defaults apply only to `None`.
- Tree validation reads the builder's `BVHPayload.root` directly and uses
  the packed `TreeData` layout's implicit root zero. Indexed boundary
  packing reads its declared host connectivity and reuses shared packed
  arrays. Removed the SAH growth path because its preallocation covers the
  maximum of `2n - 1` nodes for `n` references without duplication.
- `BoundQuery.describe()` reports the primitive class name. The architecture
  checker covers comparisons on `__name__`. `overlap.bind` passes normalized
  arguments to its cached factory.

Phase 7 removes the remaining primitive capability probes and replaces
boundary adapter policy lookup.

Verification on GPU 0 passed with 782 tests and two Warp ctypes deprecation
warnings. The architecture checker passed all 10 tests with 11 baseline
entries removed. Pyright reported zero valid-contract diagnostics and all
132 expected negative diagnostics.

The kernel comparison against `phase6/final/report.json` matched all 82
compiled cases across 80 unique entries. Normalized CUDA and PTX, fixture
statuses, compiler options and resource counts matched. The 45 unsupported
bindings produced identical errors. The reports are under
`sengi-assets/kernel-inspect/phase8/final/`.

### 9. Private cross-package access

Implemented after phase 8.

- JAX query preparation uses `jax.ffi.flatten_vector_queries`. The ray
  family uses it in its own host input preparation for origins, directions,
  interval bounds, and excluded IDs.
- BVH payloads expose `bvh.device_tree.IndexSchema` through `TreeData.schema`
  and validate topology through `bvh.tree.validate_tree`.
  `bvh.device_tree.pack_built_tree` checks builder output against the
  primitive bounds before packing. Both builder files already contribute
  to the SAH cache version.
- Adapter consumers call `boundary.data.resolve_boundary_policy`.
  Callback validation moved to `warp.contracts.validate_warp_callbacks`
  and reuses `as_warp_function`. Array binders pass `check_batch` to
  `warp.launch.bind_query`.
- The checker rejects statically attributable private imports, attributes,
  and keyword arguments at the Sengi package boundaries. It covers Python
  source and stubs plus test and benchmark consumers, with zero baseline
  entries. Same-package access, dunder names, and the public NamedTuple
  attributes are allowed. `kd/` and `octree/` are excluded.
  The checker follows imported module and symbol references, simple aliases,
  annotated receivers, and directly resolved Sengi constructors. It cannot
  generally resolve inferred member types, factory results, inherited access
  through subclasses, union or optional annotations, dynamic imports,
  reflective access, re-export ownership, or forwarded `**kwargs`.

The full suite on GPU 0 passed all 787 tests with two Warp ctypes
deprecation warnings. The architecture checker passed all 14 tests.
Pyright reported zero valid-contract diagnostics and all 134 expected
negative diagnostics.

The kernel inspection against `phase8/final/report.json` matched normalized
CUDA and PTX, compiler options, resource counts, and fixture statuses for
all 82 compiled cases across 80 unique entries. The 45 unsupported
bindings returned identical errors. Reports are under
`sengi-assets/kernel-inspect/phase9/`.

### 10. Weighted descent into the traversal engine

Boundary sampling uses `bvh.traversal.weighted.make_weighted_descent` for
root-to-leaf selection over the packed node layout. The sampler prepares
subtree weights and supplies the region predicate, then selects and samples
a primitive in the returned leaf. Verify output identity, inspect generated
array and caller-owned kernels, and run the focused three-pair FCPW
comparison and the full-suite wall-time gate.

### Release 0.5.1

- Bump the version in `pyproject.toml`, `recipe/recipe.yaml`, and the
  README install line.
- Final end-to-end speed test: 3 full-suite runs of the release candidate,
  interleaved with 3 runs of the phase 1 baseline commit fd061d1 on the same
  GPU of a lab RTX 3090, with prepared assets and reference binaries. Every
  mesh tier must be present, each run must finish within 20 minutes, and the
  speed rule in AGENTS.md applies, including uncached build time. The
  baseline shows the 26 known reference-defect mismatches recorded in
  `sengi-assets/baseline-phase1-fd061d1/mismatch-classification.csv`. The
  release candidate reports the 23 that remain as `xfail` and exits 0.
- The release notes list:
  - **API breaks:**
    - per-dimension primitive classes
    - `space` replacing `dimension` and `point_type` on `PrimitiveSpec`
    - capability records instead of `Primitive` fields
    - the split boundary and ray capabilities, and `RobinMetric`
    - `MetricOps` replaces the previous metric records. Primitive extensions
      declare `item_type` and `EuclideanOps` for Euclidean queries.
    - `NearestCallbacks` rejects negative and nonfinite evaluated scores
      with query failure.
    - Bound metrics supply `TraversalHints` for the metric and primitive
      pair. Explicit query options override the defaults.
    - `IndexData.spec` removed
    - `prepare_boundary` moved to `sengi.boundary.prepare`
    - `ClassificationOps` moved to `sengi.boundary.classification`, and
      `RobinOps` to `sengi.metrics.robin`
    - moved modules: `primitives.data`, `items`, `packing`, `geometry`,
      `device`, `region`, `spec`, and `boundary.silhouette_edges`
  - **Behaviour changes:** float32 triangle scoring for kNN, radius, and
    Robin.
  - **New primitives:** `PlanarQuads3`, `Discs2`. Bilinear `Quads3` is
    deferred after failing its cost gate.
- The release notes are in `CHANGELOG.md`.
