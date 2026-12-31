# Architecture

Sengi is a primitive-generic spatial index library. One binary BVH layout and
one traversal engine serve every primitive and every query family. Warp
compiles each query separately for its primitive, metric, and policy. Agents
writing or reviewing code must keep this design. A change that fits the
architecture is better than a smaller change that works around it.

## Two stages

Python is the compile-time stage. It plays the role that C++ templates play
in libraries such as cuBQL. Primitives, capabilities, metrics, policies, and
queries are generic Python values. At trace time, `bind` composes them with
`wp.static(...)` into one specialized Warp kernel per combination. The CUDA
compiler sees only that result. Genericity is a requirement at the Python
level, and speed is a requirement at the CUDA level. A design that gets one by
giving up the other is wrong.

- **Abstractions are zero-cost after specialization.** For each
  combination, the generated kernel must be as fast as a hand-fused kernel.
  It must not add runtime dispatch, mode flags, extra state fields,
  redundant loads, or extra item evaluations that exist only because of the
  abstraction. Interface boundaries are resolved at trace time, so the
  compiler can inline and fuse across them.
- **Speed is won inside the abstraction.** Every primitive implements each
  of its capabilities once, and that implementation is fast. The generic
  binders compose it into the kernel. There are no slow general paths, no
  fallbacks beside a fast path, and no hand-written special-case kernels or
  query branches.
- **The speed target is parity with cuBQL and FCPW** on real meshes. The
  benchmark suite measures it as `sengi_over_reference`, the Sengi median
  divided by the reference median. A value of at most 1.0 means parity or
  better. A change to a query hot path must not worsen that ratio on Bunny or
  Armadillo, for any case that cuBQL or FCPW supports according to
  `benchmarks.adapters.native.support`. It also must not regress Sengi's own
  median on any affected case, including points, segments, unchecked
  queries, and uncached build time. A regression is an increase in median
  time larger than max(2 × MAD, 3%) of the recorded baseline median,
  confirmed across 3 independent benchmark runs. A run's internal
  `--repeats` samples do not count as separate runs. Cases without a GPU
  reference are still checked against the baseline and reported as
  unchecked. An
  abstraction that slows the generated code is a defect, even when the
  Python-level design is cleaner.

## Roles

Each piece of code plays one of three roles. Know which role a file plays
before editing it.

- **Contracts and infrastructure** define shared types and machinery.
  Examples are `warp/contracts.py` (`PrimitiveSpec`, `warp_func`,
  `make_struct`), `warp/launch.py` (`bind_query`, `cache_query`),
  `util/headers.py` (`NativeHeaders`), `warp/device.py`
  (`configure_query_kernel`), `warp/arrays.py`, `jax/`, the BVH layout in
  `bvh/index.py` and `bvh/device_tree.py`, and query domain types in
  `queries/domain.py`. Shared geometry infrastructure lives in `geometry/`.
  It holds box math in `geometry/boxes.py`, host packing helpers in
  `geometry/packing.py`, SAH surface measures in `geometry/surface.py`, the
  `Space2` and `Space3` records in `geometry/space.py`, and shared math
  headers in `geometry/native/`.
  The lowest layer is `util/`. It owns native header declarations and shared
  FP32 arithmetic and does not depend on other Sengi packages.
  `primitives/` contains concrete primitives and their operations. Each primitive
  owns its device data, item, and host array types and declares its own device
  load and bounds operations.
- **Generic algorithms** work for any primitive that supplies the operations
  they require. They include the traversal engine in `bvh/traversal/`
  (`make_walk`, `make_traversal`, `make_weighted_descent`, node access, stack, deferred restore), the
  builders (`bvh/sah.py` and `bvh/lbvh.py`), the query families in
  `queries/`, metrics in `metrics/`, and the generic boundary machinery in
  `boundary/`.
- **Out of scope.** `kd/` and `octree/` are experimental host-only tree
  builders outside the Warp query path. These architecture rules do not
  cover them. Do not make the BVH, queries, or metrics depend on them.
- **Primitives** supply concrete geometry. Each primitive is a concrete 2D or
  3D class bound to a space record. Callers instantiate it, as in
  `Points2()`. The target set:
  - 2D: `Points2`, `Segments2`, `Discs2`
  - 3D: `Points3`, `Segments3`, `Triangles3`, `Quads3` (general
    quadrilaterals as bilinear patches), `PlanarQuads3` (an optimized
    primitive for planar quadrilaterals), `SilhouetteEdges3`

  Code that is identical across dimensions is written once, in a statically
  declared generic base specialized per space. Primitives live in
  `primitives/` with their capability implementations and `native/` headers.
  The boundary feature primitive in `boundary/indexed.py` is internal to the
  boundary queries. A primitive defined in another package uses the same
  mechanism, and generic code cannot tell the difference. There is no
  built-in versus external distinction.

  `Discs2` are filled discs. `PlanarQuads3` implements the same
  capabilities as `Triangles3`, for convex planar quadrilaterals.

  Phase 7 migrated the existing geometry to `Points2`, `Points3`,
  `Segments2`, `Segments3`, `Triangles3` and `SilhouetteEdges3`.
  The second sub-commit adds filled `Discs2` with Euclidean distance,
  single-event rays, and exact region intersection. The third sub-commit
  adds convex `PlanarQuads3` with the triangle capability set and exact
  coplanarity validation on packed float32 corners. The separately
  importable quad fixture covers foreign native headers and specialization.
  Bilinear `Quads3` follows separately.
  Indexed boundary operations and native headers belong to their primitives.
  Triangle crossings and fused projection live in `primitives/triangles/`.

  Phase 8 validates native header declarations, policy inputs and Warp
  structs during host binding. It also makes the packed tree's implicit root
  explicit. Phase 7 uses declared indexed connectivity and capability records.

  Phase 9 promotes shared host helpers and metadata to public interfaces in
  their owning packages. The architecture checker enforces private access
  boundaries in source, stubs, tests, and benchmarks.

Dependencies point from primitives to generic code to contracts. Generic code
never imports, names, or detects a concrete primitive. The package graph is
acyclic. The checker enforces this for Python source, typing stubs, and native
includes. Do not import an underscore-prefixed name from another
package. Make a shared helper a documented public interface of its owning
module first.

## Invariants

1. **Generic code is primitive-blind and metric-blind.** Code outside the
   primitive modules must not detect a primitive by name, class, `isinstance`,
   `type(...)`, the identity of one of its functions, `try/except
   AttributeError`, attribute probes with literal or computed names, or the
   field names in its Warp structs. Such code must also avoid shape
   assumptions that hold only for triangles. The same applies to metrics,
   predicates, and policies. Queries and boundary code never test for a
   concrete metric such as `Euclidean`. If behavior must differ, the
   primitive or metric declares it through a capability, space record, or
   hint. Generic code then specializes on that declaration.
2. **Model capabilities as type classes.** `PrimitiveSpec` is the minimal
   structural protocol every indexable primitive implements. Its target
   members are `space`, `data_type`, `item_type`, `load`, `bounds_of_item`,
   `bounds`, and `pack`. The space record replaces `dimension` and
   `point_type`, which are read from the space. `DevicePrimitiveSpec` supplies
   the device-facing members used by `IndexSpec`; BVH construction requires
   the full protocol.
   Generic code reads only these members and declared capabilities. Each optional
   capability adds two parts. The first is a **capability protocol** that
   extends `PrimitiveSpec` with one read-only attribute. The second is a
   frozen, hashable **instance record** that bundles the capability's
   operations, such as `SingleRayOps`, `RegionIntersectionPolicy`, or
   `EuclideanOps`. See `BoundaryPreparationPrimitive` and
   `BoundaryPreparationOps` in `boundary/data.py` for the host pattern.
   - A primitive has a capability when it declares the attribute.
     Capabilities are absent, never `None`. An instance record has no
     optional `None` operations. Its `native: NativeHeaders | None` field is
     metadata, not an operation, and may be `None`. If parts of a capability
     are optional, they are separate capabilities. For example, single-hit
     ray intersection and stateful multi-hit iteration are two capabilities.
     Triangles support Euclidean distance, rays, region tests, and the
     boundary capabilities, but not segment endpoints or adjacent normals.
     The foreign quad fixture supplies Euclidean distance.
   - Boundary capabilities are classification, sampling measure, Robin
     geometry, and silhouette features. Together with source preparation,
     core packing, and connectivity, they are generic in the metric.
     Boundary code never tests for a concrete metric. A metric that can bound
     Robin radii implements the `RobinMetric` protocol, whose
     `bind_robin(primitive)` uses the primitive's Robin geometry. `Euclidean`
     implements it. A metric without it, such as `Angular`, is rejected by
     the type checker and at bind time.
   - The capability protocol lives next to its instance record in the owning
     module. A capability that requires another one extends that protocol.
     A query that needs two capabilities binds a named protocol that extends
     both, because Python has no intersection types.
   - Every binder that consumes a capability types two forms for each
     result form it supports. One takes `IndexSpec` of the capability
     protocol and resolves the instance from the primitive. The other takes
     the base `PrimitiveSpec` plus an explicit instance argument. Binders
     that need several capabilities cover each implicit and explicit
     combination they allow. Metric-driven queries enforce the metric's
     requirements through metric and predicate protocols parameterized by
     the primitive type they accept. `bvh.build` keeps the exact primitive
     class in `Index[P, ...]`. Static typing then rejects binding a query to
     a primitive without the capability.
   - At runtime, instances are resolved by one capability resolver in
     `warp/contracts.py`.
     It takes a typed capability descriptor defined next to the capability
     protocol, never an attribute-name string. It returns the explicit
     instance when one is given, reads the declared attribute otherwise, checks the record type, and raises `TypeError` when
     the capability is missing. It is the only place that looks up an
     optional attribute on a primitive. Do not add `getattr` or `hasattr`
     probes elsewhere.
   - Every primitive is a frozen dataclass that declares the capabilities it
     supports. Host constructors `data` and `indexed` are ordinary methods.

3. **Specialize at bind time.** Choose algorithms in Python before
   compilation, with `wp.static(...)` and factory arguments. Kernels do not
   receive mode or policy flags as launch arguments. Data-dependent numeric
   guards inside device code, such as the division-based fallback for tiny
   ray directions, remain valid. Apply `cache_query` at each specialization
   entry point that returns a bound query. Every bound query stores its
   native `build_options`, computed once at bind time with every transitive
   native dependency. `cache_query` fingerprints the headers listed there, so
   header edits invalidate the query. Only array queries own a launchable
   Warp kernel, built inside that cache boundary from the same options.
   Never compile a Warp kernel inside an `lru_cache` factory. Use
   `lru_cache` only for lower-level device-function and ops factories whose
   native headers still reach a `cache_query` binder through
   `native_providers`. Normalize defaults in `bind`, and call the cached
   factory with a canonical argument order, so equivalent calls share one
   key. `cache_query` keys on keyword order. Policy, metric, and capability
   records are frozen and hashable. Every input
   that affects generated code must reach the cache key. Record the selected
   strategies in `components` for `BoundQuery.describe()`.
4. **Keep one layout and one traversal engine.** SAH and LBVH both build a
   `BVHPayload`, and `bvh/device_tree.py` packs either into the same
   `IndexData` and `DeviceTree` layout. Candidate-search walks go through
   `bvh/traversal`. Make traversal changes, such as scheduling, node packing,
   stack handling, or leaf grouping, in the engine so every query benefits.
   This applies to native code too. Query and primitive callbacks supply
   bounds, candidate operations, and result updates. They do not schedule
   nodes or manage stacks. Every tree walk belongs in `bvh/traversal`,
   including non-stack walks.
5. **Follow the query contracts.** `docs/warp_bvh.md` defines the shared
   conventions and each family's outputs. Shared rules: `-1` is invalid input
   or failure, and `-2` is truncation of bounded output. Ray intervals and
   distance caps are closed. Primitive results use original input IDs. Ties
   make no ordering promise. Coordinate inputs accept leading batch
   dimensions, as `(..., *query_shape)`. Each family documents its own status
   meanings, ID domain, padding, and count semantics. Candidate queries use
   `1` for a match and `0` for a miss, but some families return `1` for any
   valid query. Standard queries expose a JAX entry point that works under
   `jit` and `vmap`, and a `query.device` entry point with the same
   semantics. A query may be device-only only when it returns caller-defined
   Warp structs without a JAX array ABI. A new query follows these rules. If
   a shared rule must change, propose it explicitly, migrate every affected
   family, and update `docs/warp_bvh.md`.
6. **Native code belongs to its owning package.** A C++ header lives in the
   `native/` directory of the package that owns it. That is a primitive for
   geometry, or `bvh/traversal/`, `metrics/`, `queries/`, or `boundary/` for
   generic code, or `geometry/native/` for shared geometric math used by more than one
   package or more than one primitive. `#include` paths follow the same
   package dependency rules as Python imports. A generic header never
   includes a primitive's header. Headers in Sengi use the `bvh` namespace. Primitives in other
   packages use their own namespace. Headers are safe to include more than once and
   are declared through `NativeHeaders` (`package_headers` internally) with
   all transitive dependencies. Shared math, such as rounding, determinants,
   and box distance, lives in one header and is included. Shared FP32 arithmetic
   lives in `util/native/` and is available to every package. Do not copy it.
7. **Every metric is fused.** A metric binds to one fused interface. It is
   the same for every metric, and Euclidean is one implementation like any
   other. The interface contains at least these operations:
   - `node_bound(query, lower, upper)` returns an admissible box bound.
   - `evaluate(query, geometry, slot, limit)` returns a metric-owned
     candidate and its score. It may stop early and report a candidate that
     cannot beat `limit`.
   - `finalize(query, geometry, candidate)` computes the reported point, only
     for winners.
   - `to_score` and `to_distance` convert caps and reported distances.

   `MetricOps.traversal_hints` supplies bind-time defaults for the metric
   and primitive pair. The interface also covers data-aware node pruning,
   predicates and result policies that reuse an already loaded item, and the
   distinction between rejecting a candidate and failing. kNN without points
   stores no candidate. The candidate type belongs to the metric. One metric
   can store a point, another a slot. Queries store it without inspecting
   it. Predicates, such as the silhouette predicate, are separate and compose
   with the metric. They are not metrics. Nearest, kNN, and
   radius each have one leaf loop that calls only this interface. They never
   branch on how a metric computes its result. Each metric's `bind` builds
   its fused operations from the primitive's capability implementations,
   such as the triangle projection routine. A
   metric given as item-level callbacks is adapted into the same interface.
   There is no unfused query path. The interface exists only at trace time.
   After specialization, a metric's `evaluate`, the leaf loop, and the
   primitive routine compile into one fused kernel with no indirection
   between them. Phase 6 introduced the `MetricOps` interface.
8. **Dimension lives in space records.** A space record holds each piece of
   dimension-specific math, with one record per dimension: `Space2` and
   `Space3` in `geometry/`. That math includes embedding bounds in node boxes, the SAH
   surface measure (perimeter in 2D, area in 3D), ray preparation, and box
   scores. Each primitive declares its space. Generic code calls the space and
   never branches or loops on `dimension`. Reading `space.dimension` for host
   array-shape validation is allowed. Phase 5 moved the dimension-specific
   operations of generic consumers into the space records.
9. **Carry native dependencies to every entry point.** Pass every object that
   declares native headers through `native_providers` in `bind_query`. This
   covers the primitive, ops, metric, predicate, and result, region, or
   accumulator policies. Every bound query and traversal exposes its native
   requirements as `build_options`, so `configure_query_kernel` configures
   caller-owned kernels completely. Device-only queries are built
   through `bind_device_query` in `warp/launch.py`, which carries every
   native provider. Never compile a placeholder kernel only to carry build
   options. Query execution stays in Warp device functions. Host code
   validates inputs, prepares metadata, and dispatches.

# Writing code

## Find the owning layer first

Before editing, decide where the change belongs:

| Change | Owner | Do not |
| --- | --- | --- |
| New primitive (tetrahedra, capsules) | A concrete 2D or 3D class in `primitives/` that implements `PrimitiveSpec`, declares its space, and implements its capability protocols, with a `native/` header if it uses native code. Primitives in other packages use the same mechanism. | Edit queries to recognize it |
| A query needs a new per-item operation | A capability protocol and instance record, resolved by the contracts resolver and required by a `bind` overload | Probe with `getattr` in the query, or add a `None`-default field to `Primitive` |
| New query family | `queries/<family>.py` built on `make_walk`, `bind_query`, and shared result and candidate helpers | Copy another query's kernel and edit it |
| New distance or score | A metric in `metrics/` that implements the fused metric interface with an admissible node bound | Special-case scores inside a query, or add a metric-specific branch to a query |
| Faster traversal | `bvh/traversal/` | Add a traversal loop to one query, policy, or native header |
| Faster primitive geometry | That primitive's capability implementation and native header | Add a primitive check to a generic path, or keep the slower implementation beside it |
| Dimension-specific math | The space record in `geometry/` | Branch on `dimension` in generic code |
| Helpers shared by several primitives | `geometry/`, as a public interface | Put shared helpers in `primitives/`, or select behavior by a primitive-name string |
| Shared FP32 arithmetic | `util/native/`, with its header declaration in `util/` | Depend on another Sengi package |
| New boundary data | A boundary capability that is generic in the metric, plus generic preparation in `boundary/` | Add triangle-only branches in boundary queries, or require a specific metric |

If the change spans several rows, make each part in its owner. If no row fits,
the architecture may need to grow. Stop before you code. Write a short
proposal that covers the new abstraction, its generic consumers, and how
existing code moves to it. Wait for the owner's approval before implementing
it. The same applies to any new capability protocol, any change to the fused
metric interface, and any change to a shared query contract. Do not route
around a missing abstraction.

## Reuse before writing

Search for an existing helper before adding one. The common building blocks
are `bind_query`, `cache_query`, `array_kernel`, `make_struct`, `make_walk`,
`make_traversal`, `make_weighted_descent`, `load_array`, `store_array`, `candidate_functions`,
`selected_result_writer`, `resolve_result`, `resolve_metric`, `bind_metric`,
`metric_functions`, `resolve_capability`,
`bind_device_query`, the `geometry/`
helpers, and the headers in each `native/` directory.

- If the logic you need already exists, call it. If it is close but not
  sufficient, extend or generalize it. Do not fork it.
- Generalize when callers share a semantic contract. Name the shared
  invariant. Place it in the lowest layer that can express it without upward
  dependencies, and migrate those callers in the same change. Code that only
  looks similar but has different invariants stays separate.
- Do not build a speculative framework for a single caller.
- Write helper names and signatures in the vocabulary of the contracts:
  primitive, item, slot, query, score, bound, status. Do not name helpers after
  the caller that motivated them.

## Replace, do not accumulate

When a change replaces an API, implementation, representation, or traversal
variant, migrate every in-scope caller in the same change. Delete the
superseded path, along with its registrations, tests, examples, benchmarks,
documentation, and packaging references. Search for the retired names and
exercise the replacement through its real callers. Do not keep compatibility
aliases, forwarding wrappers, fallbacks for old formats, or obsolete options
unless the owner explicitly requires that specific compatibility. Check
callers, entry points, and registrations, and remove confirmed dead code as
soon as you find it. Add a static option only when both variants serve a
supported use.

## Capabilities and hints

Each optional declaration is one of two kinds. Each kind lives in a
different place:

- A **capability** enables a query or metric. Examples are Euclidean
  closest points, ray intersection, exact region tests, boundary metadata,
  segment endpoints, and adjacent normals. Model it as a capability protocol
  plus an instance record, as in invariant 2.

A primitive implements each capability exactly once, and that
implementation is the fast one. The binder that directly consumes a
capability resolves its instance through the contracts resolver.
Metric-driven queries obtain geometric operations through the metric's bound
interface. Query binders for direct geometric operations, such as ray
intersection and exact region tests, resolve their capabilities directly. For example, the triangle Euclidean
capability is the fused projection routine. There is no separate per-item
version beside it and no slot-scoring variant. When an operation must be
fast in two calling forms, both forms belong to the one implementation. One
example is evaluating an item that is already loaded versus loading by slot.
Neither form is a fallback. When a faster implementation arrives, it
replaces the old one. Binders specialize only through the declared
operations. They never select behavior by inspecting a callback's identity
or implementation.

- A **hint** is a traversal scheduling default, such as leaf grouping or
  caching node scores. The primitive declares the geometry defaults in one
  hint record. A metric's `bind` supplies the defaults for the pair. Query
  `bind` arguments override those defaults. A hint never enables or disables
  a capability.

Every new capability or hint makes the contract wider. Add one only when all
of these hold:

- A generic consumer uses it. A primitive that only sets it is not enough.
- It means one thing that any primitive could implement. It describes a
  geometric operation or property. It is never "this is a triangle" and never
  a tuning flag for one query's kernel.
- It is documented and typed for its role, with `WarpFunction` for device
  callbacks. Update the matching `.pyi` stubs and `docs/warp_bvh.md`.
- For a capability, a static typing fixture shows that binding fails without
  it, and a runtime test shows that `bind` raises `TypeError`. Tests check
  each implementation against analytic results or test oracles across its
  layouts and dimensions.

Layout-dependent implementations belong inside the primitive's capability
implementation. Generic code never branches on geometry layout. Only a
declared capability or space record may select an algorithm. Only a declared
traversal hint or an explicit query `bind` argument may select a traversal
scheduling default or a benchmark-backed compiler option. Never gate one on launch parameters such as `block_dim` or
`stack_capacity`, on primitive names, or on `is` identity checks against
primitive functions. Speed claims
must satisfy "Speed benchmarks" below.

## GPU arithmetic

Keep CUDA fast math enabled for query kernels in both arithmetic modes.
In standard FP32, write ordinary float expressions and use hardware-backed
operations. Let the compiler contract multiply-adds and use its fast
reciprocal and square-root paths. Keep compensation inside the selected
CFP32 implementation.

Callers are responsible for keeping intermediate values in the supported
floating-point range. Document that range and evaluate the formula directly.
Do not add fallback paths to recover from underflow or overflow.

Never add directed rounding, float bit manipulation, `nextafter` steps,
epsilon padding, or higher-precision recomputation to make standard FP32
agree with a reference at a rounding boundary. Existing shared conservative
bounds serve traversal pruning. Reuse them where their contract applies.
Their implementation is not a pattern for ordinary geometry arithmetic.

Test the geometric decision with inputs that have a clear expected outcome.
Test exact query rules directly. For example, a closed cap includes a score
that equals the cap in the device score domain. Two independent computations
of a tangency or a tied distance can legitimately round differently.

## Verification

- **Genericity.** For each changed generic consumer, test two primitives
  with different item layouts that satisfy its required capabilities, in
  each supported dimension. For Euclidean distance the target pairs are
  `Triangles3` with `Quads3`, and `Segments2` with `Discs2`. Until those
  classes exist, use `Triangles3()` with the foreign quad fixture, and
  `Segments2()` with `Points2()`. Use a test primitive when the library primitives do not cover
  a capability twice. Give a test primitive device data and item fields with
  names different from the primitive it is paired with. Test absent
  capabilities separately. Run tests through the public `bind` entry points, and through
  `query.device` with `configure_query_kernel` when device calls change.
- **Extension mechanism.** One test defines a primitive in a separately
  importable fixture package. It covers `NativeHeaders` with a foreign include directory, and
  cache invalidation when that header changes. It tests packaging, not
  genericity. Keep it passing when you change native header handling.
- **Generated code.** Follow the kernel optimization workflow below for
  specialization, resource limits and evidence for instruction-level claims.
- **Typing.** When a public signature, capability, or query option changes,
  update the matching `.pyi` stub. Add any new typed module to
  `pyrightconfig.json`. Update the valid and invalid fixtures in
  `tests/typing/warp_api/`. Every capability has an invalid fixture that
  binds its query to a primitive without the capability. Then run
  `python tests/typing/check_warp_api.py <path-to-pyright>`.
- **Static architecture checks.** `tests/test_architecture.py` checks a
  subset of these rules: primitive imports, literal `getattr` and `hasattr`
  probes, name comparisons, identity checks against primitive operations,
  dimension dispatch, concrete space imports, cross-package private access,
  and import cycles between packages. Passing it is necessary but not
  sufficient. It does not see `isinstance` dispatch, `try/except
  AttributeError`, `getattr` with a computed name, struct field probing,
  assumptions about item layout, or a violation moved within the same
  baseline key. Review these by hand. The checker recognizes every module under
  `primitives/` as a primitive module and checks native
  includes for primitive dependencies and package cycles. Do not add baseline
  entries or weaken rules to make a change
  pass. When you remove a baselined violation, delete its entry. The test
  fails on stale entries.

## Describe the change

For changes beyond a local fix, state the following in the final summary,
commit message, or PR description:

- which layer owns the change;
- which existing helpers it reuses or generalizes;
- any contract field, query option, or capability it adds, with its generic
  consumers;
- which superseded code it removes.

# Reviewing code

Review against the architecture as well as correctness. Report an
architectural violation as a finding even when the code works and is fast.
Correct bolt-ons are the hardest kind of debt to remove later. Review each
changed hunk and its repo-wide effects: unmigrated callers, stale stubs and
documentation, and existing helpers in other modules that the change should
have used. Check:

1. **Role.** Does generic code now name, import, or detect a concrete
   primitive? Check `isinstance` and `type(...)` checks, name strings, `is`
   comparisons with primitive functions, attribute and struct-field probes,
   `dimension` branches, and triangle-only assumptions. Does it import another package's private
   names?
2. **Ownership.** Does the change live in the owning layer from the table
   above? These are findings: a primitive-specific optimization in
   `queries/`, a slower implementation kept beside a faster one, a traversal loop outside `bvh/traversal/`, and a query that
   branches on a metric's implementation strategy instead of calling the
   fused metric interface.
3. **Duplication.** Does the change copy logic that already exists in
   `warp/`, `bvh/traversal/`, `queries/candidates.py`, `queries/output.py`,
   `metrics/`, or a `native/` header? Name the existing helper in the finding.
4. **Contract growth.** Is each new declaration placed by its kind? A
   capability is a protocol plus one fast implementation in an instance
   record. A hint lives in the hint record. Is any capability
   modeled as a `None` default or resolved outside the contracts resolver?
   Does each declaration have a generic consumer, a primitive-neutral
   meaning, a type, documentation, stubs, and the tests required above?
5. **Specialization and native dependencies.** Are algorithm choices made at
   bind time? Does every input that affects generated code reach the
   normalized cache key? Are enabling conditions declared, not gated on launch
   parameters or identities? Does every native-bearing object reach
   `native_providers` and the query's `build_options`?
6. **GPU arithmetic.** Flag changes that disable fast math, bypass hardware
   operations, or introduce rounding workarounds in standard FP32. For a
   reported discrepancy, apply the numerical findings guidance below.
7. **Query contract.** Do statuses, intervals, ID domains, tie semantics,
   padding, batching, and JAX and device parity match `docs/warp_bvh.md`? If a
   shared rule changes, is every family migrated and documented?
8. **Verification.** Do the tests cover two primitives with different
   layouts in every supported dimension? Are typing fixtures and the architecture
   checker updated, without new baseline entries?
9. **Replacement and dead code.** Were all callers migrated and the
   superseded path deleted in the same change? Flag every retained
   compatibility alias, wrapper, fallback, or obsolete option that the owner
   did not explicitly require, and any confirmed dead code.
10. **Zero-cost specialization.** Does a new or changed abstraction add
    runtime dispatch, state fields, loads, or item evaluations to the
    generated kernel? Check that resource counts or instructions support the
    implementer's claim. For hot-path changes, does `sengi_over_reference`
    against cuBQL and FCPW hold on Bunny and Armadillo?
11. **Compiler settings and benchmarks.** Are numeric compiler overrides
    approved and recorded? Is every added or changed compiler option,
    boolean ones included, reported to the owner with benchmark evidence? Is
    each performance change backed by real-mesh GPU benchmarks? Do
    benchmarks stay free of CPU references and fallbacks?

Point each finding to the owning layer or the existing helper that the code
should use. If the right fix requires a larger restructuring, say so. Do not
accept a local patch for convenience. Label existing violations found nearby
as pre-existing. Do not merge them with new violations.

# Compiler settings

Prefer compiler defaults for numeric tuning parameters. Hard-coded launch
bounds and other numeric compiler settings can overfit to a particular GPU
model, architecture, or compiler version. Experiments and profiling may use
these overrides without prior approval. Using one outside that scope requires
explicit permission. Record the approved value, the approver’s name, and the
approval date alongside the setting. Fast math is required for query kernels. Other boolean compiler options such as
`enable_cuda_smem_spilling` do not need prior approval. Any change that adds,
removes, or changes a compiler option of any kind must still name the option,
its enabling condition, and its benchmark evidence in the final summary, so
the owner is notified. Compiler options generally require real-mesh GPU
benchmark evidence under "Speed benchmarks".

# Kernel optimization workflow

Kernels run in microseconds to milliseconds, so one implement–measure iteration
should take minutes. The roles (implementer, reviewers, orchestrator) share one
machine, compiler and set of GPUs. Never repeat a measurement or test that is
already recorded for the same source tree.

## Before coding

The orchestrator writes a one-page contract for each optimization task, and
the owner approves it. The contract states:

- the arithmetic modes and precision guarantees the kernels must meet;
- the target cases;
- the register and stack budget;
- the acceptance thresholds.

The contract and the measurement protocol stay frozen until the task is
merged. A change to either needs the owner's approval and applies only to new
evidence.

## The loop

The implementer chooses the cheapest check that answers the current question.

1. For a new kernel or a suspected wrong result, start with the smallest
   public-entry-point test that exercises the behavior on GPU 1.
2. Before a speed edit, name the hypothesis, representative case and decision
   rule. Inspect that specialization at its actual launch settings with
   `python -m benchmarks changed --inspect CASE_ID --arithmetic MODE`.
   Use register, stack and local-memory counts for resource questions.
   For an instruction-level claim, compare the relevant instructions in the
   saved SASS before and after the edit. Trace unexpected changes through
   the generated CUDA or PTX when needed.
3. Revise variants that exceed the agreed resource limits. Skip timing if
   the intended change compiled away and workload, layout and launch are
   identical. Run focused correctness tests and, when timing would decide
   which variant to keep, use `changed --experiment CASE_ID --arithmetic MODE`.
   It times one case once with a five-minute wall limit. Use a second workload
   when it distinguishes competing explanations. After two inconclusive
   variants, record what they ruled out and end that investigation.
4. The orchestrator runs complete change discovery and
   `changed --acceptance --arithmetic MODE` on the finished candidate in
   each affected mode. Compare FP32 to FP32 on main and CFP32 to CFP32 on
   main. Each affected case requires three independent runs. A scoped diagnostic
   alone cannot establish final coverage. Run
   `CUDA_VISIBLE_DEVICES=1 SENGI_TEST_LEDGER=full python -m pytest` on
   the final tree. Run the full speed suite at merge.

Never re-time main or the reference libraries during the loop. Their numbers
come from the stored baseline. Use the four meshes, six resolutions, all 19
triangle queries and batches of 10k, 30k, 100k, 300k, 1M, 3M and 10M for saved mesh numbers.
For acceptance, discover the complete affected scope and gate mesh queries at
10k, 300k and 10M. Retain the non-mesh and uncached build gates.
Compare original-order timings with original-order timings and Morton
end-to-end timings with Morton end-to-end timings. The historical two-size FP32 sweep is
in `benchmarks/baselines/mesh-fp32.csv`. The smaller `full` merge check and
targeted experiments do not establish baseline numbers.
A regression baseline is recorded once per main commit,
per arithmetic mode, incrementally. Profile (ncu, SASS ablations) only to explain a specific
result, not as a routine step.

## Results record

`python -m benchmarks ledger` shows what is recorded for the current source
tree. Check it before running anything. If a test run, codegen report or
timing is recorded for the exact tree and environment, reuse it. This
applies to implementers, reviewers and the orchestrator alike. A merge
requires a full pytest record for the merged tree.

## GPUs and caches

- GPU 0 runs timing jobs only. `changed` queues for it.
- GPU 1 runs tests, compiles and focused reviewer checks.
- Use the shared Warp, JAX, asset and SAH caches described in
  `docs/benchmark_suite.md`. Never create a fresh cache directory per run.
- Don't write one-off harness scripts outside the repo. Extend the benchmark
  commands instead.

## Review

There is one review round per change, against the contract and AGENTS.md.

- Reviewers read the diff, the contract and the results record. They don't
  re-run recorded tests or timings.
- A reviewer may run a small focused script on GPU 1 only to demonstrate a
  specific defect.
- A finding must show a wrong result, a contract violation or an AGENTS.md
  violation, with concrete inputs. The orchestrator triages findings against
  the contract and sends questions outside it to the owner. The implementer
  fixes accepted findings, and the change merges without another review round.

### Numerical findings

Close ordinary FP32 noise during triage. Last-bit differences in reported
coordinates, either winner of a tie, and changes of side at a numerically
ambiguous contact are expected under fast math. Reviewers and implementers
should neither derive error intervals nor change arithmetic to resolve them.

NumPy evaluates its own sequence of rounded operations. If a test rejects
valid GPU results because it requires agreement with that sequence, keep
the input and change the assertion to exercise the documented behavior.
For example, check Morton quantization on the decoded coordinates against
the allowed cell displacement. Check bit interleaving exactly on known cells.

Assign a fix when a concrete input demonstrates a violated query rule or a
wrong result on well-separated geometry. For example, rejecting an equal
computed score with a strict cap comparison is actionable. A different ID
for two equally near primitives is permitted. If a near-contact report is
ambiguous, move the query clearly to either side and check the public result.
Apply each arithmetic mode's documented guarantees to its own results.

For an unchecked output digest change, inspect the affected outputs and
record the disposition with the tree, case, mode and digests. A tie can be
closed by showing that either returned ID is a valid winner. A digest alone
cannot establish that the difference is ordinary noise. Unexplained changes
stay open. Only the owner can approve a change to the query guarantee.

## Merge

Run the full GPU speed suite once per merge, for the 20-minute budget and to
check for crashes and mismatches. After the merge, record the new main
baselines incrementally with `python -m benchmarks changed --record-baseline --base main --arithmetic MODE --binaries REFERENCE_BINARIES` for FP32 and CFP32.

# Speed benchmarks

Ship a performance optimization only when GPU benchmarks demonstrate a speedup
on representative real meshes, such as the Stanford Bunny and Armadillo.
Use `python -m benchmarks changed --acceptance --arithmetic MODE` against the matching main baseline
for performance evidence. A regression is an increase larger than
max(2 × MAD, 3%) of the recorded baseline median in three independent timing
runs. Repeated samples within one process count as one run. Keep optimizations
supported only by synthetic-mesh speedups experimental.

The benchmark suite compares GPU acceleration structures. Every timed query and
every reference query must execute on a GPU. CPU reference implementations,
brute-force CPU oracles, CPU timing modes, and CPU fallbacks are forbidden,
including during validation. Compare outputs from independent GPU adapters.
When no GPU reference covers a case, report its timing as unchecked.

Host code may prepare fixtures, build indexes for GPU libraries, compare returned
outputs, and produce reports. It must never recompute a query answer on the CPU.
Apply this rule to benchmark implementation and review, including delegated work.

The full GPU speed suite must finish within 20 minutes end to end on a lab RTX
3090 with prepared assets and reference binaries. Preserve all mesh tiers,
including every 1,310,720-triangle mesh. Measure the complete run through
`python -m benchmarks run --suite full --output RUN_DIRECTORY --binaries REFERENCE_BINARIES`.
A timeout is a failed budget check.
