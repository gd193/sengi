# Changelog

## 0.5.1

This release completes the architecture migration in `docs/migration_plan.md`.
One BVH layout and one traversal engine serve every primitive, metric and
query family. The release includes public API breaks.

### API breaks

- Primitives are per-dimension classes: `Points2`, `Points3`, `Segments2`,
  `Segments3`, `Triangles3`, `SilhouetteEdges3`, plus the new `Discs2` and
  `PlanarQuads3`.
- `PrimitiveSpec.space` (`Space2` or `Space3`) replaces `dimension` and
  `point_type`.
- Optional operations are typed capability records declared by the
  primitive, instead of `Primitive` fields. Boundary capabilities and ray
  capabilities (single hit and multi-hit iteration) are separate. Robin radii
  require a metric that implements `RobinMetric`.
- `MetricOps` replaces the previous metric records. Primitive extensions
  declare `item_type` and `EuclideanOps` for Euclidean queries.
  `NearestCallbacks` rejects negative and nonfinite evaluated scores with
  query failure.
- Bound metrics supply `TraversalHints` for the metric and primitive pair.
  Explicit query options override them.
- `IndexData.spec` is removed.
- Moved: `prepare_boundary` to `sengi.boundary.prepare`, `ClassificationOps`
  to `sengi.boundary.classification`, `RobinOps` to `sengi.metrics.robin`.
  Moved modules: `primitives.data`, `items`, `packing`, `geometry`, `device`,
  `region`, `spec`, and `boundary.silhouette_edges`.
- Caller-owned device launches validate their inputs. Arrays must be
  contiguous, aligned, and on the launch device, and payloads that Sengi
  flattens must be declared with Sengi's `warp_struct`.
- `make_weighted_descent` in `sengi.bvh.traversal.weighted` is the engine's
  weighted root-to-leaf selection. Boundary sampling uses it. Results are
  unchanged.

### Behaviour changes

- Triangle kNN, radius and Robin queries score in float32.
- `robin_radius` is accurate to a few float32 ulps in both directions, in 2D
  and 3D, instead of a conservative bound. Cone pruning in Robin, silhouette
  and star-radius queries is fixed.
- Documented limits: triangle first-hit ordering for hit times within a few
  ulps, and boundary sampling PDFs for faces with measure below about
  2^-128 (see `docs/warp_bvh.md`).

### New primitives

- `Discs2`: filled discs with Euclidean distance, single-event rays and exact
  region intersection.
- `PlanarQuads3`: convex planar quadrilaterals with the triangle capability
  set and exact coplanarity validation.
- Bilinear `Quads3` is deferred. It failed its cost gate against split
  triangles.

### Benchmarks

- Reviewed reference-library defects are listed in
  `benchmarks/expected_mismatches.py` and reported as `xfail`. A full run
  exits 0 when only expected failures remain. A listed comparison that passes
  is a strict `xpass` and fails the run.
