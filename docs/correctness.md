# Triangle correctness

Run from the checkout with the Sengi test environment. The standalone tests
compare Sengi with geometry constructed from the input binary32 values.
The [benchmark suite](benchmark_suite.md) owns timing and Sengi output replay.
Cross-library disagreements there describe whether a timing pair is comparable.
They never decide a geometry verdict.

## Dependencies and commands

Use a C++17 compiler, CGAL headers (tested with 5.5.1), Boost, GMP and MPFR
development files. These are test dependencies only. The first call compiles
[the helper](../tests/support/cgal.cpp) with rounding math enabled and implicit
contraction disabled. Set `CXX` to a compiler executable and `CGAL_INCLUDE_DIR`
to a directory containing `CGAL/version.h` for a custom installation. The
helper reports the selected include directory and rejects invalid overrides.
The default search covers system headers, the Python prefix and
`$SENGI_WORK_ROOT/sengi-cache/cgal/usr/include`.

```sh
export PYTHONPATH=src:.
python -m tests.correctness --contacts-only
python -m tests.correctness --query closest_point,knn --rows 16
python -m tests.correctness --prepare
python -m tests.correctness
python -m tests.correctness --builder lbvh --arithmetic cfp32 --query count_hits
```

By default both modes run on CPU with SAH, leaf size 4. Use `--gpu UUID`
to execute Sengi on a reserved CUDA device. CGAL stays on CPU.
`--prepare` generates the reference data without executing Sengi queries.
It can run before reserving a device. A missing dependency or failed oracle
is an error. There is no fallback to another library's output.

The fast selection covers Bunny and Armadillo at 5,120 triangles. The slow
selection (`--slow`) covers all four meshes at all six resolutions. Both use
the first 16 rows per deterministic query from the seed-404, 8,192-row
workloads. Select 1 through 8,192 rows with `--rows`. Full-resolution exact
checks are exhaustive over faces and can be expensive. Sample counts and
contact cases are described below. The separate GPU replay checks all
8,192 rows for each selected case.

[The cache](../tests/support/_cgal.py) separates builds by compiler,
flags, helper source and CGAL version header. A checksummed answer record
depends on executable and reader hashes, operation, FP32 inputs, geometry
including face order, and relevant parameters. Records are written atomically
under `$SENGI_WORK_ROOT/sengi-cache/exact`. Changing Sengi does not invalidate
independent answers. Verdicts are recomputed each time.

## What the tests check

- Closest point, custom selected results and kNN use exact squared distances,
  original IDs and exact projections. Equal minima and tied subsets at k are
  allowed. The Sengi metric re-evaluates kNN scores for the reported IDs to
  check nondecreasing score order and reproduce the converted distances.
  When rounding changes the winners, every selected face must score at
  least as well as every omitted CGAL candidate. The selected distances
  must reproduce on the device and agree with CGAL within tolerance.
  Returned points must match the named triangles' own exact projections.
- Radius any, count and accumulation compare exact squared distances to the
  square of the supplied FP32 radius. The weight is `1 + face_id % 13`.
  The reduced contacts also check the device's inclusive score comparison
  independently of BVH pruning.
- Rays preserve direction scale and closed parameter intervals. First and
  any include shared edges. Count and all use top-left ownership in the
  dominant-axis projection. Parallel coplanar faces contribute no isolated
  event. For disputed first-hit ordering, the suite replays each admitted
  triangle separately. The returned time must reproduce and be no later
  than every competing computed time. Complete and truncated lists check
  the total count and each stored
  face and time, allowing arbitrary storage order.
- Closed triangle-box overlap uses CGAL intersection. Broad phase compares
  triangle AABBs. Point classification uses exact contact and parity with
  a different ray direction. A surface intersection makes a box a contact.
- Silhouette tests construct adjacency from the input faces, classify sides
  exactly and minimize segment distance. Star radius applies the cap. The
  unit-coefficient Robin oracle also minimizes the per-face objective over
  reachable distances, using exact geometric inputs and binary64 arithmetic
  for square roots and the stationary point.
- Uniform sampling uses at least 1,024 unrestricted draws per mesh. It checks
  face membership, orientation, area density and the sample mean against the
  area-weighted first moment using six standard errors. A batch produces one
  verdict. Restricted draws and null events have separate
  [integration tests](../tests/integration/test_warp_bvh.py).

## Interpreting results

The [query contract](warp_bvh.md#arithmetic-selection) takes precedence. Output
shape, status, padding, valid ID domain and computed score checks run before
geometric comparisons. Continuous outputs use the existing distance and
ray-time test tolerances. Discrete outputs have no blanket epsilon.

| Verdict | Meaning |
| --- | --- |
| pass | Contract checks and independent answers agree within the applicable output tolerances. |
| ambiguous | The exact decision differs and a specific rounding calculation explains the returned answer. |
| fail | A contract violation or disagreement without a matching rounding witness. Investigate before attributing a defect to a kernel. |
| unverified | Insufficient evidence to issue a verdict. |

The command exits nonzero for failures, unverified results and execution
errors. Ambiguities remain visible separately. Their witnesses cover ties
and reversals in computed nearest scores and first-hit times, FP32 ray
projection (rounded translations, shear
and FMA followed by exact edge signs), and vertex projections at a radius
cutoff (FP32 fused score or binary32 rounding of the exact vertex score for
CFP32). Other inputs can require further error analysis.
No general ambiguity allowance is inferred from proximity alone.

The [reduced contact cases](../tests/correctness.py) preserve Armadillo row
2386 (faces 563 and 4442) and sphere row 810 (faces 394386 and 394417).
Their local IDs are 0 and 1. Row zero preserves the original query. The two
controls shift the ray across the edge or the radius across the cutoff by
approximately 10⁻⁵. Check the controls independently on both sides.
