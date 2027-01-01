# Sengi

![Sengi: fast spatial queries for JAX. The mascot leaps toward a nearest-point diagram showing segments, triangles, quads and points.](asset/sengi-readme-v5.png)

Sengi builds spatial trees from JAX arrays and runs primitive-generic geometry
queries with Warp. The host-only builders in `sengi.bvh` (SAH), `sengi.kd`,
and `sengi.octree` take lower and upper bounds of shape `(N, 3)` and
work without Warp. For LBVH, pass bounds of shape `(N, D)` and a matching
space record to `bvh.build_lbvh(lower, upper, space=...)`. LBVH uses Warp
on CPU or CUDA for Morton encoding and sorting. The raw builders require
at least one primitive. The query index built by `bvh.build` also accepts
empty geometry.

For Warp queries, construct a primitive and build a BVH once. Bind each query
to the index specification, then pass the index data and query inputs when
calling it.

```python
import jax.numpy as jnp

from sengi import bvh
from sengi.primitives import Points3
from sengi.queries import nearest
from sengi.metrics.nearest import Euclidean

points = Points3()
source = points.data(jnp.asarray([[0., 0., 0.], [1., 1., 1.]]))
index = bvh.build(points, source)
closest = nearest.bind(index.spec, Euclidean())
point, distance, primitive_id, status = closest(index.data, jnp.asarray([0.25, 0., 0.]))
```

The `sengi.primitives.segments` and `sengi.primitives.triangles` modules provide
the segment and triangle specifications. Each primitive exposes a `space`
record that supplies its coordinate types, embedding, and box operations.
Nearest, kNN, and radius share a fused metric interface with one evaluation
per tested item. Triangle distance queries use float32 scores.
Query families in `sengi.queries` include nearest, kNN, ray intersections,
and boundary queries. Use
`sengi.boundary.prepare.prepare_boundary(index, source)` to prepare boundary
metadata when a query requires it. Caller-owned Warp kernels use `configure_query_kernel` with their
bound queries and traversal policies. See the
[BVH query guide](docs/warp_bvh.md) for boundary preparation, custom metrics
and calls from Warp kernels. The guide also documents the shared host binding
interfaces used by query and primitive extensions.

Call `describe()` on a bound query to inspect its primitive class and bound
components before compilation.

## Source layout

```text
src/sengi/
├── primitives/      Concrete primitive types, packing and device operations
├── geometry/        Space records, host packing and native math
├── bvh/             SAH and Morton builders, binary index and device tree
│   └── traversal/   Binary node access, visit order and stack
├── kd/              Host k-d tree builders
├── octree/          Host octree builder
├── queries/         Query families and their bind functions
├── metrics/         Distance scores and conservative bounds
├── boundary/        Boundary topology, silhouettes and sampling data
├── jax/             JAX array and FFI integration
└── warp/            Warp compilation, array access and kernel launch
```

Native headers live in their owning package's `native/` directory. Shared
math such as segment projection and conservative box distance lives in
`geometry/native/`. The generic Robin surface and curve templates live in
`metrics/native/surface_robin.h` and `metrics/native/curve_robin.h`.
Each primitive's `native/` directory owns its Robin policies, where supported.
Triangle projection lives in `primitives/triangles/native/`, and the binary
traversal stack lives in `bvh/traversal/native/traversal.h`. SAH and LBVH
produce the same binary layout, so a bound query can run on either tree.

SAH construction and binary tree validation use a C++23 host compiler.
The first call compiles a shared library in `$XDG_CACHE_HOME/sengi`
(default `~/.cache/sengi` when unset, empty or relative).
Set `CXX` to select a compiler. Otherwise Sengi
uses the environment's `bin/c++` or the `c++` on PATH. The Conda recipe
includes the compiler. See [host construction](docs/warp_bvh.md#host-construction).

## Conda installation

Build and install with conda tooling from the repository root.

```sh
mamba create -n spatial-build -c conda-forge rattler-build
mamba run -n spatial-build rattler-build build --recipe recipe/recipe.yaml -c conda-forge --output-dir "$PWD/output"
mamba create -n spatial-dev -c "file://$PWD/output" -c conda-forge python=3.14 sengi=0.5.1 jax=0.10.2 warp-lang=1.18.0 pytest scipy trimesh cgal-cpp libboost-headers gmp mpfr
mamba run -n spatial-dev python -m pytest tests
```

For source development, set `PYTHONPATH="$PWD/src"` when running tests in that
environment. Omit it to exercise the installed package and bundled native
headers.

The [geometry tests](docs/correctness.md) check both FP32 and CFP32 against
CGAL and analytic references. Run `python -m tests.correctness --contacts-only`
for the two reduced precision cases. CGAL is a test dependency.

The [query comparison suite](docs/benchmark_suite.md) measures Sengi and independent GPU references on common mesh, point and segment fixtures. The [mesh catalog](asset/README.md) includes four closed meshes at six matched sizes up to 1,310,720 triangles.
