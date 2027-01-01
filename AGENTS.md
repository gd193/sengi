# Working on Sengi

Sengi is a primitive-generic spatial index. One binary BVH layout and one
traversal engine serve every query. Python composes the primitive, metric and
policies at bind time. Warp specializes that composition into a kernel that
must cost no more than a hand-fused implementation.

## Start with the task

| Task | First step | Evidence to return |
| --- | --- | --- |
| Investigate, design or review | Read the relevant contract, callers and existing evidence. Stay read-only. | Explain the behavior or finding with source locations and a concrete example. |
| Fix a bug | Identify the violated rule and the smallest input that exposes it. | Exercise the public entry point and the affected callers. |
| Add or replace behavior | Find the owner below and check whether a contract must change. | Verify the new behavior, removed paths and affected interfaces. |
| Optimize a kernel | Agree on the target and measurement protocol before editing. | Show correctness, generated code and performance evidence appropriate to the stage. |
| Change benchmarks | Trace a case from planning through execution, validation, storage and reporting. | Show which records remain reusable and test the affected decisions. |

Apply the user's scope and run permissions throughout. A merge requirement
does not authorize a full suite, a baseline recording or a merge. Keep
unrelated work intact. Use one writer per checkout and keep source fixed
while a test or job reads it.

Use [the query contracts](docs/warp_bvh.md) for API and numerical guarantees,
[the benchmark guide](docs/benchmark_suite.md) for commands, workloads and
measurement settings, and [the migration plan](docs/migration_plan.md) for
historical decisions. Keep machine setup and run-specific choices out of
library contracts.

## Find the owner

Paths in this table are relative to `src/sengi/` except for benchmarks.

| Responsibility | Owner and starting points |
| --- | --- |
| Concrete geometry, host and device types, loading, bounds and fast per-item operations | `primitives/<family>/` and its `native/` headers |
| Shared geometric math, packing, box operations and spaces | `geometry/`, including `space.py` and `native/` |
| Arithmetic and native header declarations | `util/` and `util/native/`, independent of other Sengi packages |
| Device contracts, binding, arrays and JAX integration | `warp/contracts.py`, `warp/launch.py`, `warp/arrays.py`, `warp/device.py`, `jax/` |
| Construction and packed layout | `bvh/sah.py`, `bvh/lbvh.py`, `bvh/index.py`, `bvh/device_tree.py` |
| Scheduling, stacks, deferred work and all tree walks | `bvh/traversal/` |
| Scoring, bounds and predicates | `metrics/`, especially `nearest.py` and `specialization.py` |
| Query semantics, candidate selection and result writing | `queries/` family modules, `queries/candidates.py`, `queries/results.py`, `queries/output.py` |
| Boundary preparation and queries | `boundary/` consumes declared geometry operations. Each primitive owns its indexed operations. |
| Workload selection and evidence | Repository-level `benchmarks/`. Start with `planner.py`, `execution.py`, `discovery.py` and `regression.py`. |

The experimental host builders in `kd/` and `octree/` are outside the Warp
query architecture. Keep the BVH, metrics and queries independent of them.

**Get owner approval before implementing** a new abstraction without an
existing owner, a new capability protocol, a change to the fused metric
interface or a shared query contract. Describe the operation, generic
consumers, mathematical assumptions and migration. Apply an existing approval
within its scope. Split a change across owners when each part already fits.

Search the owning layer before adding code. Generalize an existing helper
when callers share an invariant. Put it in the lowest layer that can express
that invariant and migrate the callers together. Keep different contracts
separate. Avoid speculative abstractions for a single caller.

When replacing a path, migrate all in-scope callers and remove the old
implementation, aliases, wrappers, flags, registrations and format fallbacks
in the same change. Preserve compatibility only when explicitly requested.
Check source, stubs, entry points, tests, examples, benchmarks, docs and
packaging for retired names. Exercise the replacement through real callers.
Remove confirmed dead code. Preserve research evidence, reference data and
documented tools. Include these rules in implementation and review briefs.

## Architecture invariants

### 1. Generic code uses declared behavior

Keep dependencies acyclic, from primitives through generic algorithms to
contracts. The same boundaries apply to Python, stubs and native includes.
Expose shared helpers publicly in their owner before using them across
packages. Never import another package's private names.

Generic code must work with a provider from a separate package. Never infer
a primitive, metric, predicate or policy from names, concrete types, function
identity, attribute probes, caught `AttributeError`, struct fields or layout
assumptions. Put layout-specific work inside the provider. Implement each
operation once and optimize it there. Avoid special-case kernels and parallel
slow paths.

### 2. Capabilities declare what a provider can do

Primitives are frozen dataclasses. `DevicePrimitiveSpec` supplies `space`,
`data_type`, `item_type`, `load` and `bounds_of_item`. Construction needs
`PrimitiveSpec`, which adds `bounds` and `pack`. Preserve the exact primitive
type through `bvh.build` and `index.spec`. Host constructors such as `data`
and `indexed` are ordinary methods.

- Define a read-only capability protocol, typed `Capability` descriptor and
  frozen, hashable operations record together. Use `WarpFunction` for device
  callbacks and `CapabilityFamily` for arithmetic-dependent operations.
  Omit unsupported capabilities. Split independently optional operations into
  separate capabilities. Only metadata such as `native` may be `None`.
- The direct consumer calls `resolve_capability` in `warp/contracts.py`.
  It validates explicit instances first, otherwise resolves the declaration,
  and raises `TypeError` on missing or invalid capabilities. Keep optional
  capability lookup there. Metric-driven queries obtain operations through
  the bound metric.
- Extend prerequisite protocols and name combinations. Type each supported
  result form and combination of implicit instances on `IndexSpec` and
  explicit instances on the base protocol. Parameterize metric and predicate
  protocols by the primitive they accept.
- Keep boundary preparation, connectivity, classification, sampling,
  silhouettes and Robin geometry generic. Require `RobinMetric.bind_robin`
  for Robin bounds. Reject unsupported bindings statically and at bind time.

### 3. Specialize before launch

Choose algorithms through declared operations and spaces using Python
factories and `wp.static`. A `TraversalHints` record supplies scheduling
defaults. The bound metric supplies defaults for the pair and explicit
query options take precedence. Hints cannot enable capabilities. Require
a generic consumer and a provider-independent meaning for each declaration.

Select scheduling and benchmark-backed compiler options only through declared
hints or explicit bind options. Never infer them from `block_dim`,
`stack_capacity` or callback identity. Keep data-dependent numerical guards.
Eliminate abstraction-only dispatch, launch flags, state, loads and repeated
item evaluations from generated code.

Normalize defaults and argument order before calling a `cache_query` factory.
Include every code-affecting input in its key. Keep records immutable and
hashable. Report selected strategies in `BoundQuery.describe()` through
`components`. Create launchable kernels inside this cache boundary. Reserve
`lru_cache` for lower-level operations and device functions whose native
dependencies reach the binder.

### 4. Share layout and traversal

SAH and LBVH produce `BVHPayload` for the same packed `DeviceTree` and
`IndexData`. Use `make_walk`, `make_traversal` or `make_weighted_descent`.
Keep every walk, including native and stackless walks, in `bvh/traversal/`.
Callbacks supply bounds, candidate operations and result updates. The engine
owns node access, scheduling, leaf grouping, stacks and restoration.

### 5. Preserve query semantics

For array queries use `bind_query`, which builds the kernel with `array_kernel`.
Reuse `make_struct`, `array_reader`, `store_array`, `candidate_functions`, `resolve_result` and
`selected_result_writer` where applicable. Standard queries support JAX
`jit` and `vmap` and equivalent `query.device` calls. Reserve device-only
queries for caller-defined Warp results without a JAX array ABI.

Support leading batch dimensions. Use original input IDs for primitive
results, closed ray intervals and distance caps, and unspecified tie order.
Status `-1` signals invalid input or failure and `-2` signals bounded-output
truncation. Check each family's success, miss, ID domain, padding and count
rules in [Query families](docs/warp_bvh.md#query-families).

### 6. Keep native code with its owner

Put headers in the owner's `native/` directory. Make them safe to include
repeatedly. Use namespace `bvh` internally and a separate namespace for
external providers. Declare all transitive dependencies with `NativeHeaders`
(`package_headers` internally). Share geometric math in `geometry/native/`
and FP32 arithmetic in `util/native/`. Generic headers cannot include
primitive headers.

### 7. Fuse metric evaluation

Use `resolve_metric`, `bind_metric` and `metric_functions`. Nearest, kNN
and radius each have one leaf loop over `MetricOps`. Adapt item callbacks
to that interface. Compose predicates separately.

- `node_bound` must be admissible. Preserve data-aware pruning.
- `evaluate` and `evaluate_item` share one implementation for slots and
  loaded items. Reuse loaded geometry across predicates and results. Return
  an opaque candidate and score. A finite negative score rejects, a nonfinite
  score fails and equality with the limit remains eligible.
- Use `to_score` and `to_distance` for conversions. Call `finalize` only
  for winners. Avoid storing candidates for kNN without points. Queries
  never inspect the metric's candidate representation.

### 8. Put dimension-specific math in spaces

Specialize shared primitive code from a statically declared generic base.
Use `Space2` and `Space3` for point types, embedding, ray preparation,
box scores and SAH measures. Generic code may read `space.dimension` for
host shape validation. Never branch or loop on dimension there.

### 9. Propagate native dependencies to every entry point

Use `bind_query` for arrays and `bind_device_query` for device-only calls.
Both include the primitive, space, arithmetic and traversal requirements.
Pass all other native-bearing operations, metrics, predicates and policies
through `native_providers`. Bound queries and traversals expose complete
`build_options` for header invalidation and `configure_query_kernel`.
Never create a placeholder kernel. Keep execution on device and use the
host for validation, metadata and dispatch.

## Arithmetic and numerical findings

Follow [Arithmetic selection](docs/warp_bvh.md#arithmetic-selection).
Keep CUDA fast math enabled in both modes. In FP32 use ordinary expressions,
FMA contraction and hardware reciprocal and square root. Confine compensation
to CFP32. Document the supported intermediate range. Callers must stay
within it. Do not add recovery paths for overflow or underflow.

Reuse conservative traversal bounds only within their contract. Never add
directed rounding, float bit tricks, `nextafter`, epsilon padding or higher
precision to force FP32 agreement at a rounding boundary.

Test exact decisions in the device score domain. For example, a computed
score equal to the cap must pass. Preserve a difficult input when correcting
a test that assumes NumPy's rounding sequence. Check ambiguous contacts on
both clearly separated sides. Accept valid ties and ordinary last-bit noise
under the selected mode's guarantee. Do not derive new error intervals or
change arithmetic during triage. A wrong answer on separated geometry or a
violated query rule requires a fix.

## Verify the change

Use the project environment with `PYTHONPATH=src:.` from the repository root.
Before running tests or measurements, check `python -m benchmarks ledger`.
Reuse matching evidence for the exact tree, environment and scope. Run
focused checks with a timeout. Default to CPU tests. For documentation,
check links, commands and consistency with the implementation.

| Changed surface | Additional checks |
| --- | --- |
| Package boundaries or generic code | Run `tests/test_architecture.py`. Remove resolved baseline entries. Never add entries or weaken checks. Inspect computed probes, layout assumptions and dependency edges by hand. |
| Generic consumer | Exercise public `bind` with two distinct item layouts per supported dimension. For Euclidean use segments and discs in 2D, triangles and the foreign quad fixture in 3D. Supply distinct test fields where needed. |
| Device calls or kernels | Start with the smallest public GPU case. Exercise `query.device` with `configure_query_kernel` when affected. Check JAX parity. |
| Native dependencies | Check the separately importable fixture, foreign include path and cache invalidation after a header edit. |
| Public signatures, capabilities, hints or query options | Update stubs, `pyrightconfig.json`, query docs and valid and invalid fixtures in `tests/typing/warp_api/`. Run `python tests/typing/check_warp_api.py <path-to-pyright>`. Test missing capabilities at bind time and implementations against analytic or test oracles. |
| Benchmark infrastructure | Exercise the real CLI and affected planner, validation, reuse and resume paths. Check rejection of incompatible evidence. |

## GPU scheduling and evidence

Choose resources by the work and the available allocation. Never assume a
host, GPU count, physical index or permanent assignment of roles.

- Check assignment and live use before launch. Respect device visibility.
  Use only free, eligible devices. Identify the physical device by UUID.
- Tests and compilation may use any compatible device. Design scheduling
  so one device can prepare and time a case sequentially. Additional devices
  may prepare other work if they produce compatible code. Isolate timing from
  competing work and coordinate locks by device UUID across checkouts.
- For regression evidence, match the timing UUID, environment, toolchain,
  protocol, arithmetic, workload and order to the baseline. A different
  device needs its own baseline. Label cross-device comparisons exploratory.
  Keep records separate by commit, arithmetic, hardware and protocol.
- Restrict visibility to the eligible allocation. Check the selected UUID
  in the command output and confirm that subprocesses honor it. Follow the
  [GPU selection guide](docs/benchmark_suite.md#selecting-a-gpu).
  If a command cannot honor the allocation, report the limitation and keep
  the measurement pending. Never bypass locks or identity checks.
- Share the documented caches and ledger across checkouts. Keep large
  outputs on the work drive. Follow the user's long-job approval and smoke
  test rules before allocating resources.

## Performance work

Before a speed edit, agree with the owner on a short contract covering
arithmetic guarantees, representative cases, register and stack budgets,
acceptance thresholds and measurement protocol. Freeze it through merge.
Changes require owner approval and apply only to new evidence.

Prefer compiler defaults. Numeric overrides outside experiments and profiling
require explicit permission. Record the value, approver and date beside the
setting. Boolean options need no separate approval. Report every compiler
option change, its enabling condition and real-mesh benchmark evidence.

### Choose the smallest useful measurement

Use the [benchmark guide](docs/benchmark_suite.md#timing-a-changed-kernel)
and the existing CLI. Extend shared commands instead of writing external
harnesses. Choose the stage requested by the user.

| Stage | What it establishes |
| --- | --- |
| Correctness | Run [standalone geometry checks](docs/correctness.md) with `python -m tests.correctness --query NAME`. |
| Output replay | `replay` checks saved Sengi GPU answers in original and restored Morton order. Use a query filter during iteration and `--slow` for full replay when requested. |
| Inspection | State the hypothesis, case and decision rule. Use `changed --inspect` at actual launch settings. Check registers, stack and local memory. Support instruction claims with before and after SASS. |
| Experiment | Use `changed --experiment` for a single directional timing within five minutes. Skip it when code, workload, layout and launch are unchanged. Explain what two inconclusive variants ruled out and end that investigation. |
| Acceptance | Run unscoped `changed --acceptance` for each affected mode against matching main evidence. Discover all affected cases. Gate both mesh orders at 10k, 300k and 10M, plus non-mesh cases and uncached builds. |
| Merge | Require a full pytest ledger record for the final tree and one end-to-end `run --suite full` within the documented reference budget. Check for crashes and mismatches across all geometry tiers. A timeout fails the budget check. |
| Baseline and publication | Use `changed --record-baseline --base main` incrementally for FP32 and CFP32 after merge. Preserve all seven batch sizes, four meshes, six resolutions and all triangle query families in the saved sweep. |

During iteration reuse stored main and reference timings. Profile only to
explain a concrete result. A focused experiment or merge run cannot certify
acceptance or supply a fresh baseline.

### Evaluate the evidence

- Every benchmark query and reference, including validation, runs on GPU.
  Host code may prepare inputs, build indexes, compare returned results and
  report them. Never recompute answers on CPU in benchmarks. Apply this
  restriction to delegated benchmark work and reviews.
- Compare like timing scopes with matched launches, warm-up and samples.
  Keep original order and Morton end-to-end separate. Use presorted timing
  for diagnosis. Follow the documented 1% control-drift and retry rules.
  Preserve bounded storage, intact batches and verified resumable checkpoints.
- A regression requires three independent run medians each exceeding the
  baseline median by more than `max(2 × baseline MAD, 0.03 × baseline median)`.
  Repeats within one process count as one run. Apply the gate to every
  affected case, including unchecked queries and uncached builds.
- Ship optimizations only with real-mesh GPU speedups and no regressions.
  On Bunny and Armadillo, preserve or improve comparable cuBQL and FCPW
  ratios for every supported case. `sengi_over_reference` divides the Sengi
  median by the reference median. Parity is at most 1.0.
- Keep unchecked results unchecked. Report disputed ratios separately from
  verified parity. Carry an existing dispute only with the same reference,
  status and complete disagreement signature. Investigate changed outputs,
  mismatches and unexpected passes. For changed unchecked digests, inspect
  the outputs and record the tree, case, mode, digests and supporting evidence
  alongside the report. Leave unexplained changes open.

## Review and handoff

Review each changed hunk and its callers against the applicable rules above.
Flag architectural violations even when results and speed look good. Give
the location, concrete trigger or violated invariant, impact and owning layer
or reusable helper. Separate pre-existing issues. Review existing evidence
before requesting more runs. Default to one review round against the agreed
contract. Distinguish code review acceptance from GPU
verification and merge readiness.

For nonlocal changes, summarize ownership, reused helpers, contract changes,
consumers and removed paths. Report checks, skips and outstanding evidence.
For measurements identify the baseline, revision, workload, precision,
hardware and protocol. Separate estimates from observed results.
