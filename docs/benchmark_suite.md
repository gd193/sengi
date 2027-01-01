# Comparing Sengi queries

Run from the repository root in the project's Conda environment with `PYTHONPATH=src:.` to measure the checkout. Every execution uses a named query, one geometry variant and one seeded batch. Each adapter builds its own index, runs on that batch and publishes its timings, answer digests and validation evidence.

```sh
python -m benchmarks run --suite full --cache /work/cache --binaries /work/bin --output /work/full
python -m benchmarks list
python -m benchmarks list --suite mesh --mesh bunny --size 1.3m --coverage
python -m benchmarks run --suite smoke --output output/benchmarks/smoke
python -m benchmarks run --suite mesh --builder sah --binaries /work/bin --output /work/triangles
python -m benchmarks run --suite boundary --binaries /work/bin --output /work/boundary
python -m benchmarks report /work/baseline /work/candidate
```

The default run measures the four-mesh triangle sweep at 10k, 30k, 100k, 300k, 1M, 3M and 10M queries per batch. This gives 3,192 workloads across six resolutions and 19 queries. From 1M onward the runner handles one query family at a time and keeps each batch intact. It takes five samples after three warmups. The Sengi probe selects a launch count for each case and all its references. Use `--launches` to fix it explicitly. Reference-only selections default to one launch. The primary timing includes Morton sorting, input gather, query execution and output restoration. Use `--order original` in a separate directory for the regression check. The default mesh adapters are Sengi, Warp, cuBQL, FCPW and OptiX.

**Historical mesh numbers at 131,072 and 1,048,576 queries.** The [FP32 baseline CSV](../benchmarks/baselines/mesh-fp32.csv) contains all 4,560 backend/workload pairs from Cougar GPU 0 (RTX 3090), including 2,544 measured pairs and the unsupported cells. The 2026-12-09 run used Sengi revision `59427576960cc538f45dc567205ab5e0bc746c29`, SAH, leaf size 4, and seed 404. Compare `raw_ms` for original-order queries and `e2e_ms` for Morton-ordered queries with restoration. Use `ordered_ms` only for query execution on an already sorted batch. Times are medians of five GPU samples in one process. `output_check` compares each restored output with the same backend's original output. `original_reference_check` preserves the independent cross-library comparison, including the 234 mismatches. The lab archive at `/system/user/publicwork/volkmann/sengi-assets/perf-distance/morton-e2e-dec09/` contains the raw samples, timing methodology and reproduction archive. The sibling `mesh-throughput-ZCKp3FKv/` contains the unsorted run manifest and measurement records for the two-run report command.

The explicit `full` suite checks merge coverage with a 20-minute budget on a lab RTX 3090. Its smaller triangle batches serve that time limit. The Linux CLI sends SIGTERM at 19m 50s and allows ten seconds for cleanup and a partial report. Use a fresh directory on local storage for wall measurements. Each captured query graph gets one untimed replay before sampling. The mesh, baseline and boundary timing runs warm the GPU with the worker controls. The merge and replay suites skip these controls. Comparisons require matching warm-up settings.

The smoke run samples queries near a sphere and checks nearest neighbors on points. It can use Sengi on its own. Build the independent libraries before timing them. A full run includes reasons for skipped adapter/query pairs. A missing explicitly selected adapter, an execution failure, a pending execution, an unexpected mismatch, or an unexpected pass of a listed comparison produces a nonzero exit code. A report can be generated for a partial run. Reports require the GPU-only run format because older records could certify results using host-computed answers. [Building and selecting the reference libraries](../benchmarks/references/README.md)

## Selecting a GPU

Check assignments and live usage first. On shared machines, restrict
`CUDA_VISIBLE_DEVICES` to the eligible allocation before launching. The CLI
can check local activity and locks. It cannot see external assignments.

`run`, `replay`, `changed`, `ops` and `sort` select the first idle, unlocked
device in CUDA visibility order. Use `--gpu` with a physical `nvidia-smi`
index or full GPU UUID to pin a device. A hidden, busy or locked selection
fails immediately. Each command holds a lock under
`$SENGI_WORK_ROOT/gpu-locks/<uuid>.lock` across preparation and execution.
All checkouts on the same host must share this root. Workers see only their
reserved UUID as logical `cuda:0`. Native adapters inherit that selection.

One GPU can run every stage. With two eligible devices, `changed` accepts
`--prepare-gpu` for code generation on a second device with matching compute
capability, driver and Warp CUDA toolkit. It holds that device's lock for the
code generation worker. Fixture checks, controls and measurements stay on
the selected timing GPU. For example, with both physical indices visible,

```sh
python -m benchmarks changed --record-baseline --base main --gpu 3 --binaries /work/bin
python -m benchmarks changed --acceptance --gpu 3 --prepare-gpu 5
```

Automatic comparisons consider only devices with a baseline for the requested
commit, arithmetic, environment and protocol. Use the same UUID to resume an
interrupted recording or acceptance pass. `run --resume` reads the saved UUID
when no GPU is specified. A two-run report checks the timing protocol and labels different GPU UUIDs
exploratory and omits the candidate-to-baseline ratio.

## Sengi output replay

Use the [standalone geometry tests](correctness.md) to check FP32 and
CFP32 against CGAL and analytic references. This GPU workflow checks
reproducibility only. It never uses another library to accept an output
change.

Record Sengi alone in original order. Use separate directories for each
arithmetic mode and revision. The default destination is
`$SENGI_WORK_ROOT/snapshots/sengi`. The replay reads the arithmetic and
builder from its snapshot. The performance runner still records samples
when creating the snapshot. Replay itself is untimed.

```sh
python -m benchmarks run --suite replay --arithmetic fp32 --repeats 1 --output output/replay-fp32
python -m benchmarks replay --snapshot output/replay-fp32
python -m benchmarks replay --snapshot output/replay-fp32 --query closest_point
python -m benchmarks replay --snapshot output/replay-fp32 --slow
```

Fast replay selects 38 cases on Bunny and Armadillo at 5,120 triangles.
Slow replay selects 456 cases on all four meshes at all six resolutions.
Both use 8,192 rows per case. A filtered recording must cover every
requested mesh, size and query. The loader checks fixture source hashes,
asset definitions, canonical cases, arithmetic, record checksums and
array contents. Historical multi-library snapshots remain archival evidence.
Record a new Sengi snapshot for this workflow.

Each selected kernel runs in original and Morton order. The GPU compares
the restored result and saved result with the original output bit for bit.
Any difference exits nonzero. A changed output requires investigation,
including checking its geometric validity independently.

## Timing comparison diagnostics

Sengi kNN ranks candidates by metric score. When FP32 triangle distances
decrease after conversion, the validator re-evaluates the reported IDs on
CUDA using the bound Euclidean metric. It requires finite, nonnegative,
nondecreasing scores and exact reproduction of every reported distance.
The record includes up to 16 examples of these scores. This check provides
no independent reference result. Point kNN returns squared scores directly
and still requires nondecreasing output.

## Timing a changed kernel

From the repository root in the lab environment, record the main commit once per arithmetic mode,
then look up or measure the current working tree.

```sh
export PYTHONPATH=src:.
python -m benchmarks changed --record-baseline --base main --binaries /path/to/reference/bin
python -m benchmarks changed --record-baseline --base main --arithmetic cfp32 --binaries /path/to/reference/bin
python -m benchmarks ledger
python -m benchmarks list --suite baseline --coverage
python -m benchmarks changed --inspect CASE_ID --arithmetic cfp32 --output /path/to/codegen
python -m benchmarks changed --experiment CASE_ID --arithmetic cfp32
python -m benchmarks changed --acceptance --arithmetic cfp32 --output /path/to/report
```

The baseline suite records both execution orders for each large mesh workload.
Select the case ID from the suite listing. The saved mesh ID selects Morton
end-to-end. Its `-original` counterpart checks for regressions in input order.
Each has independent launch counts, medians, reference results and verdicts.
Both gate acceptance. The smaller `full` suite keeps its original order.

Inspection compiles the selected
specialization and records its resources and disassembly in
`codegen.json` and `kernel.sass`. An experiment reuses this inspection or
builds it on demand. The estimate printed before timing is advisory.
The five-minute wall limit includes startup, preparation and any control-drift retry.
An experiment reports a directional change or an inconclusive result within
the noise threshold. A new case without a baseline has no independent result
to compare against. It reports an unverified change and exits with status 1,
even when Morton restoration succeeds. Each experiment has its own ledger entry. The orchestrator
uses unscoped `--acceptance` on the final candidate for each affected mode.
Unscoped timing also checks the prepared inputs and index against the
baseline, so a change in node numbering is timed even for identical cubins. Changes to the Morton pipeline also
select ordered cases when query cubins match.

Acceptance discovers changes against the matching main record. It checks all
affected mesh tiers, families and both orders at 10k, 300k and 10M queries.
Publication and baseline recording retain all seven sizes. Non-mesh workloads
retain their original sizes. A separate gate compares uncached index builds
per geometry after first-use compilation. The fixture discovery pass hashes
packed trees and relevant boundary data once per geometry and specialization.
Generator identity avoids constructing large batches during discovery. Actual
input hashes are checked at execution. Exported reports never select scope.

The default base is the merge base with local `main`. Baselines live under
`$SENGI_WORK_ROOT/sengi-baselines/<arithmetic>/<uuid>/<environment>/<commit>/`.
The environment hash includes the measurement protocol, timing GPU, driver,
CUDA toolkit, disassembler and package versions. The preparation device is
recorded in the code generation evidence. Older baselines stay in place as
historical evidence and require a fresh recording for regression checks.
Recording a new main commit looks
for the latest first-parent baseline in the same environment. It carries a
Sengi measurement forward when the cubin, workload, ordering pipeline and prepared index match.
Reference measurements require matching inputs, adapter and settings, and
matching native binaries and dependencies where applicable. Each carried row
records its source baseline. Recording refreshes measurements with missing
provenance and validates every new Sengi output against the suite contracts
and available GPU references before admitting its digest. A cross-library
disagreement retains a signature over the failing rows and values and up to
16 examples. Performance acceptance carries a disagreement forward when
its reference, status and complete disagreement signature still match. Changes
to other rows still undergo validation.
The CSV separates disputed ratios from verified ratios. New mismatches and
structural failures block acceptance. Rebuild the native adapters when moving
to this protocol. The baseline records the binaries directory for later replay.

Recording checks the timing GPU’s controls before reusing a previous baseline.
Preflight drift over 1% causes a full refresh of Sengi and the references.
Each incremental timing process checks its controls against the same
baseline. If a worker drifts, the recorder retries once after a short GPU
warm-up, then refreshes both sides in a full record if drift persists.
Run `--record-baseline` in a main worktree to refresh a baseline for the same
commit. Baselines from before the fingerprint and validation format change
require a fresh record.

The code generation pass loads each baseline-suite Sengi kernel with its normal
launch block size. It uses `cuobjdump` on Warp's resident cubins and compares
machine instructions, resource usage, initialized device data and
relocations. The report includes registers, stack bytes, local load/store
counts and instruction count. Spill bytes are marked unavailable when the
cubin cannot distinguish spills from explicitly allocated local arrays.

Each independent timing pass runs in its own process under the timing GPU’s UUID lock.
At the start of the pass, the memory and arithmetic controls each warm for 300 ms.
This cost is paid once per control measurement, including drift checks and retries.
Each query takes five samples after three warm-up launches and one untimed
replay of its graph. This protocol has a separate identity from the former
300 ms per-case warm-up. Record fresh timings for comparisons. New cases
select a launch tier with a single-launch probe. The tiers are one launch per
sample at 1 ms or above, four at 0.25 ms or above, and 32 below that. The
baseline stores the tier. Each comparable GPU reference and subsequent
candidate uses the same launch count, graph warm-up, sample count and event
timing scope for the case. OptiX uses CUPTI for original order and CUDA stream
events for Morton order. Neither has a graph timing ratio.
Three run medians over the baseline by more than the larger of 3% and twice
the baseline MAD confirm a regression. The JSON includes GPU SM clocks
around the samples.

If any timing process's controls drift by over 1%, the candidate timing
retries once after a short GPU warm-up. Persistent drift reports
`INCONCLUSIVE` with exit status 3 and asks for a fresh recording in a main
worktree. Each attempt records its controls. If fixture hashes, validation code and a
previously checked output digest match, acceptance reuses the recorded checks
without launching the reference. For a changed output the executor regenerates
the reference on the GPU without timing it, verifies its recorded digest and
compares the two answers. A
regression, mismatch, strict unexpected pass, or unverified output change
returns a failing command status. For an unverified output change, the
orchestrator may close the finding with evidence for the affected digests
under the existing numerical guarantee, recorded alongside the report as
specified in AGENTS.md. An unexpected pass identifies the expected-mismatch entry
to remove.

Set `SENGI_WORK_ROOT` to share baselines, ledger records, caches and the
per-device locks between worktrees. It defaults to
the user's `sengi-benchmarks/` directory on the lab work drive when available,
and `output/benchmark-work/` elsewhere. Benchmark commands that time
or compile kernels default their caches under `$SENGI_WORK_ROOT/sengi-cache/`.
Set `WARP_CACHE_PATH`, `JAX_COMPILATION_CACHE_DIR`, `SENGI_ASSET_CACHE`,
and `SENGI_SAH_CACHE` to override individual cache paths. Native fixture files
and worker scratch use the system temporary directory. Set `TMPDIR` to a
private job directory on local storage for large runs. The snapshot budget is 2 GiB including geometry. Each performance recording
has a 1 GiB evidence budget including checkpoints. Shared caches and native
binaries are separate. The runner estimates memory and scratch needs before
timing and keeps large batches intact. Completed cases are recorded atomically.
Both the general runner and regression workers schedule one geometry at a time.
They reuse the Sengi and Warp indexes, Sengi boundary data for the selected
queries, and the current seeded mesh draw across queries and orders.
Each query retains its own parameters, output digest,
validation and checkpoint. Compatible reference cases share an invocation
only within one adapter, geometry, order and launch count. Small cases are
grouped up to an estimated 64 MiB of batch data. A larger case runs alone,
as does every batch of at least one million queries. The estimate excludes
geometry, temporary generation arrays and device working space. On interruption
only completed, validated records are reusable.

Resume a baseline or acceptance pass by repeating the command with the same revision,
tooling, environment and reference identities. Each pass saves its controls
before the first case. Completed passes retain those controls. Partial passes
require new controls within 1% of the saved values and any baseline anchor.
A result checksum covers the case identity and timing checkpoints also bind
the pass and its controls. An interrupted full recording resumes as a full
recording, even if the latest controls would allow incremental recording.
Acceptance also preserves progress during a warm retry. New runs without an explicit
output directory go under `$SENGI_WORK_ROOT/runs/`.

The ledger uses a temporary Git index to hash the actual contents of tracked
and unignored untracked files. Records live under
`$SENGI_WORK_ROOT/sengi-ledger/<tree>/<environment>/`. Benchmark comparisons
are keyed by source, environment (including CUDA toolkit and disassembler),
baseline revision and record, and run count. Use `--output` to copy a report
to another directory. Test records include the effective JAX backend and
visible CUDA devices. If the source tree changes during pytest, the ledger
skips publication.

```sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
SENGI_TEST_LEDGER=full python -m pytest
```

During iteration, run the test files that exercise the change. Use
`SENGI_TEST_LEDGER=targeted` to record those runs. Run the full pytest suite
once on an eligible GPU for the final candidate with `SENGI_TEST_LEDGER=full`. Check the ledger
for a result for the current tree before running tests.

## Choosing the comparison

For Sengi's `closest_point` query, use `--param group_leaves=true` to group
leaf visits or `--param group_leaves=false` for flat traversal. Omitting the
parameter keeps the metric's scheduling hint. Both schedules use the same
BVH and query inputs for a fixed case.

| Preset | Coverage |
| --- | --- |
| `replay` | Original-order Sengi snapshot shared by fast (38 cases) and slow (456 cases) replay |
| `smoke` | Small triangle and point cases for checking the setup |
| `mesh` | All 19 cataloged triangle modes across the sphere, torus, bunny and armadillo at six matched sizes from 320 to 1,310,720 triangles |
| `boundary` | Near-surface silhouette, star radius, boundary sampling and Robin radius across the same 24 meshes |
| `builtins` | Primitive and metric bindings, open-boundary queries, selected nearest results and weighted radius accumulation |
| `reference_queries` | Point and planar segment fixtures for independent nearest, silhouette and ray comparisons |
| `point_knn` | Two and three dimensions, three distributions, seven K values, different point counts and batch sizes |
| `saturation` | Fixed geometry at 512, 8,192, 32,768 and 131,072 queries to distinguish latency and throughput |
| `baseline` | The mesh sweep plus near-surface boundary, builtin, reference and point kNN workloads for commit-specific recording and acceptance |

Use `--mesh`, `--size`, `--query`, `--workload`, `--count` and `--seed` for targeted runs. Each takes a comma-separated selection. Select a library with `--adapter`. Coverage shows which libraries implement the query with the requested metric and parameters. For example, a broad-phase triangle-box overlap and an exact triangle-box intersection count measure different operations.

```sh
python -m benchmarks run --mesh bunny --size small,1.3m --query region_count \
  --adapter sengi,cubql --count 512,8192 --param radius=0.05 \
  --builder sah --leaf-size 4 --reference-leaf-size 4 \
  --binaries /work/bin --output /work/sah-boxes
```

The near-surface workload uses a default radius of 0.05 and offsets sampled surface points uniformly along the face normal from −2 to +2 radii. Local region, radius, overlap and sampling queries draw points near the surface in both the triangle preset and targeted mesh runs. For the archived Gaussian mesh comparison use `--workload gaussian --count 512 --seed 404 --param radius=0.05 --builder lbvh --leaf-size 16 --reference-leaf-size 4`. The triangle and near-surface mesh presets use all seven batch sizes. Point-cloud workloads use separate seeded streams for geometry and queries. Clustered workloads share the cluster centers between the two streams. The Sengi and Warp adapters default to SAH with a leaf-size threshold of 4. Use `--builder lbvh` to measure the tradeoff between build time and query time. Mesh, size, query and metric selections narrow an explicit preset. Count, workload and seed override its batch settings. Give each experiment its own directory. Set `SENGI_ASSET_CACHE` or pass `--cache` to share generated meshes across runs. [Mesh tiers and provenance](../asset/README.md)

Sengi stores validated SAH triangle and point-cloud trees in `asset/sah/` on the first run, or in `SENGI_SAH_CACHE` when that is set. Set it to share trees between worktrees. The key covers the primitive bounds, the leaf size and only the code that turns them into nodes: the C++23 builder and its binding, native surface measures, bounds and payload validation, `build_device_tree`, and the space's point embedding and SAH measure. Edits elsewhere, such as primitive modules that leave the bounds unchanged, space device functions, LBVH or packing, therefore reuse the cached tree. Later runs load the tree and repack the geometry on the selected GPU. Cache entries are disposable and ignored by Git.

## Reading results

- `run.json` contains the planned matrix, machine and device, timing settings, package versions, source fingerprints and binary hashes. Each finished execution has an atomically published result under `results/`. Only replay snapshots keep content-addressed NPZ files under `arrays/`. Performance runs store SHA-256 digests and bounded diagnostics. Run the same command with `--resume` to finish a partial run with matching settings and provenance. If a previously missing adapter can become the comparison anchor, the runner repeats the dependent measurements against the recovered anchor at the applicable launch tier.
- `summary.csv` reports median batch milliseconds, median absolute deviation (MAD) and queries per second. The individual record contains every raw repeat, the timing method, build or preparation times where measured, and validation details. GPU measurements cover warmed resident queries. Only CUDA devices are accepted. The build scope column describes the work included by each library. For cached Sengi SAH indexes, `sah_cache` records a hit or miss. A miss reports `build_ms` including the cache write and any first-use host compilation. A hit reports `index_load_ms` including geometry preparation and device transfers. Its boundary time covers joint preparation for the requested boundary queries. Automatic within-run ratios require matching device, instrumentation, launch tier, warmups, repeats and timing scope. Original-order OptiX records CUPTI kernel durations while graph events include gaps between kernels. `sengi_over_reference` above one means the reference completed the batch sooner.
- Run reports include unsupported, missing, failed, mismatched and unchecked cells. The first adapter with a valid result anchors each case, with Sengi preferred. The compared_to column identifies the peer. A query without a GPU reference is timed and marked unchecked. Host-side validation checks returned fields and compares GPU outputs. `verified` includes a Sengi row validated through its paired reference. The agreeing_adapters and disagreeing_adapters columns name the visible peers on both sides of each comparison. A disagreement marks the case disputed. Each agreeing pair retains its verification and eligible timing ratio. Builder, leaf-size and precision differences are flagged alongside those ratios. Sampling stays unchecked when either adapter accepts fewer than 16 draws or the comparison tolerance (six paired standard errors plus the absolute tolerance) exceeds 10% of the smaller area estimate. A statistically significant disagreement still counts as a mismatch. Two-run reports pair the same case and adapter, identify changed settings, and show speed ratios for verified matches with the same fixture hashes and execution settings.
- A comparison against Sengi is `xfail` when its exact case and adapter reproduce the reviewed mismatch in the listed output fields, query rows, and returned values within the usual comparison tolerance. Output contract violations and changed disagreements remain `mismatch`. The console counts `xfail` separately and the CSV gives the reason. A run can exit zero with any number of expected failures. Their raw timings remain available under the disputed case, with no verified ratio for the disagreeing pair. A listed comparison that now validates produces a strict `xpass`. The console identifies the case and adapter to remove from the list, and the run exits nonzero. [Reviewed expected mismatches](../benchmarks/expected_mismatches.py)
- Input, output and internal precision are recorded separately. Both `run` and `changed` accept `--arithmetic {fp32,cfp32}`. The default is `fp32`. The run records the selected arithmetic. All audited binary32 rows use the `fp32` internal precision label. Sengi compensated rows use `cfp32`. Use `python -m benchmarks report /work/triangles --fp32-only` to select audited FP32 rows. Verification in this view requires both members of the pair to pass that filter.
- Counts and classifications compare exactly. Returned IDs are checked for valid ranges where IDs name source primitives. Paired GPU results are compared for distances, ray intervals, crossing counts and the sorted crossing distances of complete hit lists. For differing hit pairs, CUDA checks each reported distance against its face, including retained hits in truncated lists. Equal-distance winners may have different IDs. Sampling records support, PDF, null fraction, accepted samples per second and uncertainty in its area estimate. The result includes example rows for disagreements and the hashes needed to replay their inputs.

## Extending the suite

**A mesh** needs one `asset/<name>/mesh.toml` and a file or preparation recipe for each available tier. Use its directory name with `--mesh`, or pass `--mesh '*'` to sweep all discovered mesh manifests. The loader checks hashes, primitive counts, indices and declared topology. The fixed four-family triangle preset stays reproducible as new assets appear. [Manifest example](../asset/README.md)

**A query** needs a catalog entry specifying the primitive requirements, parameters, named inputs and outputs. Add its workload fields and validation rule, bind it in the Sengi adapter and add an implementation to each applicable reference. Include a small fixture with a known answer. Select the mode by name immediately or add it to a preset. The weighted radius case exercises this path through an application-provided accumulation policy. [Catalog](../benchmarks/cases.py) · [Workloads and presets](../benchmarks/workloads.py) · [Answer validation](../benchmarks/queries/validation.py) · [Adapters](../benchmarks/adapters/)

**A native reference** declares its supported cases, build command, named fixture inputs and output decoder. Keep library-specific kernels and shaders with that library under `benchmarks/references/`. The shared harness handles timing and fixture exchange. All adapters emit the same case answer fields so reporting and comparability rules stay independent of library choice.

## Morton-ordered mesh queries

Use `--order` with `list --coverage` or `run` to select the work inside the
timing interval. Use separate output directories for different orders.

| Order | Timed GPU work | Role |
| --- | --- | --- |
| `morton` | Bounds, keys, stable radix sort, varying input gather, query and output restoration | Primary for `mesh` and `boundary` mesh sweeps |
| `original` | Query on the supplied input rows | Regression check and default for other suites except `baseline` |
| `presorted` | Query on a batch sorted once before timing | Sengi and Warp diagnostic only |

The anchor is the query point, ray origin or box center. Every mode returns
results in original row order. BVH construction, host transfers and fixture
preparation are outside the timing interval. The BVH builder is independent
of query ordering. The benchmark supports Morton order on Euclidean triangle
mesh workloads. Raw samples are stored in the run's result records.

During preparation each adapter checks which resident input arrays have
bitwise identical rows. Those arrays keep their original bindings. A mixed
array always follows the permutation, including caps that differ in just
one row. Packed native inputs such as FCPW bounding spheres move as a unit.

Morton closest-point timing includes point, distance, original primitive ID
and status in caller order for Sengi, Warp, cuBQL and FCPW. The GPU scatters
each complete result into one aligned 32-byte row, then unpacks adjacent
rows into the output buffers. Both kernels are timed. Native adapters also
produce status and normalize misses on the GPU during restoration. Earlier
Morton timings used a different scope and require fresh measurements for
comparisons. Original-order timings and Sengi replay snapshots retain their
existing semantics.

The presorted diagnostic uses Sengi's public `morton_order` on GPU and
restores rows after the timed launches. For end-to-end measurement, the
Sengi and Warp adapters capture `morton_order_device` on the query stream.
The encoder writes keys and original row indices directly into radix-sort
storage. The gather reads one index per row of each varying input. These timings cover resident
Warp execution, excluding JAX dispatch. Native mesh adapters use the shared
Morton encoding and CUB radix sort. FCPW includes clearing interaction
records for shaders that write hits only. OptiX submits the entire pipeline directly on the
timed stream because graph replay failed with its launch bindings. These
CUDA stream events include submission gaps. Other end-to-end adapters
time graph replays. Rebuild the native binaries and record a new per-commit
baseline before comparing changes. The archived FP32 sweep used stream
events for native Morton batches and remains historical evidence.

## GPU Morton sort throughput

The sort benchmark uses the selected GPU’s lock and resident CUDA graph events.

```bash
python -m benchmarks sort --output /work/morton-sort
```

The benchmark sorts 1 million and 10 million resident unsigned keys at
48 and 63 bits. Timing covers preparing the key and index pairs and
sorting them into a stable permutation. `sort.json` records CUDA event
samples, median and MAD, clock readings, and throughput in millions of
keys per second. The command also records the results in the suite ledger.

## Native precision operations

The standalone microbenchmark exercises the CUDA headers in
`sengi.util.precision.FP32.native` and `CFP32.native`. It uses the query kernels'
CUDA fast-math setting for standalone code generation and timed chains in both
arithmetic modes, and records the setting in the JSON configuration. The timing command
loads or compiles each specialization before sampling. The optional
`--codegen-only` command populates the shared Warp cache and restores missing
cubins even when it reuses a saved code generation report.

```bash
python -m benchmarks ops --codegen-only --output /work/ops-build
python -m benchmarks ops --output /work/ops
```

Use `--select` with comma-separated operation names for focused measurements.
The CSV reports per-operation resources, median and MAD, single-thread
dependent-chain latency in ns, and four-chain throughput in billions of
operations per second. Chain timing includes the dependent input loads and
loop bookkeeping. The `empty` operation measures that control overhead.
The compiler eliminates `sum_0`, so its rows report code generation and mark
timing as not applicable.
The JSON also records raw CUDA event samples, clock telemetry, the resource
counts of the timing kernels, and non-entry CUDA function symbols.
Median timings are resident kernel measurements.
