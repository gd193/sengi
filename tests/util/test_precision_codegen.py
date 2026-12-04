"""SASS and resource checks for the native operation specializations."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import warp as wp

from benchmarks import ops
from benchmarks.codegen import inspect_cubin, kernel_cubin
from benchmarks.ops_kernels import OPERATIONS, chain_kernel, operation_kernel
from sengi.util.precision import HEADERS
from tests.util.test_precision_ops import cuda

SCALAR = [op for op in OPERATIONS if op.group in {"B", "C"}]
ARITHMETIC = [op for op in OPERATIONS if op.group != "D"]
PREDICATES = [op for op in OPERATIONS if op.group == "D"]
FP64 = ("DADD", "DFMA", "DMUL", "DSET", "DMNMX", "DMMA", "MUFU.RCP64", "MUFU.RSQ64")


def _report(cuda, kernel):
    wp.load_module(kernel.module, device=cuda, block_dim=128)
    return inspect_cubin(kernel_cubin(kernel, cuda, 128), include_operations=True)


def _assert_binary32(report):
    for entry in report:
        instructions = entry["operations"]
        assert not [op for op in instructions if op.startswith(FP64) or ".F64" in op], entry["name"]


def _assert_only_cuda_callees(report):
    for entry in report:
        # Warp may use CUDA's internal helpers, for example 64-bit launch index division.
        callees = [name for name in entry["callees"] if not name.startswith("$__internal_")]
        assert not callees, callees


def test_binary32_check_rejects_double_matrix_opcode():
    with pytest.raises(AssertionError, match="matrix"):
        _assert_binary32([{"name": "matrix", "operations": ["DMMA.884"]}])


def test_cubin_inspection_detects_local_device_function(cuda):
    @wp.func_native("return fixture_noinline(value);")
    def call(value: float) -> float: ...

    @wp.kernel(module="unique", enable_backward=False)
    def kernel(values: wp.array(dtype=float)):
        values[wp.tid()] = call(values[wp.tid()])

    preamble = """
    __device__ __noinline__ float fixture_noinline(float x) { return __fadd_rn(x, x); }
    """
    wp.set_module_options({"cuda_output": "cubin", "extra_build_options":
                           wp.ModuleBuildOptions(extra_cuda_preamble=preamble)}, module=kernel.module)
    report = _report(cuda, kernel)
    with pytest.raises(AssertionError, match="fixture_noinline"):
        _assert_only_cuda_callees(report)


def test_precision_headers_device_link(cuda, tmp_path):
    nvcc = Path(shutil.which("nvcc") or Path(sys.executable).with_name("nvcc"))
    if not nvcc.is_file():
        pytest.skip("nvcc is required for separate CUDA compilation and device linking")
    arch = f"sm_{cuda.get_cuda_compile_arch()}"
    command = [nvcc, "-arch", arch, "-std=c++17"]
    # The lab's Conda nvcc defaults to a host compiler from its own sysroot.
    if host_compiler := shutil.which("g++", path=os.defpath):
        command.extend(["-ccbin", host_compiler])
    objects = []
    for name in ("first", "second"):
        source = tmp_path / f"{name}.cu"
        source.write_text(f"""
        {HEADERS.to_build_options().extra_cuda_preamble}
        __global__ void {name}(float x, int* result) {{
            #if defined(__CUDA_ARCH__)
            *result = bvh::orient2d_sign({{0, 0}}, {{x, 1}}, {{1, x}});
            #endif
        }}
        """)
        object_file = source.with_suffix(".o")
        subprocess.run([*command, "-dc", source, "-o", object_file], check=True)
        objects.append(object_file)
    subprocess.run([*command, "-dlink", *objects, "-o", tmp_path / "linked.o"], check=True)


@pytest.mark.parametrize("op", SCALAR, ids=lambda op: op.name)
def test_fp32_matches_handwritten_sass(cuda, op):
    policy, = _report(cuda, operation_kernel(op.fp32))
    scalar, = _report(cuda, operation_kernel(op.twin))
    assert policy["sass"] == scalar["sass"]
    assert policy["registers"] == scalar["registers"]
    assert policy["stack_bytes"] == scalar["stack_bytes"] == 0


@pytest.mark.parametrize("op", ARITHMETIC, ids=lambda op: op.name)
def test_arithmetic_has_no_fp64_or_local_storage(cuda, op):
    for policy in ("Fp32", "Cfp32"):
        report = _report(cuda, operation_kernel(op.expression(policy)))
        _assert_binary32(report)
        for entry in report:
            assert entry["stack_bytes"] == entry["spill_bytes"] == 0


@pytest.mark.parametrize("op", PREDICATES, ids=lambda op: op.name)
def test_predicate_refinement_is_inlined_binary32(cuda, op):
    report = _report(cuda, operation_kernel(op.fp32))
    _assert_binary32(report)
    _assert_only_cuda_callees(report)


def test_ops_codegen_ledger_hit_loads_all_modules(cuda, tmp_path, monkeypatch):
    op = next(op for op in PREDICATES if op.name == "orient2d_sign")
    empty_sum = next(op for op in SCALAR if op.name == "sum_0")
    cases = {op.name, empty_sum.name}
    args = SimpleNamespace(codegen_only=True, select=sorted(cases), output=tmp_path / "report",
                           launches=1, repeats=1, warmups=1)
    monkeypatch.setattr(ops, "gpu_environment", lambda index: {"uuid": str(cuda.uuid)})
    monkeypatch.setattr(ops, "environment", dict)
    monkeypatch.setattr(ops, "record_path", lambda **kwargs: tmp_path / "ledger")

    assert ops.run(args) == 0
    report = (args.output / "ops.json").read_text()
    rows = json.loads(report)["rows"]
    latency, = [row for row in rows if row["operation"] == op.name and row["workload"] == "latency"]
    assert latency["input_case"] == "easy_fixture_row_0"
    assert "hard_lanes" not in latency and "stage_rates" not in latency
    mixes = [row for row in rows if row["operation"] == op.name and row["workload"] == "throughput"]
    assert [row["hard_lanes"] for row in mixes] == [0, 1, 4, 16]
    sums = [row for row in rows if row["operation"] == empty_sum.name]
    assert len(sums) == 4
    assert all(row["timing_status"] == "not_applicable" for row in sums)

    modules = []
    load = wp.load_module

    def load_module(module, **kwargs):
        modules.append(module)
        return load(module, **kwargs)

    monkeypatch.setattr(wp, "load_module", load_module)
    monkeypatch.setattr(ops, "_resources", lambda *args: pytest.fail("ledger hit repeated cubin inspection"))
    assert ops.run(args) == 0
    assert (args.output / "ops.json").read_text() == report
    expressions = (op.fp32, empty_sum.fp32, empty_sum.cfp32)
    expected = {operation_kernel(expr).module for expr in expressions}
    expected.add(operation_kernel(op.twin.replace("RECORD", "true")).module)
    expected.update(chain_kernel(expr, chains).module for expr in expressions for chains in (1, 4))
    assert set(modules) == expected
