"""SASS and resource checks for the native operation specializations."""

import pytest
import warp as wp

from benchmarks.codegen import inspect_cubin, kernel_cubin
from benchmarks.ops_kernels import OPERATIONS, operation_kernel
from tests.util.test_precision_ops import cuda

SCALAR = [op for op in OPERATIONS if op.group in {"B", "C"}]
ARITHMETIC = [op for op in OPERATIONS if op.group != "D"]
PREDICATES = [op for op in OPERATIONS if op.group == "D"]
FP64 = ("DADD", "DFMA", "DMUL", "DSET", "DMNMX", "MUFU.RCP64", "MUFU.RSQ64")


def _report(cuda, kernel):
    wp.load_module(kernel.module, device=cuda, block_dim=128)
    return inspect_cubin(kernel_cubin(kernel, cuda, 128), include_operations=True)


def _assert_binary32(report):
    for entry in report:
        instructions = entry["operations"]
        assert not [op for op in instructions if op.startswith(FP64) or ".F64" in op], entry["name"]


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
    callees = [entry["name"] for entry in report if not entry["name"].endswith("_cuda_kernel_forward")]
    # Only CUDA's internal helpers (Warp's 64-bit launch index division) stay out of line.
    assert all(name.startswith("$__internal_") for name in callees), callees
