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


def _empty_cold_call(name):
    is_2d = name.startswith("orient2d")
    orient = not name.startswith("det3")
    axes = "xy" if is_2d else "xyz"
    vectors = "pab" if is_2d else "pabc"
    n = len(axes)
    vector = f"bvh::precision_detail::Vec{n}"
    declarations = ", ".join(f"{vector} {arg}" for arg in vectors)
    points = vectors if orient else vectors[1:]
    rows = len(points)
    data = ", ".join("{" + ", ".join(f"{p}.{axis}" for axis in axes) + "}" for p in points)
    names = ", ".join(vectors)
    result_sign = "result.sign" if is_2d else "result"
    parameter = ", result.permanent" if is_2d else ""
    if is_2d:
        attempt = f"bvh::precision_detail::try_orient2d_sign({names})"
    else:
        attempt = f"bvh::precision_detail::try_sign3<{str(orient).lower()}>({names})"
    args = ", ".join(f"{vector}{{{', '.join(f'v[{i*n+j}]' for j in range(n))}}}"
                     for i in range(len(vectors) - int(not orient)))
    if not orient:
        args = "{}, " + args
    preamble = f"""
    using Datum = bvh::precision_detail::SignRows<{n}, {rows}>;
    __device__ __noinline__ int empty_refinement(Datum& data) {{
        int result;
        asm volatile("mov.s32 %0, 0;" : "=r"(result) : "l"(&data));
        return result;
    }}
    __device__ __forceinline__ int reference_sign({declarations}) {{
        const auto result = {attempt};
        if ({result_sign} != bvh::precision_detail::undecided)
            return {result_sign};
        Datum data{{{{{data}}}{parameter}}};
        return empty_refinement(data);
    }}
    """
    return preamble, f"reference_sign({args})"


@pytest.mark.parametrize("op", PREDICATES, ids=lambda op: op.name)
def test_predicate_has_isolated_binary32_refinement(cuda, op):
    report = _report(cuda, operation_kernel(op.fp32))
    _assert_binary32(report)
    preamble, expression = _empty_cold_call(op.name)
    reference = _report(cuda, operation_kernel(expression, preamble=preamble))
    caller, = (entry for entry in report if entry["name"].endswith("_cuda_kernel_forward"))
    baseline, = (entry for entry in reference if entry["name"].endswith("_cuda_kernel_forward"))
    assert any(opcode.startswith("CALL") for opcode in caller["operations"])
    assert any(opcode.startswith("CALL") for opcode in baseline["operations"])
    assert abs(caller["registers"] - baseline["registers"]) <= 2, (
        caller["registers"], baseline["registers"]
    )
