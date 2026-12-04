"""Shared native operation harness for benchmarks and GPU verification."""

from dataclasses import dataclass
from functools import lru_cache

import warp as wp

from sengi.util.precision import HEADERS


@dataclass(frozen=True)
class Operation:
    group: str
    name: str
    fp32: str
    cfp32: str
    twin: str = ""

    def expression(self, policy):
        return {"Fp32": self.fp32, "Cfp32": self.cfp32, "scalar": self.twin}[policy]


def _policies(group, name, arguments, twin, *, scalar=None, compensated=None):
    return Operation(group, name, f"bvh::Fp32::{scalar or name}({arguments})",
                     compensated or f"bvh::Cfp32::{name}({arguments})", twin)


def _vec(first, n):
    return "bvh::PrecisionVec" + str(n) + "<float>{" + ", ".join(
        f"v[{i}]" for i in range(first, first + n)
    ) + "}"


def _dot(first, second, n):
    expr = f"__fmul_rn(v[{first}], v[{second}])"
    for i in range(1, n):
        expr = f"__fmaf_rn(v[{first+i}], v[{second+i}], {expr})"
    return expr


def _minor(a, b, i, j):
    return f"__fsub_rn(__fmul_rn({a[i]}, {b[j]}), __fmul_rn({a[j]}, {b[i]}))"


def _cross(a, b):
    return [_minor(a, b, i, j) for i, j in ((1, 2), (2, 0), (0, 1))]


def _lambda(statements, result):
    return "[&]() { " + " ".join(statements) + f" return {result}; }}()"


def _bind(names, expressions):
    return [f"const float {name} = {expr};" for name, expr in zip(names, expressions, strict=True)]


def _load(n):
    variables = [f"x{i}" for i in range(n)]
    return variables, _bind(variables, [f"v[{i}]" for i in range(n)])


def _diff_rows(a, b):
    return [f"__fsub_rn({x}, {y})" for x, y in zip(a, b, strict=True)]


def _squared_distance(n):
    variables, loads = _load(2*n)
    d = list("xyz")[:n]
    terms = _bind(d, _diff_rows(variables[:n], variables[n:]))
    result = f"__fmul_rn({d[0]}, {d[0]})"
    for term in d[1:]:
        result = f"__fmaf_rn({term}, {term}, {result})"
    return _lambda(loads + terms, result)


def _scalar_det(n, orient):
    variables, statements = _load(n*(n+int(orient)))
    if orient:
        point = variables[:n]
        rows = [list(c)[:n] for c in ("abc", "def", "ghi")[:n]]
        for i, row in enumerate(rows, 1):
            statements.extend(_bind(row, _diff_rows(variables[i*n:(i+1)*n], point)))
    else:
        rows = [variables[i*n:(i+1)*n] for i in range(n)]
    if n == 2:
        return _lambda(statements, _minor(rows[0], rows[1], 0, 1))
    a, b, c = rows
    statements.extend(_bind("xyz", _cross(a, b)))
    return _lambda(statements,
                   f"__fmaf_rn(z, {c[2]}, __fmaf_rn(y, {c[1]}, __fmul_rn(x, {c[0]})))")


def _words(first, n):
    return [f"v[{i}]" for i in range(first, first + n)]


def _scalar_ops():
    a, b = "bvh::FloatPair{v[0], v[1]}", "bvh::FloatPair{v[2], v[3]}"
    for name in ("two_sum", "fast_two_sum", "two_diff", "two_prod"):
        expr = f"bvh::{name}(v[0], v[1])"
        yield Operation("A", name, expr, expr)
    yield _policies("B", "from_float", "v[0]", "v[0]")
    yield _policies("B", "normalize", "v[0], v[1]", "__fadd_rn(v[0], v[1])")
    yield _policies("B", "sign", "v[0]", "(v[0] > 0.0f) - (v[0] < 0.0f)",
                    compensated=f"bvh::Cfp32::sign({a})")
    for kind, right in (("float", "v[2]"), ("pair", b)):
        yield _policies("B", f"compare_{kind}", "v[0], v[2]",
                        "(v[0] > v[2]) - (v[0] < v[2])", scalar="compare",
                        compensated=f"bvh::Cfp32::compare({a}, {right})")
        for name, intrinsic in (("add", "fadd"), ("mul", "fmul"), ("div", "fdiv")):
            yield _policies("B", f"{name}_{kind}", "v[0], v[2]",
                            f"__{intrinsic}_rn(v[0], v[2])", scalar=name,
                            compensated=f"bvh::Cfp32::{name}({a}, {right})")
    yield _policies("B", "sub_pair", "v[0], v[2]", "__fsub_rn(v[0], v[2])", scalar="sub",
                    compensated=f"bvh::Cfp32::sub({a}, {b})")
    yield _policies("B", "sqrt", "v[0]", "__fsqrt_rn(v[0])", compensated=f"bvh::Cfp32::sqrt({a})")
    for mode in ("nearest", "down", "up"):
        method = f"bvh::round_value<bvh::Round::{mode}>"
        yield Operation("B", f"round_{mode}", f"{method}(v[0])", f"{method}({a})", "v[0]")
    for name, intrinsic, rounding in (("lower", "fsub_rd", "down"), ("upper", "fadd_ru", "up")):
        method = f"bvh::{name}_enclosure"
        yield Operation("B", method.split("::")[-1], f"{method}(v[0], v[2])",
                        f"{method}({a}, v[2])", f"__{intrinsic}(v[0], v[2])")
    method = "bvh::relative_error_enclosure"
    yield Operation("B", "relative_error_enclosure", f"{method}(v[0], v[2])", f"{method}({a}, v[2])",
                    "__fdiv_ru(__fmul_ru(fabsf(v[0]), v[2]), __fsub_rd(1.0f, v[2]))")


def _vector_ops():
    yield _policies("C", "diff_of_products", "v[0], v[1], v[2], v[3]",
                    "__fsub_rn(__fmul_rn(v[0], v[1]), __fmul_rn(v[2], v[3]))")
    for n in (2, 3):
        vec = _vec(0, n)
        args = f"{vec}, {_vec(n, n)}"
        yield _policies("C", f"dot{n}", args, _dot(0, n, n))
        yield _policies("C", f"squared_length{n}", vec, _dot(0, 0, n),
                        scalar="squared_length",
                        compensated=f"bvh::Cfp32::squared_length({vec})")
        yield _policies("C", f"squared_distance{n}", args, _squared_distance(n),
                        scalar="squared_distance",
                        compensated=f"bvh::Cfp32::squared_distance({args})")
        if n == 2:
            yield _policies("C", "cross2", args, _minor(_words(0, n), _words(n, n), 0, 1))
        else:
            cross = ", ".join(_cross(_words(0, n), _words(n, n)))
            yield _policies("C", "cross3", args, f"bvh::PrecisionVec3<float>{{{cross}}}")
    yield _policies("C", "det3", ", ".join(_vec(i, 3) for i in (0, 3, 6)),
                    _scalar_det(3, False))
    yield _policies("C", "orient2d", ", ".join(_vec(i, 2) for i in (0, 2, 4)),
                    _scalar_det(2, True))
    yield _policies("C", "orient3d", ", ".join(_vec(i, 3) for i in (0, 3, 6, 9)),
                    _scalar_det(3, True))
    for n in (0, 1, 2, 3, 8, 32, "count"):
        yield Operation("C", f"sum_{n}", f"bvh::Fp32::sum(v, {n})",
                        f"bvh::Cfp32::sum(v, {n})", f"plain_sum(v, {n})")


def _exact_ops():
    specs = {"orient2d_sign": (2, 3), "orient3d_sign": (3, 4), "det3_sign": (3, 3)}
    for name, (dimension, rows) in specs.items():
        args = ", ".join(_vec(i * dimension, dimension) for i in range(rows))
        public = f"bvh::{name}({args})"
        if dimension == 2:
            internal = f"bvh::precision_detail::orient2d_sign<RECORD>({args})"
        elif rows == 4:
            internal = f"bvh::precision_detail::sign3<RECORD, true>({args})"
        else:
            internal = f"bvh::precision_detail::sign3<RECORD, false>({{}}, {args})"
        yield Operation("D", name, public, public, internal)


OPERATIONS = (*_scalar_ops(), *_vector_ops(), *_exact_ops())


# A distinct hand-written sum shares the same input pointer and count as the policy.
PACK = """
    auto plain_sum = [](const float* terms, int n) {
        if (n == 0) return 0.0f;
        float result = terms[0];
        for (int i = 1; i < n; ++i) result = __fadd_rn(result, terms[i]);
        return result;
    };
    auto pack = [](auto value) {
        if constexpr (sizeof(value) == sizeof(bvh::PrecisionVec3<float>) ||
                      sizeof(value) == sizeof(bvh::PrecisionVec3<bvh::FloatPair>)) {
            return bvh::PrecisionVec3<bvh::FloatPair>{
                bvh::as_pair(value.x), bvh::as_pair(value.y), bvh::as_pair(value.z)};
        } else {
            return bvh::PrecisionVec3<bvh::FloatPair>{bvh::as_pair(value), {}, {}};
        }
    };
"""


STORE = """
    const auto value = pack(EXPRESSION);
    auto* out = wp::address(output, tid, 0);
    out[0] = value.x.hi;
    out[1] = value.x.lo;
    out[2] = value.y.hi;
    out[3] = value.y.lo;
    out[4] = value.z.hi;
    out[5] = value.z.lo;
"""


@lru_cache(maxsize=None)
def operation_kernel(expression, *, fast_math=False, preamble=""):
    """Compile one operation per thread with all result words observable."""
    snippet = PACK + "const auto* v = wp::address(inputs, tid, 0);\n" + STORE.replace("EXPRESSION", expression)

    @wp.func_native(snippet)
    def evaluate(inputs: wp.array2d(dtype=wp.float32), output: wp.array2d(dtype=wp.float32),
                 tid: int, count: int): ...

    @wp.kernel(module="unique", enable_backward=False)
    def operation(inputs: wp.array2d(dtype=wp.float32), count: int,
                  output: wp.array2d(dtype=wp.float32)):
        evaluate(inputs, output, wp.tid(), count)

    configure(operation, fast_math=fast_math, preamble=preamble)
    return operation


@lru_cache(maxsize=None)
def chain_kernel(expression, chains):
    body = PACK + """
    unsigned int bits[CHAINS] = {};
    for (int step = 0; step < steps; ++step) {
        #pragma unroll
        for (int chain = 0; chain < CHAINS; ++chain) {
            const auto* v = wp::address(inputs, tid & 63, 2 * chain + (bits[chain] & 1), 0);
            const auto value = pack(EXPRESSION);
            bits[chain] = __float_as_uint(value.x.hi) ^ __float_as_uint(value.x.lo) ^
                          __float_as_uint(value.y.hi) ^ __float_as_uint(value.y.lo) ^
                          __float_as_uint(value.z.hi) ^ __float_as_uint(value.z.lo);
        }
    }
    #pragma unroll
    for (int chain = 0; chain < CHAINS; ++chain)
        *wp::address(output, tid, chain) = bits[chain];
    """.replace("CHAINS", str(chains)).replace("EXPRESSION", expression)

    @wp.func_native(body)
    def evaluate(inputs: wp.array3d(dtype=wp.float32), output: wp.array2d(dtype=wp.uint32),
                 tid: int, steps: int, count: int): ...

    @wp.kernel(module="unique", enable_backward=False)
    def chain(inputs: wp.array3d(dtype=wp.float32), steps: int, count: int,
              output: wp.array2d(dtype=wp.uint32)):
        evaluate(inputs, output, wp.tid(), steps, count)

    configure(chain)
    return chain


def configure(kernel, *, fast_math=False, preamble=""):
    options = HEADERS.to_build_options()
    options.extra_cuda_preamble += preamble
    wp.set_module_options({"cuda_output": "cubin", "fast_math": fast_math,
                           "extra_build_options": options}, module=kernel.module)
