"""Bind-time selection of the native float32 arithmetic policy."""

from dataclasses import dataclass

from sengi.util.headers import NativeHeaders, package_headers


@dataclass(frozen=True)
class Arithmetic:
    """A C++ arithmetic type and the headers required to instantiate it."""

    name: str
    native_type: str
    native: NativeHeaders


_HEADERS = package_headers(
    "util", "compensated.h",
    dependencies=("util/native/eft.h", "util/native/double_word.h", "util/native/precision_rounding.h"),
)

FP32 = Arithmetic("fp32", "bvh::Fp32", _HEADERS)
CFP32 = Arithmetic("cfp32", "bvh::Cfp32", _HEADERS)


def normalize_arithmetic(arithmetic: Arithmetic) -> Arithmetic:
    """Validate the policy before binding and return its canonical value."""
    if isinstance(arithmetic, Arithmetic):
        if arithmetic == FP32:
            return FP32
        if arithmetic == CFP32:
            return CFP32
    raise TypeError("arithmetic must be FP32 or CFP32")
