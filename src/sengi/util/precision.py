"""Native precision operations for CUDA device callbacks."""

from sengi.util.headers import NativeHeaders, package_headers

HEADERS: NativeHeaders = package_headers(
    "util", "exact_sign.h",
    dependencies=("util/native/eft.h", "util/native/double_word.h", "util/native/compensated.h"),
)

# The module itself can be passed as a native provider.
native = HEADERS
