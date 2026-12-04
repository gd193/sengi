"""Device helpers for scalar geometry values."""
import warp as wp

from sengi.util.headers import package_headers


@wp.func_native("return bvh::quiet_nan();")
def quiet_nan() -> float:
    """Return a float32 quiet NaN in device code."""
    ...


NAN_HEADERS = package_headers("geometry", "scalars.h")
