"""Native headers for the 2D and 3D space point operations."""

from sengi.util.headers import package_headers
from sengi.util.precision import FP32


POINT_OPERATIONS_HEADERS = package_headers("geometry", "space.h").merged(FP32.native)
SEGMENT_DISTANCE_HEADERS = package_headers("geometry", "segment_distance.h").merged(POINT_OPERATIONS_HEADERS)
