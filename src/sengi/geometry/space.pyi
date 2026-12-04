"""Typed contracts for the built-in 2D and 3D space records."""
from dataclasses import dataclass
from typing import Literal

import numpy as np
import warp as wp

from sengi.warp.contracts import BoxMeasure, DirectRayBox, PointPair, PreparedRayBox, Ray, WarpFunction, WarpType
from sengi.util.headers import NativeHeaders


@dataclass(frozen=True, init=False)
class Space2:
    dimension: Literal[2]
    point_type: WarpType[wp.vec2]
    point_shape: tuple[Literal[2]]
    point_pair_shape: tuple[Literal[2], Literal[2]]
    point_pair_type: WarpType[PointPair]
    embed_point: WarpFunction[[wp.vec2], wp.vec3]
    embed_direction: WarpFunction[[wp.vec2], wp.vec3]
    project_point: WarpFunction[[wp.vec3], wp.vec2]
    morton_bits: Literal[48]
    morton_code: WarpFunction[[wp.vec2, wp.vec2, wp.vec2], wp.uint64]
    point_pair_row: WarpFunction[[PointPair, int], wp.vec2]
    prepare_ray: WarpFunction[[wp.vec2, wp.vec2], Ray]
    ray_box: DirectRayBox
    forward_ray_box: DirectRayBox
    valid_ray: WarpFunction[[wp.vec2, wp.vec2, float, float, int, int, bool, bool], bool]
    box_score: WarpFunction[[wp.vec2, wp.vec3, wp.vec3], float]
    conservative_box_score: WarpFunction[[wp.vec2, wp.vec3, wp.vec3], float]
    box_distance_sq: WarpFunction[[wp.vec2, wp.vec3, wp.vec3], float]
    positive_x_ray_overlaps_box: WarpFunction[[wp.vec2, wp.vec3, wp.vec3], bool]
    native: NativeHeaders

    def embed_points_np(self, points: np.ndarray) -> np.ndarray: ...
    def project_points_np(self, points: np.ndarray) -> np.ndarray: ...
    def sah_measure_for(self, lower: np.ndarray, upper: np.ndarray) -> tuple[float, BoxMeasure]: ...


@dataclass(frozen=True, init=False)
class Space3:
    dimension: Literal[3]
    point_type: WarpType[wp.vec3]
    point_shape: tuple[Literal[3]]
    point_pair_shape: tuple[Literal[2], Literal[3]]
    point_pair_type: WarpType[PointPair]
    embed_point: WarpFunction[[wp.vec3], wp.vec3]
    embed_direction: WarpFunction[[wp.vec3], wp.vec3]
    project_point: WarpFunction[[wp.vec3], wp.vec3]
    morton_bits: Literal[63]
    morton_code: WarpFunction[[wp.vec3, wp.vec3, wp.vec3], wp.uint64]
    point_pair_row: WarpFunction[[PointPair, int], wp.vec3]
    prepare_ray: WarpFunction[[wp.vec3, wp.vec3], Ray]
    ray_box: DirectRayBox
    forward_ray_box: PreparedRayBox[wp.vec3]
    valid_ray: WarpFunction[[wp.vec3, wp.vec3, float, float, int, int, bool, bool], bool]
    box_score: WarpFunction[[wp.vec3, wp.vec3, wp.vec3], float]
    conservative_box_score: WarpFunction[[wp.vec3, wp.vec3, wp.vec3], float]
    box_distance_sq: WarpFunction[[wp.vec3, wp.vec3, wp.vec3], float]
    positive_x_ray_overlaps_box: WarpFunction[[wp.vec3, wp.vec3, wp.vec3], bool]
    native: NativeHeaders

    def embed_points_np(self, points: np.ndarray) -> np.ndarray: ...
    def project_points_np(self, points: np.ndarray) -> np.ndarray: ...
    def sah_measure_for(self, lower: np.ndarray, upper: np.ndarray) -> tuple[float, BoxMeasure]: ...
