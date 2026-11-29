"""External structural primitives and typed callbacks use the public API."""
from sengi import bvh
from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from sengi.geometry.space import Space2, Space3
from sengi.metrics.nearest import Angular, Euclidean, NearestCallbacks, projected_euclidean
from sengi.primitives.points import Points
from sengi.primitives.spec import Primitive
from sengi.warp.contracts import as_warp_function, validate_warp_callbacks, warp_func
from sengi.queries.nearest import bind as bind_nearest


from tests.typing.warp_api.real_extension import (
    ExternalArrays, ExternalData, ExternalItem, ExternalPoints, external_bound,
    external_bounds, external_evaluate, external_load,
)


@pytest.mark.parametrize("descriptor", [False, True])
def test_external_primitive_callback_parity_and_canonical_cache(descriptor):
    primitive = ExternalPoints()
    if descriptor:
        @wp.func
        def closest(query: wp.vec3, item: ExternalItem):
            return item.position

        primitive = Primitive(
            space=Space3(), data_type=ExternalData, item_type=ExternalItem,
            euclidean=projected_euclidean(Space3(), ExternalData, external_load, closest),
            load=external_load, bounds_of_item=external_bounds,
            host_bounds=primitive.bounds, host_pack=primitive.pack,
        )
        with pytest.raises(FrozenInstanceError):
            primitive.space = Space2()
    policy = NearestCallbacks(external_evaluate, external_bound)
    explicit = bind_nearest(bvh.IndexSpec(primitive), policy)
    sugar = bind_nearest(bvh.IndexSpec(primitive), evaluate=external_evaluate, lower_bound=external_bound)
    assert explicit is sugar
    assert explicit.kernel is sugar.kernel
    assert policy.bind(primitive).node_bound is external_bound
    with pytest.raises(FrozenInstanceError):
        policy.evaluate = external_evaluate
    positions = jnp.array([[0., 1., 0.], [5., 0., 0.], [2., 2., 2.]], dtype=jnp.float32)
    queries = jnp.array([[[0., 0., 0.], [5., 2., 0.], [2., 2., 5.]]], dtype=jnp.float32)
    index = bvh.build(primitive, ExternalArrays(positions))
    builtin = Points(3)
    built_index = bvh.build(builtin, builtin.data(positions))
    run = jax.jit(explicit)
    assert run.lower(index.data, queries).as_text().count("stablehlo.custom_call") == 1
    actual = run(index.data, queries)
    expected = jax.jit(bind_nearest(built_index.spec, Euclidean()))(built_index.data, queries)
    np.testing.assert_allclose(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], np.square(expected[1]))
    np.testing.assert_array_equal(actual[2], expected[2])
    np.testing.assert_array_equal(actual[3], expected[3])
    np.testing.assert_allclose(actual[1], [[1., 4., 9.]])


@pytest.mark.parametrize("policy,message", [(Euclidean(), "Euclidean"), (Angular(), "endpoint")])
def test_external_primitive_reports_missing_capabilities(policy, message):
    with pytest.raises(TypeError, match=message):
        bind_nearest(bvh.IndexSpec(ExternalPoints()), policy)


def test_typed_bridge_keeps_warp_function_identity(monkeypatch):
    seen = []
    original = wp.func

    def record(function):
        result = original(function)
        seen.append(result)
        return result

    monkeypatch.setattr(wp, "func", record)

    @warp_func
    def identity(value: float) -> float:
        return value

    assert len(seen) == 1
    assert identity is seen[0]
    assert isinstance(identity, wp.Function)
    assert as_warp_function(identity) is identity
    with pytest.raises(TypeError, match="Warp Function"):
        as_warp_function(lambda value: value)


def test_validate_warp_callbacks():
    validate_warp_callbacks(external_evaluate, None, external_bound)
    with pytest.raises(TypeError, match="Warp Function"):
        validate_warp_callbacks(external_evaluate, None, lambda value: value)


def test_typed_builtin_evaluator_compiles_and_uses_raw_scores():
    from tests.typing.warp_api.real_extension import builtin_evaluate

    primitive = Points(3)
    built_index = bvh.build(primitive, primitive.data([[0., 0., 0.], [8., 0., 0.]]))
    callbacks = NearestCallbacks(builtin_evaluate, external_bound)
    explicit = bind_nearest(built_index.spec, callbacks)
    assert explicit.kernel is bind_nearest(
        built_index.spec, evaluate=builtin_evaluate, lower_bound=external_bound).kernel
    point, score, index, status = jax.jit(explicit)(built_index.data, jnp.array([[2., 0., 0.], [8., 3., 0.]]))
    np.testing.assert_allclose(point, [[0., 0., 0.], [8., 0., 0.]])
    np.testing.assert_allclose(score, [4., 9.])
    np.testing.assert_array_equal(index, [0, 1])
    np.testing.assert_array_equal(status, [1, 1])
