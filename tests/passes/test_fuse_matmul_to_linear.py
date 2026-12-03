import coremltools as ct
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.testing_utils import (
    assert_model_is_valid,
    get_op_types_in_program,
)
from flax import nnx

from tests.passes.helpers import apply_pass, ops_of_type, predict
from tests.utils import get_model_instruction_types, run_and_compare

PASS_NAME = "common::fuse_matmul_to_linear"
K, N = 16, 24


def _apply(prog):
    """Run the pass (and DCE); returns the program as it was before."""
    return apply_pass(prog, PASS_NAME)


def _weight(shape=(N, K), seed=0):
    return np.random.RandomState(seed).randn(*shape).astype(np.float32)


def _bias(shape=(N,), seed=1):
    return np.random.RandomState(seed).randn(*shape).astype(np.float32)


def _dense(x, weight, bias=None, flat_shape=None, out_shape=None):
    """What `op_dot_general` emits for a dense layer, plus the bias `add`."""
    if flat_shape is not None:
        x = mb.reshape(x=x, shape=flat_shape)
    y = mb.matmul(x=x, y=weight, transpose_x=False, transpose_y=True)
    if out_shape is not None:
        y = mb.reshape(x=y, shape=out_shape)
    if bias is not None:
        y = mb.add(x=y, y=bias)
    return y


def _random(shape, seed=2):
    return np.random.RandomState(seed).randn(*shape).astype(np.float32)


class TestFuseMatmulToLinear:
    """Unit tests on hand-built MIL programs."""

    def test_reshape_sandwich_with_bias_becomes_one_linear(self):
        weight, bias = _weight(), _bias()

        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return _dense(x, weight, bias.reshape(1, 1, N), flat_shape=[12, K], out_shape=[4, 3, N])

        x = _random((4, 3, K))
        before = _apply(prog)
        assert get_op_types_in_program(prog) == ["linear"]
        linear = ops_of_type(prog, "linear")[0]
        assert linear.x is prog.functions["main"].inputs["x"]
        np.testing.assert_array_equal(linear.weight.val, weight)
        np.testing.assert_array_equal(linear.bias.val, bias)
        expected = predict(before, x=x)
        np.testing.assert_allclose(predict(prog, x=x), expected, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(expected, x @ weight.T + bias, rtol=1e-4, atol=1e-4)

    def test_without_bias(self):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return _dense(x, weight, flat_shape=[12, K], out_shape=[4, 3, N])

        _apply(prog)
        assert get_op_types_in_program(prog) == ["linear"]
        x = _random((4, 3, K))
        np.testing.assert_allclose(predict(prog, x=x), x @ weight.T, rtol=1e-4, atol=1e-4)

    def test_rank2_input_needs_no_reshape(self):
        weight, bias = _weight(), _bias()

        @mb.program(input_specs=[mb.TensorSpec(shape=(5, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return _dense(x, weight, bias)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["linear"]
        x = _random((5, K))
        np.testing.assert_allclose(predict(prog, x=x), x @ weight.T + bias, rtol=1e-4, atol=1e-4)

    def test_rank1_input(self):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(K,))], opset_version=ct.target.iOS18)
        def prog(x):
            return _dense(x, weight)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["linear"]
        x = _random((K,))
        np.testing.assert_allclose(predict(prog, x=x), weight @ x, rtol=1e-4, atol=1e-4)

    def test_untransposed_weight_is_transposed(self):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(5, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.matmul(x=x, y=weight.T.copy(), transpose_x=False, transpose_y=False)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["linear"]
        np.testing.assert_array_equal(ops_of_type(prog, "linear")[0].weight.val, weight)

    def test_bias_on_the_left_and_scalar_bias(self):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(5, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.add(x=np.float32(0.5), y=_dense(x, weight))

        _apply(prog)
        assert get_op_types_in_program(prog) == ["linear"]
        np.testing.assert_allclose(ops_of_type(prog, "linear")[0].bias.val, np.full(N, 0.5, np.float32))

    def test_rank4_input_keeps_the_reshapes_but_absorbs_the_bias_across_them(self):
        """`linear` takes at most rank 3: the flattened input stays, the reshape back
        is re-emitted after the `linear`, and the bias crosses it."""
        weight, bias = _weight(), _bias()

        @mb.program(input_specs=[mb.TensorSpec(shape=(2, 4, 3, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return _dense(x, weight, bias, flat_shape=[24, K], out_shape=[2, 4, 3, N])

        _apply(prog)
        assert get_op_types_in_program(prog) == ["reshape", "linear", "reshape"]
        np.testing.assert_array_equal(ops_of_type(prog, "linear")[0].bias.val, bias)
        x = _random((2, 4, 3, K))
        np.testing.assert_allclose(predict(prog, x=x), x @ weight.T + bias, rtol=1e-4, atol=1e-4)

    def test_output_reshape_that_changes_the_last_dim_is_kept(self):
        """A reshape that splits the output columns is not a row regrouping; the
        bias after it must stay where it is."""
        weight = _weight()
        bias = _bias((4, 6))

        @mb.program(input_specs=[mb.TensorSpec(shape=(5, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return _dense(x, weight, bias, out_shape=[5, 4, 6])

        _apply(prog)
        assert get_op_types_in_program(prog) == ["linear", "reshape", "add"]
        x = _random((5, K))
        expected = (x @ weight.T).reshape(5, 4, 6) + bias
        np.testing.assert_allclose(predict(prog, x=x), expected, rtol=1e-4, atol=1e-4)

    def test_input_reshape_that_changes_the_last_dim_is_kept(self):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, 8, 2))], opset_version=ct.target.iOS18)
        def prog(x):
            return _dense(x, weight, flat_shape=[12, K], out_shape=[4, 3, N])

        _apply(prog)
        assert get_op_types_in_program(prog) == ["reshape", "linear", "reshape"]
        x = _random((4, 3, 8, 2))
        np.testing.assert_allclose(predict(prog, x=x), x.reshape(4, 3, K) @ weight.T, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "bias_shape",
        [
            (5, N),      # varies along a row axis
            (1, 1, N),   # would broadcast the (5, N) result up to rank 3
        ],
    )
    def test_bias_that_is_not_per_column_is_left_alone(self, bias_shape):
        weight = _weight()
        bias = _bias(bias_shape)

        @mb.program(input_specs=[mb.TensorSpec(shape=(5, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return _dense(x, weight, bias)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["linear", "add"]
        np.testing.assert_array_equal(ops_of_type(prog, "linear")[0].bias.val, np.zeros(N, np.float32))

    def test_dynamic_weight_is_left_alone(self):
        @mb.program(
            input_specs=[mb.TensorSpec(shape=(5, K)), mb.TensorSpec(shape=(N, K))], opset_version=ct.target.iOS18
        )
        def prog(x, w):
            return mb.matmul(x=x, y=w, transpose_y=True)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["matmul"]

    def test_weight_on_the_left_with_the_output_transpose_is_fused(self):
        """A vmapped `W @ x` (equinox's `Linear`): `(N, rows)` moved back to
        `(rows..., N)` by a reshape and a transpose."""
        weight, bias = _weight(), _bias()

        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, K))], opset_version=ct.target.iOS18)
        def prog(x):
            flat = mb.reshape(x=x, shape=[12, K])
            mm = mb.matmul(x=weight, y=flat, transpose_y=True)
            out = mb.transpose(x=mb.reshape(x=mm, shape=[N, 4, 3]), perm=[1, 2, 0])
            return mb.add(x=out, y=bias)

        before = _apply(prog)
        assert get_op_types_in_program(prog) == ["linear"]
        x = _random((4, 3, K))
        np.testing.assert_allclose(predict(prog, x=x), predict(before, x=x), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(predict(prog, x=x), x @ weight.T + bias, rtol=1e-4, atol=1e-4)

    def test_weight_on_the_left_rank2(self):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(5, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.transpose(x=mb.matmul(x=weight, y=x, transpose_y=True), perm=[1, 0])

        _apply(prog)
        assert get_op_types_in_program(prog) == ["linear"]

    def test_weight_on_the_left_without_the_transpose_is_left_alone(self):
        """`W @ x` on its own multiplies along the other axis: the result is the
        transposed `linear`, which this pass does not emit."""
        weight = _weight((N, K))

        @mb.program(input_specs=[mb.TensorSpec(shape=(K, 5))], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.matmul(x=weight, y=x)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["matmul"]

    @pytest.mark.parametrize("perm", [[0, 2, 1], [2, 0, 1], [2, 1, 0]])
    def test_weight_on_the_left_with_another_transpose_is_left_alone(self, perm):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(12, K))], opset_version=ct.target.iOS18)
        def prog(x):
            mm = mb.matmul(x=weight, y=x, transpose_y=True)
            return mb.transpose(x=mb.reshape(x=mm, shape=[N, 4, 3]), perm=perm)

        _apply(prog)
        assert "linear" not in get_op_types_in_program(prog)

    def test_weight_on_the_left_with_a_reshape_mixing_n_is_left_alone(self):
        """The reshape must keep `N` as the leading axis -- otherwise it mixes
        output columns into the row axes."""
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(12, K))], opset_version=ct.target.iOS18)
        def prog(x):
            mm = mb.matmul(x=weight, y=x, transpose_y=True)
            return mb.transpose(x=mb.reshape(x=mm, shape=[12, 4, 6]), perm=[1, 2, 0])

        _apply(prog)
        assert "linear" not in get_op_types_in_program(prog)

    def test_transposed_x_is_left_alone(self):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(K, 5))], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.matmul(x=x, y=weight, transpose_x=True, transpose_y=True)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["matmul"]

    def test_batched_weight_is_left_alone(self):
        weight = _weight((2, N, K))

        @mb.program(input_specs=[mb.TensorSpec(shape=(2, 5, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.matmul(x=x, y=weight, transpose_y=True)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["matmul"]

    def test_rank4_input_without_reshape_is_left_alone(self):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(2, 4, 3, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.matmul(x=x, y=weight, transpose_y=True)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["matmul"]

    def test_shared_weight_needing_a_transpose_is_left_alone(self):
        """Transposing a weight another op also reads would store it twice."""
        weight = _weight((K, N))

        @mb.program(input_specs=[mb.TensorSpec(shape=(5, K))], opset_version=ct.target.iOS18)
        def prog(x):
            w = mb.const(val=weight)
            return mb.matmul(x=x, y=w), mb.reduce_sum(x=w)

        _apply(prog)
        assert "matmul" in get_op_types_in_program(prog)
        assert "linear" not in get_op_types_in_program(prog)

    def test_shared_weight_in_the_right_layout_is_shared(self):
        weight = _weight()

        @mb.program(input_specs=[mb.TensorSpec(shape=(5, K)), mb.TensorSpec(shape=(7, K))], opset_version=ct.target.iOS18)
        def prog(x, z):
            w = mb.const(val=weight)
            return mb.matmul(x=x, y=w, transpose_y=True), mb.matmul(x=z, y=w, transpose_y=True)

        _apply(prog)
        linears = ops_of_type(prog, "linear")
        assert len(linears) == 2
        assert linears[0].weight is linears[1].weight

    def test_intermediate_with_another_consumer_stops_the_chain(self):
        """The reshape output is also returned, so the bias cannot be folded into
        a value it no longer is."""
        weight, bias = _weight(), _bias()

        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, K))], opset_version=ct.target.iOS18)
        def prog(x):
            flat = mb.reshape(x=x, shape=[12, K])
            mm = mb.matmul(x=flat, y=weight, transpose_y=True)
            out = mb.reshape(x=mm, shape=[4, 3, N])
            return mb.add(x=out, y=bias), out

        _apply(prog)
        ops = get_op_types_in_program(prog)
        assert ops.count("linear") == 1
        assert ops.count("add") == 1
        x = _random((4, 3, K))
        model = ct.convert(
            prog, source="milinternal", minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_ONLY, compute_precision=ct.precision.FLOAT32,
            pass_pipeline=ct.PassPipeline.EMPTY,
        )
        outputs = model.predict({"x": x})
        out_names = [o.name for o in model.get_spec().description.output]
        np.testing.assert_allclose(outputs[out_names[0]], x @ weight.T + bias, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(outputs[out_names[1]], x @ weight.T, rtol=1e-4, atol=1e-4)

    def test_fp16_is_fused(self):
        weight = _weight().astype(np.float16)

        @mb.program(
            input_specs=[mb.TensorSpec(shape=(4, 3, K), dtype=types.fp16)], opset_version=ct.target.iOS18
        )
        def prog(x):
            return _dense(x, weight, flat_shape=[12, K], out_shape=[4, 3, N])

        _apply(prog)
        assert get_op_types_in_program(prog) == ["linear"]
        assert ops_of_type(prog, "linear")[0].outputs[0].dtype == types.fp16

    def test_fused_inside_nested_block(self):
        weight = _weight()

        @mb.program(
            input_specs=[mb.TensorSpec(shape=(5, K)), mb.TensorSpec(shape=(1,), dtype=types.bool)],
            opset_version=ct.target.iOS18,
        )
        def prog(x, pred):
            def true_fn():
                return _dense(x, weight)

            def false_fn():
                return _dense(x, weight * 2.0)

            return mb.cond(pred=mb.squeeze(x=pred), _true_fn=true_fn, _false_fn=false_fn)

        _apply(prog)
        ops = get_op_types_in_program(prog, recurse=True)
        assert ops.count("linear") == 2
        assert "matmul" not in ops

    def test_is_idempotent(self):
        weight, bias = _weight(), _bias()

        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, K))], opset_version=ct.target.iOS18)
        def prog(x):
            return _dense(x, weight, bias, flat_shape=[12, K], out_shape=[4, 3, N])

        _apply(prog)
        first = get_op_types_in_program(prog)
        _apply(prog)
        assert get_op_types_in_program(prog) == first
        assert_model_is_valid(
            prog, {"x": (4, 3, K)}, minimum_deployment_target=ct.target.iOS18, backend=("mlprogram", "fp32")
        )


def _non_instruction(op_type):
    return op_type == "const"


class TestFuseMatmulToLinearEndToEnd:
    """Through the real converter and pipeline."""

    @pytest.mark.parametrize("shape", [(5, K), (4, 3, K)])
    def test_dense_with_bias_is_a_single_linear(self, shape):
        weight, bias = jnp.asarray(_weight()), jnp.asarray(_bias())

        cml_model = run_and_compare(
            lambda x: x @ weight.T + bias, [jax.ShapeDtypeStruct(shape, jnp.float32)], atol=1e-4, rtol=1e-4
        )
        assert [op for op in get_model_instruction_types(cml_model) if not _non_instruction(op)] == ["linear"]

    def test_attention_projections_without_bias(self):
        """Q/K/V projections without bias around a fused attention: the projections
        become `linear`, the attention itself still fuses."""
        wq, wk, wv, wo = (jnp.asarray(_weight((K, K), seed)) for seed in range(4))

        def attention(x):
            q, k, v = x @ wq.T, x @ wk.T, x @ wv.T
            scores = jnp.einsum("btd,bsd->bts", q, k) / jnp.sqrt(jnp.float32(K))
            out = jnp.einsum("bts,bsd->btd", jax.nn.softmax(scores, axis=-1), v)
            return out @ wo.T

        cml_model = run_and_compare(attention, [jax.ShapeDtypeStruct((2, 8, K), jnp.float32)], atol=1e-3, rtol=1e-3)
        ops = get_model_instruction_types(cml_model)
        assert ops.count("linear") == 4
        assert ops.count("scaled_dot_product_attention") == 1
        assert "matmul" not in ops

    def test_attention_against_constant_keys(self):
        """Scores against constant keys, weighted constant values: both products
        are dense layers. (`fuse_attention_to_sdpa`, which runs first, does not
        fuse this pattern with or without this pass.)"""
        keys = jnp.asarray(_weight((6, K), 5))
        values = jnp.asarray(_weight((6, K), 6))

        def attention(q):
            scores = q @ keys.T / jnp.sqrt(jnp.float32(K))
            return jax.nn.softmax(scores, axis=-1) @ values

        cml_model = run_and_compare(attention, [jax.ShapeDtypeStruct((1, 8, K), jnp.float32)], atol=1e-3, rtol=1e-3)
        ops = [op for op in get_model_instruction_types(cml_model) if not _non_instruction(op)]
        assert ops == ["linear", "mul", "softmax", "linear"]

    def test_rank4_activation(self):
        weight, bias = jnp.asarray(_weight()), jnp.asarray(_bias())

        cml_model = run_and_compare(
            lambda x: x @ weight.T + bias, [jax.ShapeDtypeStruct((2, 4, 3, K), jnp.float32)], atol=1e-4, rtol=1e-4
        )
        ops = get_model_instruction_types(cml_model)
        assert ops.count("linear") == 1
        assert "matmul" not in ops
        assert "add" not in ops

    def test_contraction_over_a_leading_axis(self):
        """`einsum("kt,kn->tn")` contracts the lhs' first axis: the converter
        transposes it into place, and the result is still a dense layer."""
        weight = jnp.asarray(_weight((K, N)))

        cml_model = run_and_compare(
            lambda x: jnp.einsum("kt,kn->tn", x, weight), [jax.ShapeDtypeStruct((K, 5), jnp.float32)],
            atol=1e-4, rtol=1e-4,
        )
        assert "linear" in get_model_instruction_types(cml_model)

    def test_equinox_linear(self):
        layer = eqx.nn.Linear(K, N, key=jax.random.PRNGKey(0))
        cml_model = run_and_compare(
            jax.vmap(jax.vmap(layer)), [jax.ShapeDtypeStruct((4, 3, K), jnp.float32)], atol=1e-4, rtol=1e-4
        )
        assert [op for op in get_model_instruction_types(cml_model) if not _non_instruction(op)] == ["linear"]

    def test_flax_nnx_linear(self):
        layer = nnx.Linear(K, N, rngs=nnx.Rngs(0))
        cml_model = run_and_compare(
            nnx.jit(layer), [jax.ShapeDtypeStruct((4, 3, K), jnp.float32)], atol=1e-4, rtol=1e-4
        )
        assert [op for op in get_model_instruction_types(cml_model) if not _non_instruction(op)] == ["linear"]

    def test_fp16_dense(self):
        weight = jnp.asarray(_weight().astype(np.float16))
        bias = jnp.asarray(_bias().astype(np.float16))

        cml_model = run_and_compare(
            lambda x: x @ weight.T + bias, [jax.ShapeDtypeStruct((4, 3, K), jnp.float16)], atol=5e-2, rtol=5e-2
        )
        assert [op for op in get_model_instruction_types(cml_model) if not _non_instruction(op)] == ["linear"]
