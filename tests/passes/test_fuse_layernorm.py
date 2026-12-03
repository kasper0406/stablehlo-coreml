import coremltools as ct
import equinox as eqx
import equinox.internal as eqxi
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

PASS_NAME = "common::fuse_layernorm"
# `mb.rsqrt`'s own epsilon, folded into the one the `add` contributes.
RSQRT_EPSILON = 1e-12
EPSILON = 1e-5
D = 16


def _apply(prog):
    """Run the pass (and DCE); returns the program as it was before."""
    return apply_pass(prog, PASS_NAME)


def _mean(x, axes):
    return mb.reduce_mean(x=x, axes=list(axes), keep_dims=True)


def _layernorm(
    x,
    gamma=None,
    beta=None,
    axes=(-1,),
    epsilon=EPSILON,
    clamp=True,
    shared_center=False,
    square="mul",
):
    """equinox's chain: separate means for the variance and the output, a
    `maximum(0, var)` clamp, then `gamma * n + beta`."""
    centered_v = mb.sub(x=x, y=_mean(x, axes))
    squared = mb.mul(x=centered_v, y=centered_v) if square == "mul" else mb.square(x=centered_v)
    variance = _mean(squared, axes)
    if clamp:
        variance = mb.maximum(x=np.float32(0.0), y=variance)
    inv = mb.rsqrt(x=mb.add(x=variance, y=np.float32(epsilon)))
    centered_o = centered_v if shared_center else mb.sub(x=x, y=_mean(x, axes))
    out = mb.mul(x=centered_o, y=inv)
    if gamma is not None:
        out = mb.mul(x=gamma, y=out)
    if beta is not None:
        out = mb.add(x=out, y=beta)
    return out


def _np_layernorm(x, gamma=None, beta=None, axes=(-1,), epsilon=EPSILON):
    axes = tuple(axes)
    mean = x.mean(axis=axes, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=axes, keepdims=True)
    out = (x - mean) / np.sqrt(var + epsilon)
    if gamma is not None:
        out = out * gamma
    if beta is not None:
        out = out + beta
    return out


def _random(shape, seed=0):
    return (np.random.RandomState(seed).randn(*shape) * 3 + 1).astype(np.float32)


GAMMA = np.linspace(0.5, 1.5, D, dtype=np.float32)
BETA = np.linspace(-0.3, 0.3, D, dtype=np.float32)


class TestFuseLayerNorm:
    """Unit tests on hand-built MIL programs."""

    @pytest.mark.parametrize("shared_center", [False, True])
    def test_equinox_chain_is_fused(self, shared_center):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, GAMMA.reshape(1, 1, D), BETA.reshape(1, 1, D), shared_center=shared_center)

        before = _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm"]
        layer_norm = ops_of_type(prog, "layer_norm")[0]
        assert list(layer_norm.axes.val) == [2]
        assert np.isclose(layer_norm.epsilon.val, EPSILON + RSQRT_EPSILON)
        np.testing.assert_array_equal(layer_norm.gamma.val, GAMMA)
        np.testing.assert_array_equal(layer_norm.beta.val, BETA)

        x = _random((4, 3, D))
        fused = predict(prog, x=x)
        np.testing.assert_allclose(fused, predict(before, x=x), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(fused, _np_layernorm(x, GAMMA, BETA), rtol=1e-4, atol=1e-4)

    def test_without_clamp_gamma_or_beta(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, clamp=False)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm"]
        layer_norm = ops_of_type(prog, "layer_norm")[0]
        # Always explicit: Core ML miscomputes some graphs without them.
        np.testing.assert_array_equal(layer_norm.gamma.val, np.ones(D, np.float32))
        np.testing.assert_array_equal(layer_norm.beta.val, np.zeros(D, np.float32))
        x = _random((4, D))
        np.testing.assert_allclose(predict(prog, x=x), _np_layernorm(x), rtol=1e-4, atol=1e-4)

    def test_beta_without_gamma(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, beta=BETA)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm"]
        layer_norm = ops_of_type(prog, "layer_norm")[0]
        np.testing.assert_array_equal(layer_norm.gamma.val, np.ones(D, np.float32))
        x = _random((4, D))
        np.testing.assert_allclose(predict(prog, x=x), _np_layernorm(x, beta=BETA), rtol=1e-4, atol=1e-4)

    def test_square_op_is_accepted(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, square="square")

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm"]

    def test_trailing_axes_pair_is_fused(self):
        gamma = _random((3, D), seed=3)

        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, gamma.reshape(1, 3, D), axes=(-2, -1))

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm"]
        assert list(ops_of_type(prog, "layer_norm")[0].axes.val) == [1, 2]
        x = _random((4, 3, D))
        np.testing.assert_allclose(
            predict(prog, x=x), _np_layernorm(x, gamma, axes=(1, 2)), rtol=1e-4, atol=1e-4
        )

    @pytest.mark.parametrize("axis", [0, 1])
    def test_leading_axis_is_fused(self, axis):
        """A channels-first norm: `reduce_transposes` leaves the reduction on a
        leading axis, which `layer_norm` takes as is."""
        shape = (D, 5, 7)
        gamma_shape = [1, 1, 1]
        gamma_shape[axis] = shape[axis]
        gamma = _random(tuple(gamma_shape), seed=5)
        beta = _random(tuple(gamma_shape), seed=6)

        @mb.program(input_specs=[mb.TensorSpec(shape=shape)], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, gamma, beta, axes=(axis,))

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm"]
        layer_norm = ops_of_type(prog, "layer_norm")[0]
        assert list(layer_norm.axes.val) == [axis]
        assert layer_norm.gamma.shape == (shape[axis],)
        x = _random(shape)
        np.testing.assert_allclose(
            predict(prog, x=x), _np_layernorm(x, gamma, beta, axes=(axis,)), rtol=1e-4, atol=1e-4
        )

    def test_scale_on_the_rsqrt_is_fused(self):
        """flax's `_normalize`: `mul = rsqrt(var + eps); mul *= scale; y *= mul`."""
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            variance = _mean(mb.mul(x=centered, y=centered), [-1])
            inv = mb.mul(x=mb.rsqrt(x=mb.add(x=variance, y=np.float32(EPSILON))), y=GAMMA.reshape(1, D))
            return mb.add(x=mb.mul(x=centered, y=inv), y=BETA.reshape(1, D))

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm"]
        x = _random((4, D))
        np.testing.assert_allclose(predict(prog, x=x), _np_layernorm(x, GAMMA, BETA), rtol=1e-4, atol=1e-4)

    def test_fp16_chain_is_fused_in_fp16(self):
        @mb.program(
            input_specs=[mb.TensorSpec(shape=(4, D), dtype=types.fp16)], opset_version=ct.target.iOS18
        )
        def prog(x):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            variance = _mean(mb.mul(x=centered, y=centered), [-1])
            inv = mb.rsqrt(x=mb.add(x=variance, y=np.float16(EPSILON)))
            return mb.mul(x=GAMMA.astype(np.float16), y=mb.mul(x=centered, y=inv))

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm"]
        layer_norm = ops_of_type(prog, "layer_norm")[0]
        assert layer_norm.outputs[0].dtype == types.fp16
        assert layer_norm.gamma.dtype == types.fp16

    def test_norm_without_affine_runs_correctly_before_gelu_scale_and_residual(self):
        """`r + s * gelu(ln(transpose(x + b)))` in fp16, with a parameter-free norm.

        Core ML's runtime (seen on macOS 27, CPU and GPU) returns inf/NaN for this
        graph when the `layer_norm` has no gamma/beta, and the right values when
        they are given as ones/zeros -- which is why the pass always gives them.
        CPU_ONLY only: on the GPU the faulty graph can take the process down.
        """
        rng = np.random.RandomState(0)
        bias = rng.randn(16, 1, 1).astype(np.float16)
        scale = (rng.randn(1, 1, 16) * 0.01).astype(np.float16)

        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(16, 20, 88), dtype=types.fp16),
                mb.TensorSpec(shape=(20, 88, 16), dtype=types.fp16),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog(x, r):
            h = mb.transpose(x=mb.add(x=x, y=bias), perm=[1, 2, 0])
            centered = mb.sub(x=h, y=_mean(h, [2]))
            variance = _mean(mb.mul(x=centered, y=centered), [2])
            h = mb.mul(x=centered, y=mb.rsqrt(x=mb.add(x=variance, y=np.float16(EPSILON))))
            h = mb.gelu(x=h, mode="TANH_APPROXIMATION")
            return mb.add(x=r, y=mb.mul(x=scale, y=h))

        _apply(prog)
        assert get_op_types_in_program(prog) == ["add", "transpose", "layer_norm", "gelu", "mul", "add"]
        model = ct.convert(
            prog,
            source="milinternal",
            minimum_deployment_target=ct.target.iOS18,
            compute_units=ct.ComputeUnit.CPU_ONLY,
            pass_pipeline=ct.PassPipeline.EMPTY,
        )
        x = rng.randn(16, 20, 88).astype(np.float16)
        r = rng.randn(20, 88, 16).astype(np.float16)
        got = np.asarray(next(iter(model.predict({"x": x, "r": r}).values())), np.float32)

        h = _np_layernorm(np.transpose(x.astype(np.float32) + bias, (1, 2, 0)))
        gelu = 0.5 * h * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h**3)))
        np.testing.assert_allclose(got, r + scale * gelu, rtol=1e-2, atol=1e-2)

    def test_residual_reader_of_the_input_is_fused(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return mb.add(x=x, y=_layernorm(x, GAMMA, BETA))

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm", "add"]
        assert_model_is_valid(
            prog, {"x": (4, D)}, minimum_deployment_target=ct.target.iOS18, backend=("mlprogram", "fp32")
        )

    def test_fused_inside_nested_block(self):
        @mb.program(
            input_specs=[mb.TensorSpec(shape=(4, D)), mb.TensorSpec(shape=(1,), dtype=types.bool)],
            opset_version=ct.target.iOS18,
        )
        def prog(x, pred):
            def true_fn():
                return _layernorm(x, GAMMA)

            def false_fn():
                return mb.identity(x=x)

            return mb.cond(pred=mb.squeeze(x=pred), _true_fn=true_fn, _false_fn=false_fn)

        _apply(prog)
        ops = get_op_types_in_program(prog, recurse=True)
        assert "layer_norm" in ops
        assert "rsqrt" not in ops

    def test_is_idempotent(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, GAMMA, BETA)

        _apply(prog)
        first = get_op_types_in_program(prog)
        _apply(prog)
        assert get_op_types_in_program(prog) == first

    # -- negative cases ------------------------------------------------------------

    def _assert_not_fused(self, prog):
        _apply(prog)
        ops = get_op_types_in_program(prog)
        assert "layer_norm" not in ops
        assert "rsqrt" in ops

    def test_one_pass_variance_is_left_alone(self):
        """flax's default `E[x^2] - E[x]^2` is not the two-pass variance
        `layer_norm` computes (and is exactly what the clamp is for)."""
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            mean = _mean(x, [-1])
            variance = mb.sub(x=_mean(mb.mul(x=x, y=x), [-1]), y=mb.mul(x=mean, y=mean))
            variance = mb.maximum(x=np.float32(0.0), y=variance)
            inv = mb.rsqrt(x=mb.add(x=variance, y=np.float32(EPSILON)))
            return mb.mul(x=mb.sub(x=x, y=mean), y=inv)

        self._assert_not_fused(prog)

    def test_mismatched_axes_are_left_alone(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, D))], opset_version=ct.target.iOS18)
        def prog(x):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            variance = _mean(mb.mul(x=centered, y=centered), [-2, -1])
            inv = mb.rsqrt(x=mb.add(x=variance, y=np.float32(EPSILON)))
            return mb.mul(x=centered, y=inv)

        self._assert_not_fused(prog)

    def test_output_centered_with_another_mean_axis_is_left_alone(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 3, D))], opset_version=ct.target.iOS18)
        def prog(x):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            variance = _mean(mb.mul(x=centered, y=centered), [-1])
            inv = mb.rsqrt(x=mb.add(x=variance, y=np.float32(EPSILON)))
            return mb.mul(x=mb.sub(x=x, y=_mean(x, [-2])), y=inv)

        self._assert_not_fused(prog)

    def test_nonzero_clamp_is_left_alone(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            variance = mb.maximum(x=np.float32(0.1), y=_mean(mb.mul(x=centered, y=centered), [-1]))
            inv = mb.rsqrt(x=mb.add(x=variance, y=np.float32(EPSILON)))
            return mb.mul(x=centered, y=inv)

        self._assert_not_fused(prog)

    def test_non_uniform_epsilon_is_left_alone(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            variance = _mean(mb.mul(x=centered, y=centered), [-1])
            shift = np.linspace(1e-5, 1e-3, 4, dtype=np.float32).reshape(4, 1)
            inv = mb.rsqrt(x=mb.add(x=variance, y=shift))
            return mb.mul(x=centered, y=inv)

        self._assert_not_fused(prog)

    def test_statistics_of_another_tensor_are_left_alone(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D)), mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x, y):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            variance = _mean(mb.mul(x=centered, y=centered), [-1])
            inv = mb.rsqrt(x=mb.add(x=variance, y=np.float32(EPSILON)))
            return mb.mul(x=mb.sub(x=y, y=_mean(y, [-1])), y=inv)

        self._assert_not_fused(prog)

    def test_square_of_different_vars_is_left_alone(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            other = mb.sub(x=x, y=_mean(x, [-1]))
            variance = _mean(mb.mul(x=centered, y=other), [-1])
            inv = mb.rsqrt(x=mb.add(x=variance, y=np.float32(EPSILON)))
            return mb.mul(x=centered, y=inv)

        self._assert_not_fused(prog)

    def test_shared_variance_is_left_alone(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            variance = _mean(mb.mul(x=centered, y=centered), [-1])
            inv = mb.rsqrt(x=mb.add(x=variance, y=np.float32(EPSILON)))
            return mb.mul(x=centered, y=inv), variance

        self._assert_not_fused(prog)

    def test_shared_centered_value_is_left_alone(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            centered = mb.sub(x=x, y=_mean(x, [-1]))
            variance = _mean(mb.mul(x=centered, y=centered), [-1])
            inv = mb.rsqrt(x=mb.add(x=variance, y=np.float32(EPSILON)))
            return mb.mul(x=centered, y=inv), mb.add(x=centered, y=np.float32(1.0))

        self._assert_not_fused(prog)

    def test_gamma_varying_over_a_batch_axis_is_not_absorbed(self):
        """Such a scale is not a `layer_norm` gamma: the norm fuses, the `mul`
        (and the `add` after it) stay."""
        gamma = _random((4, D), seed=4)

        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, gamma, BETA)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm", "mul", "add"]
        x = _random((4, D))
        np.testing.assert_allclose(
            predict(prog, x=x), _np_layernorm(x) * gamma + BETA, rtol=1e-4, atol=1e-4
        )

    def test_beta_broadcasting_to_a_larger_shape_is_not_absorbed(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, GAMMA, BETA.reshape(1, 1, D))

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm", "add"]

    def test_symbolic_normalized_axis_is_left_alone(self):
        from coremltools.converters.mil.mil import get_new_symbol  # noqa: PLC0415

        @mb.program(input_specs=[mb.TensorSpec(shape=(4, get_new_symbol()))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x)

        self._assert_not_fused(prog)

    def test_symbolic_batch_axis_is_fused(self):
        from coremltools.converters.mil.mil import get_new_symbol  # noqa: PLC0415

        @mb.program(input_specs=[mb.TensorSpec(shape=(get_new_symbol(), D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, GAMMA, BETA)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["layer_norm"]

    def test_runs_before_fuse_rmsnorm_on_its_shapes(self):
        """On `(1, 1, d)` the layer norm's tail is also an RMSNorm of the centered
        value; the full pipeline must still produce one `layer_norm`."""
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 1, D))], opset_version=ct.target.iOS18)
        def prog(x):
            return _layernorm(x, GAMMA, BETA)

        apply_pass(prog, PASS_NAME)
        apply_pass(prog, "common::fuse_rmsnorm")
        assert get_op_types_in_program(prog) == ["layer_norm"]


def _equinox_layernorm(shape, use_weight=True, use_bias=True, upcast=False):
    """An equinox LayerNorm with non-trivial weight/bias, vmapped up to ``shape``.

    ``upcast`` mirrors the common fp16 pattern of computing the norm in fp32.
    """
    norm = eqx.nn.LayerNorm(shape[-1], use_weight=use_weight, use_bias=use_bias)
    if use_weight:
        norm = eqx.tree_at(lambda m: m.weight, norm, jnp.linspace(0.5, 1.5, shape[-1]))
    if use_bias:
        norm = eqx.tree_at(lambda m: m.bias, norm, jnp.linspace(-0.3, 0.3, shape[-1]))
    fn = eqxi.finalise_fn(eqx.nn.inference_mode(norm))
    for _ in range(len(shape) - 1):
        fn = jax.vmap(fn)
    if upcast:
        return lambda x: fn(x.astype(jnp.float32)).astype(x.dtype)
    return fn


def _instructions(cml_model):
    return [op for op in get_model_instruction_types(cml_model) if op != "const"]


class TestFuseLayerNormLibraryLayers:
    """End-to-end tests through the converter and the full pipeline."""

    @pytest.mark.parametrize("shape", [(5, D), (4, 3, D), (2, 4, 3, D), (1, 1, D)])
    def test_equinox_layernorm_is_fused(self, shape):
        cml_model = run_and_compare(
            _equinox_layernorm(shape), [jax.ShapeDtypeStruct(shape, jnp.float32)], atol=1e-4, rtol=1e-4
        )
        assert _instructions(cml_model) == ["layer_norm"]

    @pytest.mark.parametrize("use_weight,use_bias", [(False, False), (True, False), (False, True)])
    def test_equinox_layernorm_without_affine_parameters(self, use_weight, use_bias):
        cml_model = run_and_compare(
            _equinox_layernorm((4, 3, D), use_weight, use_bias),
            [jax.ShapeDtypeStruct((4, 3, D), jnp.float32)],
            atol=1e-4,
            rtol=1e-4,
        )
        assert _instructions(cml_model) == ["layer_norm"]

    def test_equinox_layernorm_with_fp32_statistics_on_fp16(self):
        cml_model = run_and_compare(
            _equinox_layernorm((4, 3, D), upcast=True),
            [jax.ShapeDtypeStruct((4, 3, D), jnp.float16)],
            atol=1e-2,
            rtol=1e-2,
        )
        assert _instructions(cml_model) == ["cast", "layer_norm", "cast"]

    def test_equinox_channels_first_layernorm_is_fused(self):
        """Normalizing the channels of a `(C, T, F)` feature map by transposing
        them last and back; the transposes may be moved around, the norm still
        becomes one `layer_norm`."""
        norm = _equinox_layernorm((5, 7, D))

        def channels_first(x):
            return jnp.transpose(norm(jnp.transpose(x, (1, 2, 0))), (2, 0, 1))

        cml_model = run_and_compare(channels_first, [jax.ShapeDtypeStruct((D, 5, 7), jnp.float32)], atol=1e-4, rtol=1e-4)
        ops = _instructions(cml_model)
        assert ops.count("layer_norm") == 1
        for op_type in ("reduce_mean", "rsqrt", "maximum"):
            assert op_type not in ops

    def test_pre_norm_residual_block(self):
        """`x + W(ln(x))`: the norm's input is also read by the residual add, and the
        projection becomes `linear`."""
        norm = _equinox_layernorm((4, 3, D))
        weight = jnp.asarray(np.random.RandomState(0).randn(D, D).astype(np.float32) / 4)

        cml_model = run_and_compare(
            lambda x: x + norm(x) @ weight.T, [jax.ShapeDtypeStruct((4, 3, D), jnp.float32)], atol=1e-3, rtol=1e-3
        )
        assert _instructions(cml_model) == ["layer_norm", "linear", "add"]

    def test_flax_nnx_layernorm_two_pass_variance_is_fused(self):
        norm = nnx.LayerNorm(
            D,
            use_fast_variance=False,
            scale_init=nnx.initializers.normal(),
            bias_init=nnx.initializers.normal(),
            rngs=nnx.Rngs(0),
        )
        cml_model = run_and_compare(nnx.jit(norm), [jax.ShapeDtypeStruct((4, 3, D), jnp.float32)], atol=1e-4, rtol=1e-4)
        assert "layer_norm" in _instructions(cml_model)
        assert "rsqrt" not in _instructions(cml_model)

    def test_flax_nnx_layernorm_fast_variance_is_left_alone(self):
        norm = nnx.LayerNorm(D, rngs=nnx.Rngs(0))
        cml_model = run_and_compare(nnx.jit(norm), [jax.ShapeDtypeStruct((4, 3, D), jnp.float32)], atol=1e-4, rtol=1e-4)
        assert "layer_norm" not in _instructions(cml_model)
