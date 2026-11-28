import math

import coremltools as ct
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
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir

from tests.passes.helpers import apply_pass
from tests.utils import (
    get_model_instruction_types,
    run_and_compare,
    run_and_compare_hlo_module,
    run_and_compare_jit_lowering,
)

PASS_NAME = "common::fuse_gelu_erfc"
INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _apply(prog):
    apply_pass(prog, PASS_NAME)


def _erfc_gelu(x, negate_first=True, factor=INV_SQRT2, half=0.5, one=1.0):
    """Build `half * x * (one - erf(-factor * x))` in the current MIL block."""
    half_x = mb.mul(x=x, y=half)
    if negate_first:
        arg = mb.mul(x=mb.sub(x=0.0, y=x), y=factor)
    else:
        arg = mb.sub(x=0.0, y=mb.mul(x=x, y=factor))
    return mb.mul(x=half_x, y=mb.sub(x=one, y=mb.erf(x=arg)))


class TestFuseGeluErfc:
    """Unit tests on hand-built MIL programs."""

    def test_negate_then_scale(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            return _erfc_gelu(x)

        assert get_op_types_in_program(prog) == ["mul", "sub", "mul", "erf", "sub", "mul"]
        _apply(prog)
        assert get_op_types_in_program(prog) == ["gelu"]
        assert_model_is_valid(
            prog, {"x": (4, 8)}, minimum_deployment_target=ct.target.iOS18, backend=("mlprogram", "fp32")
        )

    def test_scale_then_negate(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            return _erfc_gelu(x, negate_first=False)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["gelu"]

    def test_division_form(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            half_x = mb.mul(x=0.5, y=x)
            arg = mb.real_div(x=mb.sub(x=0.0, y=x), y=math.sqrt(2.0))
            return mb.mul(x=mb.sub(x=1.0, y=mb.erf(x=arg)), y=half_x)

        _apply(prog)
        assert get_op_types_in_program(prog) == ["gelu"]

    def test_single_negative_multiplier(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            half_x = mb.mul(x=x, y=0.5)
            arg = mb.mul(x=x, y=-INV_SQRT2)
            return mb.mul(x=half_x, y=mb.sub(x=1.0, y=mb.erf(x=arg)))

        _apply(prog)
        assert get_op_types_in_program(prog) == ["gelu"]

    def test_uniform_tensor_constants(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            return _erfc_gelu(
                x,
                factor=np.full((1,), INV_SQRT2, dtype=np.float32),
                half=np.full((1,), 0.5, dtype=np.float32),
                one=np.full((1,), 1.0, dtype=np.float32),
            )

        _apply(prog)
        assert get_op_types_in_program(prog) == ["gelu"]

    def test_not_fused_when_a_uniform_constant_broadcasts_x(self):
        """A uniform constant is matched whatever its shape -- including a wider one.

        `0.5 * x` is then `(4, 8)` while `gelu(x)` would be `(4, 1)`, so fusing
        would silently drop the broadcast.
        """
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 1))])
        def prog(x):
            return _erfc_gelu(x, half=np.full((4, 8), 0.5, dtype=np.float32))

        _apply(prog)
        assert "gelu" not in get_op_types_in_program(prog)
        assert prog.functions["main"].outputs[0].shape == (4, 8)

    def test_not_fused_when_a_fill_broadcasts_x(self):
        """Same, for the `fill` spelling of a uniform constant."""
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 1))])
        def prog(x):
            return _erfc_gelu(x, half=mb.fill(shape=(4, 8), value=0.5))

        _apply(prog)
        assert "gelu" not in get_op_types_in_program(prog)
        assert prog.functions["main"].outputs[0].shape == (4, 8)

    def test_not_fused_for_the_wrong_factor(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            return _erfc_gelu(x, factor=0.5)

        _apply(prog)
        assert "gelu" not in get_op_types_in_program(prog)

    def test_not_fused_for_a_nearby_factor(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            return _erfc_gelu(x, factor=0.7062)

        _apply(prog)
        assert "gelu" not in get_op_types_in_program(prog)

    def test_not_fused_without_the_negation(self):
        """`0.5 * x * (1 - erf(x/sqrt(2)))` is not GELU (it is x - gelu(x))."""
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            half_x = mb.mul(x=x, y=0.5)
            arg = mb.mul(x=x, y=INV_SQRT2)
            return mb.mul(x=half_x, y=mb.sub(x=1.0, y=mb.erf(x=arg)))

        _apply(prog)
        assert "gelu" not in get_op_types_in_program(prog)

    def test_not_fused_for_the_wrong_half(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            return _erfc_gelu(x, half=0.25)

        _apply(prog)
        assert "gelu" not in get_op_types_in_program(prog)

    def test_not_fused_for_a_different_input(self):
        """The `0.5 *` and the `erf` must be applied to the same var."""
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8)), mb.TensorSpec(shape=(4, 8))])
        def prog(x, y):
            half_x = mb.mul(x=x, y=0.5)
            arg = mb.mul(x=mb.sub(x=0.0, y=y), y=INV_SQRT2)
            return mb.mul(x=half_x, y=mb.sub(x=1.0, y=mb.erf(x=arg)))

        _apply(prog)
        assert "gelu" not in get_op_types_in_program(prog)

    def test_not_fused_for_the_tanh_approximation(self):
        """This pass covers the `erfc` form only; `fuse_gelu_tanh` covers the other."""
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            cubed = mb.mul(x=mb.mul(x=x, y=x), y=x)
            inner = mb.add(x=x, y=mb.mul(x=0.044715, y=cubed))
            cdf = mb.add(x=1.0, y=mb.tanh(x=mb.mul(x=math.sqrt(2.0 / math.pi), y=inner)))
            return mb.mul(x=x, y=mb.mul(x=0.5, y=cdf))

        _apply(prog)
        assert "gelu" not in get_op_types_in_program(prog)

    def test_not_fused_when_erf_is_shared(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            half_x = mb.mul(x=x, y=0.5)
            arg = mb.mul(x=mb.sub(x=0.0, y=x), y=INV_SQRT2)
            erf = mb.erf(x=arg)
            return mb.mul(x=half_x, y=mb.sub(x=1.0, y=erf)), erf

        _apply(prog)
        assert "gelu" not in get_op_types_in_program(prog)

    def test_fused_inside_nested_block(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8)), mb.TensorSpec(shape=(1,), dtype=types.bool)])
        def prog(x, pred):
            def true_fn():
                return _erfc_gelu(x)

            def false_fn():
                return mb.identity(x=x)

            return mb.cond(pred=mb.squeeze(x=pred), _true_fn=true_fn, _false_fn=false_fn)

        _apply(prog)
        ops = get_op_types_in_program(prog, recurse=True)
        assert "gelu" in ops
        assert "erf" not in ops

    def test_is_idempotent(self):
        @mb.program(input_specs=[mb.TensorSpec(shape=(4, 8))])
        def prog(x):
            return _erfc_gelu(x)

        _apply(prog)
        ops_after_first = get_op_types_in_program(prog)
        _apply(prog)
        assert get_op_types_in_program(prog) == ops_after_first


class TestFuseGeluErfcEndToEnd:
    """End-to-end tests going through the real converter + pipeline."""

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16])
    def test_exact_gelu_via_chlo_erfc(self, dtype):
        """A module containing `0.5 * x * chlo.erfc(-x / sqrt(2))` fuses to `gelu`.

        JAX >= 0.12 defaults `jax_accurate_default_erfc=True` and lowers
        `lax.erfc` to a polynomial instead of `chlo.erfc`, so build the
        `chlo.erfc` module directly to cover the composite handler + pass
        end-to-end (including fp16 literal typing).
        """
        inputs = (jax.random.normal(jax.random.PRNGKey(0), (4, 16), dtype=dtype),)
        precision_loss = jnp.finfo(dtype).eps / jnp.finfo(jnp.float32).eps
        mlir_dtype = "f32" if dtype == jnp.float32 else "f16"
        mlir_text = f"""
        module {{
          func.func public @main(%arg0: tensor<4x16x{mlir_dtype}>) -> tensor<4x16x{mlir_dtype}> {{
            %cst = stablehlo.constant dense<5.000000e-01> : tensor<{mlir_dtype}>
            %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<{mlir_dtype}>) -> tensor<4x16x{mlir_dtype}>
            %1 = stablehlo.multiply %0, %arg0 : tensor<4x16x{mlir_dtype}>
            %2 = stablehlo.negate %arg0 : tensor<4x16x{mlir_dtype}>
            %cst_0 = stablehlo.constant dense<0.707106769> : tensor<{mlir_dtype}>
            %3 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<{mlir_dtype}>) -> tensor<4x16x{mlir_dtype}>
            %4 = stablehlo.multiply %2, %3 : tensor<4x16x{mlir_dtype}>
            %5 = chlo.erfc %4 : tensor<4x16x{mlir_dtype}> -> tensor<4x16x{mlir_dtype}>
            %6 = stablehlo.multiply %1, %5 : tensor<4x16x{mlir_dtype}>
            return %6 : tensor<4x16x{mlir_dtype}>
          }}
        }}
        """
        context = jax_mlir.make_ir_context()
        hlo_module = ir.Module.parse(mlir_text, context=context)
        expected = np.asarray(jax.nn.gelu(inputs[0], approximate=False))
        cml_model = run_and_compare_hlo_module(
            hlo_module,
            inputs,
            (expected,),
            atol=1e-04 * precision_loss,
            rtol=1e-05 * precision_loss,
        )
        ops = get_model_instruction_types(cml_model)
        assert ops.count("gelu") == 1
        assert "erf" not in ops

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16])
    def test_exact_gelu_via_jit_lowering(self, dtype):
        """JAX >= 0.12 lowers `jax.nn.gelu(approximate=False)` via a polynomial using `stablehlo.fma`."""
        inputs = (jax.random.normal(jax.random.PRNGKey(0), (4, 16), dtype=dtype),)
        precision_loss = jnp.finfo(dtype).eps / jnp.finfo(jnp.float32).eps
        run_and_compare_jit_lowering(
            lambda x: jax.nn.gelu(x, approximate=False),
            inputs,
            atol=1e-04 * precision_loss,
            rtol=1e-05 * precision_loss,
        )

    def test_exact_gelu_via_jax_export(self):
        """`jax.export` expands `chlo.erfc` itself, so only the numerics are checked.

        (jax.export legalizes CHLO before we ever see the module and, unlike
        `chlo.erf`, `chlo.erfc` has no composite representation there.)
        """
        cml_model = run_and_compare(
            lambda x: jax.nn.gelu(x, approximate=False),
            [jax.ShapeDtypeStruct((4, 16), jnp.float32)],
        )
        assert "gelu" not in get_model_instruction_types(cml_model)

    def test_tanh_approximated_gelu_is_fused_by_its_own_pass(self):
        """`jax.nn.gelu(approximate=True)` is a different formula entirely.

        It is matched by `fuse_gelu_tanh` (see its test module), not by this
        pass -- what is checked here is only that the two do not disagree about
        which `gelu` mode the result is.
        """
        cml_model = run_and_compare(
            lambda x: jax.nn.gelu(x, approximate=True),
            [jax.ShapeDtypeStruct((4, 16), jnp.float32)],
        )
        gelu_ops = [
            op
            for func in cml_model._mil_program.functions.values()
            for op in func.operations
            if op.op_type == "gelu"
        ]
        assert len(gelu_ops) == 1
        assert gelu_ops[0].mode.val == "TANH_APPROXIMATION"
