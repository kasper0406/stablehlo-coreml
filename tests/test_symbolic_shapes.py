"""Tests for dynamic/symbolic shape support.

Validates the new StableHLO ops (GetDimensionSizeOp, DynamicIotaOp,
DynamicBroadcastInDimOp, CustomCallOp/shape_assertion) and `dot_general`
lowering with symbolic dimensions from JAX symbolic export.
"""
import coremltools as ct
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coremltools.converters.mil._deployment_compatibility import AvailableTarget
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import Function, get_new_symbol, types
from jax import export
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir

from stablehlo_coreml.broadcast import materialize_broadcast
from stablehlo_coreml.converter import convert
from stablehlo_coreml.dot_general import dot_general
from stablehlo_coreml.shape_utils import extract_dim_scalar, slice_shape_scalar
from stablehlo_coreml.translation_context import DYNAMIC_DIM_SENTINEL, TranslationContext
from tests.utils import get_model_instruction_types, run_and_compare_specific_input, run_and_compare_symbolic

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sym(spec: str):
    """Shorthand for jax.export.symbolic_shape."""
    return export.symbolic_shape(spec)


# ---------------------------------------------------------------------------
# Elementwise ops with symbolic batch dimension
# Exercises: build_func Symbol replacement, DynamicBroadcastInDimOp,
#            GetDimensionSizeOp, CustomCallOp(shape_assertion)
# ---------------------------------------------------------------------------

def test_symbolic_add_scalar():
    """x + 1.0 with symbolic first dim."""
    def f(x):
        return x + 1.0

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n, 4), jnp.float32)]
    test_shapes = [
        (np.random.randn(1, 4).astype(np.float32),),
        (np.random.randn(8, 4).astype(np.float32),),
        (np.random.randn(32, 4).astype(np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_mul_elementwise():
    """x * y with matching symbolic dim."""
    def f(x, y):
        return x * y

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 3), jnp.float32),
        jax.ShapeDtypeStruct((n, 3), jnp.float32),
    ]
    test_shapes = [
        (np.random.randn(1, 3).astype(np.float32),
         np.random.randn(1, 3).astype(np.float32)),
        (np.random.randn(16, 3).astype(np.float32),
         np.random.randn(16, 3).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_broadcast_add():
    """x + y where y is a smaller shape broadcast into x's symbolic dim."""
    def f(x, y):
        return x + y

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 4), jnp.float32),
        jax.ShapeDtypeStruct((1, 4), jnp.float32),
    ]
    test_shapes = [
        (np.random.randn(1, 4).astype(np.float32),
         np.random.randn(1, 4).astype(np.float32)),
        (np.random.randn(10, 4).astype(np.float32),
         np.random.randn(1, 4).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


# ---------------------------------------------------------------------------
# Matrix multiplication with symbolic dims
# Exercises: op_dot_general (reshape + matmul)
# ---------------------------------------------------------------------------

def test_symbolic_matmul():
    """Matrix multiply (n, k) @ (k, m) with symbolic n."""
    def f(x, y):
        return x @ y

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 4), jnp.float32),
        jax.ShapeDtypeStruct((4, 8), jnp.float32),
    ]
    test_shapes = [
        (np.random.randn(1, 4).astype(np.float32),
         np.random.randn(4, 8).astype(np.float32)),
        (np.random.randn(5, 4).astype(np.float32),
         np.random.randn(4, 8).astype(np.float32)),
        (np.random.randn(32, 4).astype(np.float32),
         np.random.randn(4, 8).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3)


def test_symbolic_matmul_rhs_dynamic():
    """Matrix multiply with symbolic dim on rhs: (k, n) where n is dynamic."""
    def f(x, y):
        return x @ y

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((3, 4), jnp.float32),
        jax.ShapeDtypeStruct((4, n), jnp.float32),
    ]
    test_shapes = [
        (np.random.randn(3, 4).astype(np.float32),
         np.random.randn(4, 1).astype(np.float32)),
        (np.random.randn(3, 4).astype(np.float32),
         np.random.randn(4, 16).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3)


def test_symbolic_einsum_batched():
    """Batched matmul via einsum: bnk,bkm->bnm with symbolic n."""
    def f(x, y):
        return jnp.einsum("bnk,bkm->bnm", x, y)

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((2, n, 4), jnp.float32),
        jax.ShapeDtypeStruct((2, 4, 8), jnp.float32),
    ]
    test_shapes = [
        (np.random.randn(2, 1, 4).astype(np.float32),
         np.random.randn(2, 4, 8).astype(np.float32)),
        (np.random.randn(2, 7, 4).astype(np.float32),
         np.random.randn(2, 4, 8).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3)


def test_symbolic_einsum_multi_result_dims():
    """Einsum with multiple result dims and one symbolic: bsd,dhk->bshk.

    This is the pattern used by transformer QKV projections.  The dot_general
    result has shape (b, s, h, k) where s is symbolic.  After the internal
    matmul the final reshape must use -1 for the symbolic dim.
    """
    def f(x, w):
        return jnp.einsum("bsd,dhk->bshk", x, w)

    (seq,) = _sym("seq")
    specs = [
        jax.ShapeDtypeStruct((1, seq, 16), jnp.float32),
        jax.ShapeDtypeStruct((16, 4, 8), jnp.float32),
    ]
    test_shapes = [
        (np.random.randn(1, 1, 16).astype(np.float32),
         np.random.randn(16, 4, 8).astype(np.float32)),
        (np.random.randn(1, 7, 16).astype(np.float32),
         np.random.randn(16, 4, 8).astype(np.float32)),
        (np.random.randn(1, 32, 16).astype(np.float32),
         np.random.randn(16, 4, 8).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3)


# ---------------------------------------------------------------------------
# Dynamic iota (arange with symbolic length)
# Exercises: DynamicIotaOp
# ---------------------------------------------------------------------------

def test_symbolic_arange():
    """jnp.arange(x.shape[0]) with symbolic dim => DynamicIotaOp."""
    def f(x):
        return jnp.arange(x.shape[0])

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n,), jnp.float32)]
    test_shapes = [
        (np.ones(1, dtype=np.float32),),
        (np.ones(5, dtype=np.float32),),
        (np.ones(16, dtype=np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


# ---------------------------------------------------------------------------
# Reductions over symbolic dims
# ---------------------------------------------------------------------------

def test_symbolic_sum():
    """Sum over a symbolic-length axis."""
    def f(x):
        return jnp.sum(x, axis=0)

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n, 4), jnp.float32)]
    test_shapes = [
        (np.random.randn(1, 4).astype(np.float32),),
        (np.random.randn(10, 4).astype(np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_mean():
    """Mean over a symbolic-length axis."""
    def f(x):
        return jnp.mean(x, axis=0)

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n, 4), jnp.float32)]
    test_shapes = [
        (np.random.randn(1, 4).astype(np.float32),),
        (np.random.randn(10, 4).astype(np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


# ---------------------------------------------------------------------------
# Multiple symbolic dimensions
# ---------------------------------------------------------------------------

def test_symbolic_multi_dim():
    """Function with two independent symbolic dims."""
    def f(x):
        return x * 2.0

    (n, m) = _sym("n, m")
    specs = [jax.ShapeDtypeStruct((n, m), jnp.float32)]
    test_shapes = [
        (np.random.randn(1, 1).astype(np.float32),),
        (np.random.randn(4, 8).astype(np.float32),),
        (np.random.randn(16, 3).astype(np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_negative_pad():
    """Negative padding crops correctly when an input axis is symbolic."""
    def f(x):
        return jax.lax.pad(
            x,
            padding_value=jnp.array(1.5, dtype=x.dtype),
            padding_config=((2, 3, 0), (1, -2, 0)),
        )

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n, 5), jnp.float32)]
    test_shapes = [
        (np.arange(2 * 5, dtype=np.float32).reshape(2, 5),),
        (np.arange(7 * 5, dtype=np.float32).reshape(7, 5),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


# ---------------------------------------------------------------------------
# Attention-like pattern (the motivating use case)
# ---------------------------------------------------------------------------

def test_symbolic_scaled_dot_product_attention():
    """Simplified scaled dot-product attention with symbolic seq_len."""
    def attention(q, k, v):
        d_k = q.shape[-1]
        scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) / jnp.sqrt(d_k).astype(q.dtype)
        weights = jax.nn.softmax(scores, axis=-1)
        return jnp.matmul(weights, v)

    (seq,) = _sym("seq")
    d_model = 8
    specs = [
        jax.ShapeDtypeStruct((seq, d_model), jnp.float32),
        jax.ShapeDtypeStruct((seq, d_model), jnp.float32),
        jax.ShapeDtypeStruct((seq, d_model), jnp.float32),
    ]
    test_shapes = [
        (np.random.randn(1, d_model).astype(np.float32),
         np.random.randn(1, d_model).astype(np.float32),
         np.random.randn(1, d_model).astype(np.float32)),
        (np.random.randn(4, d_model).astype(np.float32),
         np.random.randn(4, d_model).astype(np.float32),
         np.random.randn(4, d_model).astype(np.float32)),
        (np.random.randn(16, d_model).astype(np.float32),
         np.random.randn(16, d_model).astype(np.float32),
         np.random.randn(16, d_model).astype(np.float32)),
    ]
    run_and_compare_symbolic(attention, specs, test_shapes, atol=1e-3)


# ---------------------------------------------------------------------------
# TranslationContext.validate_shapes with dynamic sentinel
# ---------------------------------------------------------------------------

def test_validate_shapes_dynamic_sentinel():
    """validate_shapes: sentinel axes are unchecked; concrete HLO dims match MIL."""
    ctx = TranslationContext()

    class FakeType:
        def __init__(self, shape):
            self.shape = shape

    class FakeResult:
        def __init__(self, shape, name):
            self.type = FakeType(shape)
            self._name = name

        def get_name(self):
            return self._name

    with Function(
        {"x": mb.placeholder(shape=(1, 4), dtype=types.fp32)},
        opset_version=AvailableTarget.iOS18,
    ):
        # Create a real MIL var (not a Placeholder) via a const
        x = mb.const(val=np.zeros((1, 4), dtype=np.float32))
        scalar = mb.const(val=np.zeros((1,), dtype=np.float32))

        # Exact match
        ctx.add_result(FakeResult((1, 4), "exact"), x)

        # Scalar tolerance
        ctx.add_result(FakeResult((), "scalar"), scalar)

        # Dynamic dim — any MIL dim should be accepted on sentinel axes
        ctx.add_result(FakeResult((DYNAMIC_DIM_SENTINEL, 4), "dyn1"), x)
        ctx.add_result(FakeResult((DYNAMIC_DIM_SENTINEL, DYNAMIC_DIM_SENTINEL), "dyn2"), x)

        # Concrete HLO dim must still match MIL (even if another axis is dynamic)
        y = mb.const(val=np.zeros((1, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="different from the actual MIL result shape"):
            ctx.add_result(FakeResult((DYNAMIC_DIM_SENTINEL, 4), "bad_mixed"), y)

        # Mismatch should raise
        with pytest.raises(ValueError, match="different from the actual MIL result shape"):
            ctx.add_result(FakeResult((2, 4), "bad"), x)


# ---------------------------------------------------------------------------
# Negative tests
# ---------------------------------------------------------------------------

def test_custom_call_unsupported_raises():
    """CustomCallOp with unknown target should raise ValueError."""
    # Craft a minimal MLIR module with an unsupported custom_call
    mlir_text = """
    module {
      func.func public @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %0 = stablehlo.custom_call @unsupported_target(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
        return %0 : tensor<2x3xf32>
      }
    }
    """
    context = jax_mlir.make_ir_context()
    hlo_module = ir.Module.parse(mlir_text, context=context)

    with pytest.raises(ValueError, match="Custom call is not supported"):
        convert(hlo_module, minimum_deployment_target=ct.target.iOS18)


# ---------------------------------------------------------------------------
# DynamicReshapeOp
# ---------------------------------------------------------------------------

def test_symbolic_reshape():
    """Reshape with a runtime-computed output shape via DynamicReshapeOp."""
    def f(x):
        # Merges the symbolic dim with the static dim
        return jnp.reshape(x, (x.shape[0] * 4,))

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n, 4), jnp.float32)]
    test_shapes = [
        (np.random.randn(1, 4).astype(np.float32),),
        (np.random.randn(3, 4).astype(np.float32),),
        (np.random.randn(8, 4).astype(np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_dynamic_iota_rank2():
    """DynamicIotaOp with rank > 1 along both dim=0 and dim=1."""
    def f_dim0(x):
        return jnp.broadcast_to(jnp.arange(x.shape[0], dtype=jnp.int32)[:, None], x.shape)

    def f_dim1(x):
        return jnp.broadcast_to(jnp.arange(x.shape[1], dtype=jnp.int32)[None, :], x.shape)

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n, 4), jnp.float32)]
    test_shapes = [
        (np.zeros((1, 4), dtype=np.float32),),
        (np.zeros((5, 4), dtype=np.float32),),
    ]
    run_and_compare_symbolic(f_dim0, specs, test_shapes)
    run_and_compare_symbolic(f_dim1, specs, test_shapes)


# ---------------------------------------------------------------------------
# Follow-up symbolic-shape regression tests
# ---------------------------------------------------------------------------

def test_symbolic_dynamic_update_slice():
    """dynamic_update_slice with a symbolic update dimension."""
    def f(buf, updates, start):
        return jax.lax.dynamic_update_slice(buf, updates, (0, start, 0, 0))

    (t,) = export.symbolic_shape("t", constraints=["t <= 16"])
    specs = [
        jax.ShapeDtypeStruct((1, 16, 2, 4), jnp.float32),
        jax.ShapeDtypeStruct((1, t, 2, 4), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int32),
    ]
    rng = np.random.default_rng(0)
    buf = rng.standard_normal((1, 16, 2, 4)).astype(np.float32)
    test_shapes = [
        (buf, rng.standard_normal((1, 1, 2, 4)).astype(np.float32), np.array(3, dtype=np.int32)),
        (buf, rng.standard_normal((1, 5, 2, 4)).astype(np.float32), np.array(7, dtype=np.int32)),
        (buf, rng.standard_normal((1, 4, 2, 4)).astype(np.float32), np.array(14, dtype=np.int32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, range_dim_max=16)


def test_symbolic_logit_softcap():
    """fuse_logit_softcap must handle symbolic mb.fill constants without crashing."""
    def f(x):
        return jnp.tanh(x / 30.0) * 30.0

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n, 8), jnp.float32)]
    rng = np.random.default_rng(1)
    test_shapes = [
        (rng.standard_normal((1, 8)).astype(np.float32) * 10.0,),
        (rng.standard_normal((7, 8)).astype(np.float32) * 10.0,),
    ]
    cml_model = run_and_compare_symbolic(f, specs, test_shapes)
    ops = get_model_instruction_types(cml_model)
    assert ops.count("scaled_tanh") == 1
    assert "tanh" not in ops


def test_symbolic_dot_general_batch_dim():
    """Batched matmul (B, 4, 8) @ (B, 8, 16) with symbolic batch dim B."""
    def f(x, y):
        return jnp.matmul(x, y)

    (b,) = _sym("b")
    specs = [
        jax.ShapeDtypeStruct((b, 4, 8), jnp.float32),
        jax.ShapeDtypeStruct((b, 8, 16), jnp.float32),
    ]
    rng = np.random.default_rng(2)
    test_shapes = [
        (rng.standard_normal((1, 4, 8)).astype(np.float32), rng.standard_normal((1, 8, 16)).astype(np.float32)),
        (rng.standard_normal((5, 4, 8)).astype(np.float32), rng.standard_normal((5, 8, 16)).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3)


def test_symbolic_dot_general_multi_symbolic_batch_and_result():
    """Einsum with symbolic batch AND symbolic result dims: bsd,dhk->bshk."""
    def f(x, w):
        return jnp.einsum("bsd,dhk->bshk", x, w)

    (b, s) = _sym("b, s")
    specs = [
        jax.ShapeDtypeStruct((b, s, 8), jnp.float32),
        jax.ShapeDtypeStruct((8, 2, 4), jnp.float32),
    ]
    rng = np.random.default_rng(3)
    w = rng.standard_normal((8, 2, 4)).astype(np.float32)
    test_shapes = [
        (rng.standard_normal((1, 1, 8)).astype(np.float32), w),
        (rng.standard_normal((3, 5, 8)).astype(np.float32), w),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3)


def test_symbolic_dot_general_batch_multi_contract():
    """Batched einsum with symbolic batch and multiple contracting dims."""
    def f(x, y):
        return jnp.einsum("bmij,bijn->bmn", x, y)

    (b,) = _sym("b")
    specs = [
        jax.ShapeDtypeStruct((b, 4, 2, 3), jnp.float32),
        jax.ShapeDtypeStruct((b, 2, 3, 5), jnp.float32),
    ]
    rng = np.random.default_rng(4)
    test_shapes = [
        (rng.standard_normal((1, 4, 2, 3)).astype(np.float32), rng.standard_normal((1, 2, 3, 5)).astype(np.float32)),
        (rng.standard_normal((4, 4, 2, 3)).astype(np.float32), rng.standard_normal((4, 2, 3, 5)).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3)


def test_symbolic_gather_operand_dim():
    """Gather along a symbolic operand dimension."""
    def f(x, idx):
        return x[idx]

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 8), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.int32),
    ]
    rng = np.random.default_rng(5)
    test_shapes = [
        (rng.standard_normal((5, 8)).astype(np.float32), np.array([0, 2, 4, 1], dtype=np.int32)),
        (rng.standard_normal((12, 8)).astype(np.float32), np.array([11, 0, 5, 100], dtype=np.int32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_gather_nd_operand_dims():
    """Multi-index gather_nd along symbolic operand dimensions."""
    def f(x, i, j):
        return x[i, j]

    (n, m) = _sym("n, m")
    specs = [
        jax.ShapeDtypeStruct((n, m, 4), jnp.float32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
    ]
    rng = np.random.default_rng(6)
    test_shapes = [
        (
            rng.standard_normal((4, 5, 4)).astype(np.float32),
            np.array([0, 2, 3], dtype=np.int32),
            np.array([1, 4, 0], dtype=np.int32),
        ),
        (
            rng.standard_normal((7, 6, 4)).astype(np.float32),
            np.array([6, 1, 0], dtype=np.int32),
            np.array([5, 2, 3], dtype=np.int32),
        ),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_scatter_indices():
    """Scatter with symbolic indices/updates onto a static operand."""
    def f(x, idx, updates):
        return x.at[idx].set(updates)

    (t,) = _sym("t")
    specs = [
        jax.ShapeDtypeStruct((16, 8), jnp.float32),
        jax.ShapeDtypeStruct((t,), jnp.int32),
        jax.ShapeDtypeStruct((t, 8), jnp.float32),
    ]
    rng = np.random.default_rng(7)
    x = rng.standard_normal((16, 8)).astype(np.float32)
    test_shapes = [
        (x, np.array([2], dtype=np.int32), rng.standard_normal((1, 8)).astype(np.float32)),
        (x, np.array([0, 5, 15, 99], dtype=np.int32), rng.standard_normal((4, 8)).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_scatter_operand():
    """Scatter with static indices onto an operand with a symbolic dim."""
    def f(x, idx, updates):
        return x.at[idx].add(updates)

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 8), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.int32),
        jax.ShapeDtypeStruct((4, 8), jnp.float32),
    ]
    rng = np.random.default_rng(8)
    test_shapes = [
        (
            rng.standard_normal((6, 8)).astype(np.float32),
            np.array([0, 2, 5, 10], dtype=np.int32),
            rng.standard_normal((4, 8)).astype(np.float32),
        ),
        (
            rng.standard_normal((12, 8)).astype(np.float32),
            np.array([1, 3, 11, 3], dtype=np.int32),
            rng.standard_normal((4, 8)).astype(np.float32),
        ),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_scatter_single_index():
    """Single-index scatter (rank-0 reduction path) on a symbolic operand."""
    def f(x, idx, update):
        return x.at[idx].set(update)

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 8), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((8,), jnp.float32),
    ]
    rng = np.random.default_rng(9)
    test_shapes = [
        (
            rng.standard_normal((5, 8)).astype(np.float32),
            np.array(2, dtype=np.int32),
            rng.standard_normal((8,)).astype(np.float32),
        ),
        (
            rng.standard_normal((10, 8)).astype(np.float32),
            np.array(9, dtype=np.int32),
            rng.standard_normal((8,)).astype(np.float32),
        ),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_scatter_single_index_out_of_bounds():
    """Out-of-bounds single-index scatter must be dropped without changing the operand's shape."""
    def f(x, idx, update):
        return x.at[idx].add(update)

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 8), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((8,), jnp.float32),
    ]
    rng = np.random.default_rng(16)
    test_shapes = [
        (
            rng.standard_normal((k, 8)).astype(np.float32),
            np.array(i, dtype=np.int32),
            rng.standard_normal((8,)).astype(np.float32),
        )
        for k, i in [(1, 0), (1, 1), (3, 7), (8, 8), (8, -9), (8, 7)]
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_static_scatter_single_index_on_single_row_operand():
    """Single-index scatter into a static (1, D) operand (window spans all of axis 0)."""
    def f(x, idx, update):
        return x.at[idx].set(update)

    rng = np.random.default_rng(17)
    x = rng.standard_normal((1, 8)).astype(np.float32)
    update = rng.standard_normal((8,)).astype(np.float32)
    for i in (0, 1):
        run_and_compare_specific_input(f, (x, np.array(i, dtype=np.int32), update))


def test_symbolic_conv_transpose():
    """Transposed convolution with a symbolic batch dimension."""
    def f(x, w):
        return jax.lax.conv_transpose(
            x,
            w,
            strides=(2, 2),
            padding="SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        )

    (b,) = _sym("b")
    specs = [
        jax.ShapeDtypeStruct((b, 4, 4, 3), jnp.float32),
        jax.ShapeDtypeStruct((3, 3, 3, 4), jnp.float32),
    ]
    rng = np.random.default_rng(10)
    kernel = rng.standard_normal((3, 3, 3, 4)).astype(np.float32)
    test_shapes = [
        (rng.standard_normal((1, 4, 4, 3)).astype(np.float32), kernel),
        (rng.standard_normal((3, 4, 4, 3)).astype(np.float32), kernel),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3, range_dim_max=16)


def test_symbolic_dynamic_broadcast_concat():
    """Runtime size-1 tensor broadcast along a symbolic dim then concatenated."""
    def f(x, y):
        return jnp.concatenate([jnp.broadcast_to(y, x.shape), x], axis=-1)

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 4), jnp.float32),
        jax.ShapeDtypeStruct((1, 4), jnp.float32),
    ]
    rng = np.random.default_rng(11)
    test_shapes = [
        (rng.standard_normal((1, 4)).astype(np.float32), rng.standard_normal((1, 4)).astype(np.float32)),
        (rng.standard_normal((7, 4)).astype(np.float32), rng.standard_normal((1, 4)).astype(np.float32)),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_dynamic_broadcast_bool_concat():
    """Runtime size-1 bool tensor broadcast along a symbolic dim then concatenated."""
    def f(x, y):
        return jnp.concatenate([jnp.broadcast_to(y, x.shape), x], axis=-1)

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 4), jnp.bool_),
        jax.ShapeDtypeStruct((1, 4), jnp.bool_),
    ]
    test_shapes = [
        (np.array([[True, False, True, False]]), np.array([[False, True, False, True]])),
        (
            np.array([[True, False, True, False], [False, False, True, True], [True, True, False, False]]),
            np.array([[False, True, False, True]]),
        ),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_dynamic_broadcast_scalar_pred_select():
    """A rank-0 select predicate must not let both broadcast operands skip materialization."""
    def f(x, y):
        return jax.lax.select(y[0, 0] > 0, jnp.broadcast_to(y, x.shape), jnp.broadcast_to(-y, x.shape))

    (n,) = _sym("n")
    specs = [
        jax.ShapeDtypeStruct((n, 4), jnp.float32),
        jax.ShapeDtypeStruct((1, 4), jnp.float32),
    ]
    rng = np.random.default_rng(18)
    test_shapes = [
        (rng.standard_normal((k, 4)).astype(np.float32), np.array([[s, 1.0, 2.0, 3.0]], dtype=np.float32))
        for k, s in [(1, 1.0), (5, 1.0), (3, -1.0)]
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_scatter_single_index_partial_symbolic_window():
    """Single-index scatter whose symbolic trailing window is narrower than the operand."""
    def f(x, idx, update):
        dn = jax.lax.ScatterDimensionNumbers(
            update_window_dims=(0, 1), inserted_window_dims=(), scatter_dims_to_operand_dims=(0,)
        )
        return jax.lax.scatter(x, idx[None], update, dn, mode=jax.lax.GatherScatterMode.FILL_OR_DROP)

    (n, m, k) = export.symbolic_shape("n, m, k", constraints=["m >= k"])
    specs = [
        jax.ShapeDtypeStruct((n, m), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((1, k), jnp.float32),
    ]
    rng = np.random.default_rng(19)
    test_shapes = [
        (rng.standard_normal((4, 6)).astype(np.float32), np.array(i, np.int32), rng.standard_normal((1, w)).astype(np.float32))
        for i, w in [(1, 6), (2, 3)]
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16])
def test_symbolic_dynamic_iota_dtype(dtype):
    """DynamicIotaOp must honour non-int32 element dtypes (f32 / f16)."""
    def f(x):
        return jnp.arange(x.shape[0], dtype=dtype) + x

    (n,) = _sym("n")
    np_dt = np.float16 if dtype == jnp.float16 else np.float32
    specs = [jax.ShapeDtypeStruct((n,), dtype)]
    test_shapes = [
        (np.ones(1, dtype=np_dt),),
        (np.ones(7, dtype=np_dt) * 0.5,),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-2 if dtype == jnp.float16 else 1e-4)


def test_symbolic_custom_reduce():
    """Custom reduction (while-loop fallback + zero_tensor) with symbolic dims."""
    def f(x):
        return jax.lax.reduce(x, np.float32(-np.inf), jnp.logaddexp, (1,))

    (b,) = _sym("b")
    specs = [jax.ShapeDtypeStruct((b, 8), jnp.float32)]
    rng = np.random.default_rng(12)
    test_shapes = [
        (rng.standard_normal((1, 8)).astype(np.float32),),
        (rng.standard_normal((5, 8)).astype(np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3)


def test_symbolic_custom_reduce_over_symbolic_axis():
    """Custom reduction directly over a symbolic axis."""
    def f(x):
        return jax.lax.reduce(x, np.float32(-np.inf), jnp.logaddexp, (0,))

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n, 4), jnp.float32)]
    rng = np.random.default_rng(13)
    test_shapes = [
        (rng.standard_normal((1, 4)).astype(np.float32),),
        (rng.standard_normal((6, 4)).astype(np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes, atol=1e-3)


def test_symbolic_argmax():
    """jnp.argmax with symbolic batch dim (rank-2 DynamicIotaOp + 2-input reduce)."""
    def f(x):
        return jnp.argmax(x, axis=-1)

    (b,) = _sym("b")
    specs = [jax.ShapeDtypeStruct((b, 8), jnp.float32)]
    rng = np.random.default_rng(14)
    test_shapes = [
        (rng.standard_normal((1, 8)).astype(np.float32),),
        (rng.standard_normal((5, 8)).astype(np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


def test_symbolic_argmax_over_symbolic_axis():
    """jnp.argmax directly over a symbolic axis."""
    def f(x):
        return jnp.argmax(x, axis=0)

    (n,) = _sym("n")
    specs = [jax.ShapeDtypeStruct((n, 4), jnp.float32)]
    rng = np.random.default_rng(15)
    test_shapes = [
        (rng.standard_normal((1, 4)).astype(np.float32),),
        (rng.standard_normal((6, 4)).astype(np.float32),),
    ]
    run_and_compare_symbolic(f, specs, test_shapes)


# ---------------------------------------------------------------------------
# Direct unit contracts for extracted MIL helpers
# ---------------------------------------------------------------------------

def test_extract_dim_scalar_peels_concat_and_reshape():
    """extract_dim_scalar unwraps concat/reshape chains; slice_shape_scalar emits a raw slice."""
    n = get_new_symbol()
    with Function(
        {"x": mb.placeholder(shape=(n, 4), dtype=types.fp32)},
        opset_version=AvailableTarget.iOS18,
    ) as func:
        x_shape = mb.shape(x=func.inputs["x"])
        dim0_scalar = slice_shape_scalar(x_shape, 0)
        dim0_vec = mb.reshape(x=dim0_scalar, shape=(1,))
        target_shape = mb.concat(values=[dim0_vec, np.array([4], dtype=np.int32)], axis=0)

        peeled = extract_dim_scalar(target_shape, 0)
        assert peeled is dim0_scalar

        raw = slice_shape_scalar(target_shape, 0)
        assert raw.op.op_type == "slice_by_index"
        assert raw.op.x is target_shape


def test_materialize_broadcast_bool_per_axis_fallback():
    """When dynamic dims come from distinct tensors, bool broadcasts fall back via int32 + range_1d."""
    n, m = get_new_symbol(), get_new_symbol()
    with Function(
        {
            "a": mb.placeholder(shape=(n,), dtype=types.fp32),
            "b": mb.placeholder(shape=(m,), dtype=types.fp32),
            "flag": mb.placeholder(shape=(1, 1), dtype=types.bool),
        },
        opset_version=AvailableTarget.iOS18,
    ) as func:
        dim_n = mb.reshape(x=slice_shape_scalar(mb.shape(x=func.inputs["a"]), 0), shape=(1,))
        dim_m = mb.reshape(x=slice_shape_scalar(mb.shape(x=func.inputs["b"]), 0), shape=(1,))
        target_shape = mb.concat(values=[dim_n, dim_m], axis=0)

        result = materialize_broadcast(func.inputs["flag"], (None, None), target_shape)
        func.set_outputs([result])

        op_types = [op.op_type for op in func.operations]
        assert "fill_like" not in op_types
        assert op_types.count("range_1d") == 2
        assert result.dtype == types.bool
        assert result.op.op_type == "cast"


def test_dot_general_both_products_symbolic_raises():
    """Reshaping an operand whose result and contracting products are both symbolic must fail clearly."""
    n, k = get_new_symbol(), get_new_symbol()
    with Function(
        {
            "lhs": mb.placeholder(shape=(n, 2, k, 3), dtype=types.fp32),
            "rhs": mb.placeholder(shape=(k, 3, 4), dtype=types.fp32),
        },
        opset_version=AvailableTarget.iOS18,
    ) as func:
        lhs = func.inputs["lhs"]
        rhs = func.inputs["rhs"]
        with pytest.raises(ValueError, match="both result-dim product and contracting-dim product are symbolic"):
            dot_general(
                lhs,
                rhs,
                lhs_batching_dims=[],
                rhs_batching_dims=[],
                lhs_contracting_dims=[2, 3],
                rhs_contracting_dims=[0, 1],
            )
