"""Regression tests for integer and boolean padding (exactness under fp16 pipeline & bool support)."""

from functools import lru_cache, partial

import coremltools as ct
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from jax import export

from stablehlo_coreml import build_pass_pipeline
from stablehlo_coreml.converter import convert
from tests.utils import (
    export_hlo_module,
    release_coreml_proxy,
    run_and_compare_specific_input,
    run_and_compare_symbolic,
)


@lru_cache(maxsize=1)
def _coreml_cpu_preserves_int32_above_2_24() -> bool:
    """Return True iff CoreML's CPU runtime preserves int32 precision above 2^24.

    On bare-metal Apple Silicon, CoreML executes supported ``int32`` ops via
    BNNSGraph natively in 32-bit integers. On virtualized Apple Silicon without
    BNNSGraph (e.g. GitHub's ``macos-26`` ``Apple M1 (Virtual)`` runners),
    CoreML falls back to the legacy Espresso CPU engine, which internally stores
    and evaluates ``int32`` tensors in IEEE-754 ``fp32`` (24-bit significand) —
    so even a standalone ``mb.add(int32(16777217), int32(1))`` produces
    ``16777216`` instead of ``16777218``.
    """
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,), dtype=types.int32)], opset_version=ct.target.iOS18)
    def prog_add(x):
        return mb.add(x=x, y=np.int32(1))

    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes(["common::add_int16_cast"])
    cml_model = ct.convert(
        prog_add,
        source="milinternal",
        minimum_deployment_target=ct.target.iOS18,
        pass_pipeline=pipeline,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    try:
        out = next(iter(cml_model.predict({"x": np.array([16777217], dtype=np.int32)}).values()))
        return int(np.asarray(out).reshape(-1)[0]) == 16777218
    finally:
        release_coreml_proxy(cml_model)


def _convert_default_fp16_pipeline(jax_func, inputs):
    """Export ``jax_func`` and convert through CoreML's default fp16 pipeline
    (keeping ``common::add_fp16_cast``)."""
    hlo_module = export_hlo_module(jax_func, inputs)
    mil_program = convert(hlo_module, minimum_deployment_target=ct.target.iOS18)
    return ct.convert(
        mil_program,
        source="milinternal",
        minimum_deployment_target=ct.target.iOS18,
        pass_pipeline=build_pass_pipeline(),
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )


def _predict_default_fp16_pipeline(jax_func, inputs):
    """Export ``jax_func`` and predict through CoreML's default fp16 pipeline
    (keeping ``common::add_fp16_cast``)."""
    cml_model = _convert_default_fp16_pipeline(jax_func, inputs)
    try:
        in_names = [f.name for f in cml_model.get_spec().description.input]
        feed = {}
        for name, val in zip(in_names, inputs):
            arr = np.array(val, copy=True)
            if arr.ndim == 0:
                arr = arr.reshape((1,))
            # CoreML I/O promotes narrow integer types (int8/int16/uint8/uint16) to int32
            # and bool to fp32; passing raw int16/uint8 or 0D scalars fails with "value type not convertible".
            if arr.dtype in (np.int8, np.int16, np.uint8, np.uint16):
                arr = arr.astype(np.int32)
            elif arr.dtype == np.bool_:
                arr = arr.astype(np.float32)
            feed[name] = arr
        result = cml_model.predict(feed)
        return np.asarray(next(iter(result.values())))
    finally:
        release_coreml_proxy(cml_model)


def _assert_mil_stays_int32(cml_model):
    """Assert the converted MIL program has no ``pad`` or ``cast`` ops and stays in ``int32``."""
    ops = [op for func in cml_model._mil_program.functions.values() for op in func.operations]
    op_types = [op.op_type for op in ops]
    assert "pad" not in op_types, f"Expected fill+concat lowering without mb.pad, got {op_types}"
    assert "cast" not in op_types, f"Unexpected cast op in int32 pad program: {cml_model._mil_program}"
    for op in ops:
        for out in op.outputs:
            assert not types.is_float(out.dtype), f"Unexpected float output for {op.op_type}: {out.dtype}"
            if op.op_type != "const":
                assert out.dtype == types.int32, f"Expected int32 output for {op.op_type}, got {out.dtype}"


class TestPadIntAndBool:
    """`pad_with_cast` must preserve exact integer values under fp16 pipeline and support bool."""

    def test_pad_int32_default_zero_under_default_fp16_pipeline(self):
        """Default-zero pad must not downcast int32 through fp16 (which turns 2049->2048 and 100000->INT_MAX)."""
        def f(x):
            return jnp.pad(x, (1, 1))

        x = jnp.array([2049, 100000, -100000], dtype=jnp.int32)
        expected = np.asarray(f(x))
        got = _predict_default_fp16_pipeline(f, (x,))
        np.testing.assert_array_equal(got, expected)

    def test_pad_int32_exact_under_default_fp16_pipeline(self):
        """Integers > 2048 and > 65504 (up to 2^24) must not be rounded or overflowed via fp16/int16."""
        def f(x):
            return jnp.pad(x, (1, 2), constant_values=jnp.int32(100000))

        x = jnp.array([2049, 100000, -100000, 16777216, -16777216], dtype=jnp.int32)
        expected = np.asarray(f(x))
        got = _predict_default_fp16_pipeline(f, (x,))
        np.testing.assert_array_equal(got, expected)

    def test_pad_int32_2d_exact_under_default_fp16_pipeline(self):
        def f(x):
            return jnp.pad(x, ((1, 0), (2, 1)), constant_values=jnp.int32(-70000))

        x = jnp.array([[2049, 100000], [-100000, 16777216]], dtype=jnp.int32)
        expected = np.asarray(f(x))
        got = _predict_default_fp16_pipeline(f, (x,))
        np.testing.assert_array_equal(got, expected)

    def test_pad_int32_above_2_24_conversion_stays_int32(self):
        """Conversion under the default fp16 pipeline must keep > 2^24 int32 pads purely in int32 MIL."""
        def f_1d(x):
            return jnp.pad(x, (1, 2), constant_values=jnp.int32(16777217))

        def f_2d(x):
            return jnp.pad(x, ((1, 0), (2, 1)), constant_values=jnp.int32(-16777217))

        for fn, x, expected_const in (
            (f_1d, jnp.array([2049, 100000, -100000, 16777217, -16777217], dtype=jnp.int32), 16777217),
            (f_2d, jnp.array([[2049, 100000], [-100000, 16777217]], dtype=jnp.int32), -16777217),
        ):
            cml_model = _convert_default_fp16_pipeline(fn, (x,))
            try:
                _assert_mil_stays_int32(cml_model)
                const_vals = [
                    int(v)
                    for func in cml_model._mil_program.functions.values()
                    for op in func.operations
                    if op.op_type == "concat"
                    for inp in op.values
                    if inp.val is not None
                    for v in np.asarray(inp.val).reshape(-1)
                ]
                assert const_vals and all(v == expected_const for v in const_vals)
            finally:
                release_coreml_proxy(cml_model)

    def test_pad_int32_above_2_24_predict_exact_under_default_fp16_pipeline(self):
        """Integers > 2^24 must predict bit-exact when CoreML's CPU backend executes int32 natively."""
        if not _coreml_cpu_preserves_int32_above_2_24():
            pytest.skip(
                "CoreML CPU backend on this host internally evaluates int32 tensors in fp32 "
                "(e.g. Espresso CPU fallback on virtualized Apple Silicon without BNNSGraph), "
                "rounding |x| > 2^24 even for standalone mb.add"
            )

        def f_1d(x):
            return jnp.pad(x, (1, 2), constant_values=jnp.int32(16777217))

        x_1d = jnp.array([2049, 100000, -100000, 16777217, -16777217], dtype=jnp.int32)
        np.testing.assert_array_equal(_predict_default_fp16_pipeline(f_1d, (x_1d,)), np.asarray(f_1d(x_1d)))

        def f_2d(x):
            return jnp.pad(x, ((1, 0), (2, 1)), constant_values=jnp.int32(-16777217))

        x_2d = jnp.array([[2049, 100000], [-100000, 16777217]], dtype=jnp.int32)
        np.testing.assert_array_equal(_predict_default_fp16_pipeline(f_2d, (x_2d,)), np.asarray(f_2d(x_2d)))

    @pytest.mark.parametrize("constant_val", [False, True])
    def test_pad_bool_1d(self, constant_val):
        f = partial(jnp.pad, pad_width=(1, 2), constant_values=constant_val)
        x = jnp.array([True, False, True], dtype=jnp.bool_)
        run_and_compare_specific_input(f, (x,), atol=0.0, rtol=0.0)

    def test_pad_bool_2d_default_fp16_pipeline(self):
        def f(x):
            return jnp.pad(x, ((1, 1), (0, 2)), constant_values=True)

        x = jnp.array([[True, False], [False, True]], dtype=jnp.bool_)
        expected = np.asarray(f(x))
        got = _predict_default_fp16_pipeline(f, (x,))
        np.testing.assert_array_equal(got.astype(bool), expected)

    @pytest.mark.parametrize(
        "dtype,values,pad_val",
        [
            (jnp.int16, [2049, 30000, -30000], 12345),
            (jnp.int8, [-120, 0, 127], -5),
            (jnp.uint8, [0, 128, 255], 42),
            (jnp.uint16, [0, 2049, 60000], 50000),
        ],
    )
    def test_pad_narrow_ints_exact_under_default_fp16_pipeline(self, dtype, values, pad_val):
        def f(x):
            return jnp.pad(x, (1, 1), constant_values=dtype(pad_val))

        x = jnp.array(values, dtype=dtype)
        expected = np.asarray(f(x)).astype(np.int32)
        got = _predict_default_fp16_pipeline(f, (x,))
        np.testing.assert_array_equal(got, expected)

    def test_pad_int32_runtime_constant_value(self):
        """Runtime (non-constant) pad value works for int32 and avoids fp16/int16 narrowing."""
        def f(x, v):
            return jnp.pad(x, (1, 2), constant_values=v)

        x = jnp.array([2049, 100000, -100000], dtype=jnp.int32)
        v = jnp.array(100000, dtype=jnp.int32)
        expected = np.asarray(f(x, v))
        got = _predict_default_fp16_pipeline(f, (x, v))
        np.testing.assert_array_equal(got, expected)

    def test_pad_int32_and_bool_symbolic_shape(self):
        (n,) = export.symbolic_shape("n")

        def f_int(x):
            return jnp.pad(x, ((1, 1), (0, 2)), constant_values=jnp.int32(99999))

        def f_bool(x):
            return jnp.pad(x, ((0, 1), (1, 1)), constant_values=True)

        run_and_compare_symbolic(
            f_int,
            [jax.ShapeDtypeStruct((n, 3), jnp.int32)],
            [
                (np.array([[2049, 100000, -100000]], dtype=np.int32),),
                (np.array([[1, 2, 3], [50000, -50000, 0]], dtype=np.int32),),
            ],
            atol=0.0,
            rtol=0.0,
        )
        run_and_compare_symbolic(
            f_bool,
            [jax.ShapeDtypeStruct((n, 2), jnp.bool_)],
            [
                (np.array([[True, False]]),),
                (np.array([[False, False], [True, True], [True, False]]),),
            ],
            atol=0.0,
            rtol=0.0,
        )
