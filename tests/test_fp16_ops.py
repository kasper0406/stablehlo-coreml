"""Regression tests for fp16 constant dtypes and stable asinh/acosh lowerings."""

from functools import partial

import coremltools as ct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from stablehlo_coreml import build_pass_pipeline
from stablehlo_coreml.converter import convert
from tests.utils import (
    get_model_instruction_types,
    run_and_compare_jit_lowering,
    run_and_compare_specific_input,
)


def _predict_default_fp16_pipeline(jax_func, x_np: np.ndarray) -> np.ndarray:
    """Lower ``jax_func`` via JIT (preserving CHLO composites) and run CoreML's
    default fp16 pipeline (keeping ``common::add_fp16_cast``)."""
    jitted = jax.jit(jax_func)
    hlo_module = jitted.lower(jnp.asarray(x_np)).compiler_ir("stablehlo")
    mil_program = convert(hlo_module, minimum_deployment_target=ct.target.iOS18)
    cml_model = ct.convert(
        mil_program,
        source="milinternal",
        minimum_deployment_target=ct.target.iOS18,
        pass_pipeline=build_pass_pipeline(),
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    in_name = cml_model.get_spec().description.input[0].name
    result = cml_model.predict({in_name: np.array(x_np, copy=True)})
    return np.asarray(next(iter(result.values())))


class TestFp16ConstantDtypes:
    """Ops whose lowerings previously embedded bare fp32 Python literals."""

    def test_atanh_fp16(self):
        x = jnp.array([-0.9, -0.5, -0.1, 0.0, 0.1, 0.5, 0.9], dtype=jnp.float16)
        run_and_compare_jit_lowering(jnp.arctanh, (x,), atol=2e-2, rtol=2e-2)

    def test_asinh_fp16(self):
        x = jnp.array([-5.0, -1.0, -0.25, 0.0, 0.25, 1.0, 5.0], dtype=jnp.float16)
        run_and_compare_jit_lowering(jnp.arcsinh, (x,), atol=2e-2, rtol=2e-2)

    def test_acosh_fp16(self):
        x = jnp.array([1.0, 1.5, 2.0, 5.0, 10.0], dtype=jnp.float16)
        run_and_compare_jit_lowering(jnp.arccosh, (x,), atol=2e-2, rtol=2e-2)

    def test_round_afz_fp16(self):
        def f(x):
            return jax.lax.round(x, jax.lax.RoundingMethod.AWAY_FROM_ZERO)

        x = jnp.array([-4.5, -1.5, -0.5, -0.25, 0.0, 0.25, 0.5, 1.5, 5.5], dtype=jnp.float16)
        assert "round_nearest_afz" in jax.jit(f).lower(x).as_text()
        run_and_compare_specific_input(f, (x,), atol=0.0, rtol=0.0)

    def test_expm1_fp16(self):
        x = jnp.array([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0], dtype=jnp.float16)
        assert "stablehlo.exponential_minus_one" in jax.jit(jnp.expm1).lower(x).as_text()
        run_and_compare_specific_input(jnp.expm1, (x,), atol=2e-2, rtol=2e-2)

    def test_cbrt_fp16(self):
        x = jnp.array([-27.0, -8.0, -1.0, -0.25, 0.0, 0.25, 1.0, 8.0, 27.0], dtype=jnp.float16)
        assert "stablehlo.cbrt" in jax.jit(jnp.cbrt).lower(x).as_text()
        run_and_compare_specific_input(jnp.cbrt, (x,), atol=2e-2, rtol=2e-2)

    def test_reduce_window_min_fp16(self):
        f = partial(
            jax.lax.reduce_window,
            init_value=np.float16(1000.0),
            computation=jax.lax.min,
            window_dimensions=(2, 2),
            window_strides=(2, 2),
        )
        x = jnp.arange(-8, 8, dtype=jnp.float16).reshape((4, 4))
        cml_model = run_and_compare_specific_input(f, (x,), atol=0.0, rtol=0.0)
        ops = get_model_instruction_types(cml_model)
        assert "while_loop" not in ops
        assert "sliding_windows" not in ops


class TestAsinhAcoshNumerics:
    """Numerical stability of `chlo.asinh` and `chlo.acosh` across fp16 and fp32."""

    @pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
    def test_asinh_wide_range(self, dtype):
        base = [
            -65504.0, -1000.0, -300.0, -40.0, -10.0, -2.0, -1.0,
            -0.5, -0.1, -1e-2, -1e-3, -1e-4, 0.0,
            1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 10.0, 40.0, 300.0, 1000.0, 65504.0,
        ]
        if dtype == jnp.float32:
            base = [-1e20, -1e10, *base, 1e10, 1e20]
        x = jnp.array(base, dtype=dtype)
        atol = 2e-2 if dtype == jnp.float16 else 1e-4
        rtol = 5e-3 if dtype == jnp.float16 else 1e-5
        run_and_compare_jit_lowering(jnp.arcsinh, (x,), atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
    def test_acosh_wide_range(self, dtype):
        base = [1.0, 1.001, 1.01, 1.1, 1.5, 1.99, 2.0, 2.01, 10.0, 40.0, 300.0, 1000.0, 65504.0]
        if dtype == jnp.float32:
            base = [*base, 1e10, 1e20]
        x = jnp.array(base, dtype=dtype)
        atol = 2e-2 if dtype == jnp.float16 else 1e-4
        rtol = 5e-3 if dtype == jnp.float16 else 1e-5
        run_and_compare_jit_lowering(jnp.arccosh, (x,), atol=atol, rtol=rtol)

    @pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
    def test_asinh_acosh_special_values(self, dtype):
        np_dt = np.float16 if dtype == jnp.float16 else np.float32
        x_np = np.array([-np.inf, -5.0, 0.0, 0.5, np.inf, np.nan], dtype=np_dt)
        for fn, np_fn in ((jnp.arcsinh, np.arcsinh), (jnp.arccosh, np.arccosh)):
            jitted = jax.jit(fn)
            hlo_module = jitted.lower(jnp.asarray(x_np)).compiler_ir("stablehlo")
            mil_program = convert(hlo_module, minimum_deployment_target=ct.target.iOS18)
            pipeline = build_pass_pipeline()
            pipeline.remove_passes(["common::add_fp16_cast"])
            cml_model = ct.convert(
                mil_program,
                source="milinternal",
                minimum_deployment_target=ct.target.iOS18,
                pass_pipeline=pipeline,
                compute_units=ct.ComputeUnit.CPU_ONLY,
            )
            in_name = cml_model.get_spec().description.input[0].name
            got = np.asarray(next(iter(cml_model.predict({in_name: x_np}).values())))
            with np.errstate(invalid="ignore"):
                expected = np_fn(x_np)
            np.testing.assert_allclose(got, expected, rtol=1e-2, atol=1e-2, equal_nan=True)

    def test_asinh_fp32_under_default_fp16_pipeline(self):
        x = np.array([-1000.0, -300.0, -40.0, -1.0, -0.01, 0.0, 0.01, 1.0, 40.0, 300.0, 1000.0], dtype=np.float32)
        got = _predict_default_fp16_pipeline(jnp.arcsinh, x)
        expected = np.arcsinh(x)
        assert np.all(np.isfinite(got)), f"Non-finite output under fp16 pipeline: {got}"
        np.testing.assert_allclose(got, expected, atol=2e-2, rtol=5e-3)

    def test_acosh_fp32_under_default_fp16_pipeline(self):
        x = np.array([1.0, 1.01, 1.5, 2.0, 40.0, 300.0, 1000.0], dtype=np.float32)
        got = _predict_default_fp16_pipeline(jnp.arccosh, x)
        expected = np.arccosh(x)
        assert np.all(np.isfinite(got)), f"Non-finite output under fp16 pipeline: {got}"
        np.testing.assert_allclose(got, expected, atol=2e-2, rtol=5e-3)


class TestAtanhExpm1Numerics:
    """`atanh` and `expm1` must not cancel catastrophically for small |x|."""

    @pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
    def test_atanh_small_and_boundary(self, dtype):
        np_dt = np.dtype(dtype)
        vals = [-0.999, -0.5, -0.4, -1e-2, -1e-3, -1e-4, 0.0, 1e-4, 1e-3, 1e-2, 0.4, 0.5, 0.999]
        if np_dt == np.float32:
            vals += [1e-7, -1e-7, 1e-20]
        x_np = np.array(vals, dtype=np_dt)
        got = _predict_without_fp16_cast(jnp.arctanh, x_np)
        np.testing.assert_allclose(got, np.arctanh(x_np.astype(np.float64)), rtol=4 * np.finfo(np_dt).eps, atol=0)

    @pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
    def test_expm1_small_and_special(self, dtype):
        np_dt = np.dtype(dtype)
        vals = [-20.0, -3.0, -0.5, -1e-2, -1e-3, -1e-4, 0.0, 1e-4, 1e-3, 1e-2, 0.5, 3.0, 10.0]
        if np_dt == np.float32:
            vals += [1e-7, -1e-7, 1e-20, 80.0]
        x_np = np.array(vals, dtype=np_dt)
        got = _predict_without_fp16_cast(jnp.expm1, x_np)
        np.testing.assert_allclose(got, np.expm1(x_np.astype(np.float64)), rtol=4 * np.finfo(np_dt).eps, atol=0)

        special = np.array([-np.inf, np.inf, np.nan, -100.0], dtype=np_dt)
        got = _predict_without_fp16_cast(jnp.expm1, special)
        np.testing.assert_array_equal(got, np.array([-1.0, np.inf, np.nan, -1.0], dtype=np_dt))


def _predict_without_fp16_cast(jax_func, x_np: np.ndarray) -> np.ndarray:
    jitted = jax.jit(jax_func)
    hlo_module = jitted.lower(jnp.asarray(x_np)).compiler_ir("stablehlo")
    mil_program = convert(hlo_module, minimum_deployment_target=ct.target.iOS18)
    pipeline = build_pass_pipeline()
    pipeline.remove_passes(["common::add_fp16_cast"])
    cml_model = ct.convert(
        mil_program,
        source="milinternal",
        minimum_deployment_target=ct.target.iOS18,
        pass_pipeline=pipeline,
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    in_name = cml_model.get_spec().description.input[0].name
    return np.asarray(next(iter(cml_model.predict({in_name: x_np}).values())))
