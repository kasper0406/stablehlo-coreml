"""Regression tests for integer and boolean padding (exactness under fp16 pipeline & bool support)."""

import platform
import subprocess
from functools import partial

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


def _int32_backend_diagnostics() -> str:
    """Collect hardware and CoreML int32 backend diagnostics when exactness fails."""
    lines = [f"platform={platform.platform()} mac_ver={platform.mac_ver()}"]
    for key in (
        "machdep.cpu.brand_string",
        "kern.hv_vmm_present",
        "hw.optional.arm.FEAT_SME",
    ):
        proc = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=False)
        val = proc.stdout.strip() if proc.returncode == 0 else f"err:{proc.stderr.strip()}"
        lines.append(f"{key}={val}")

    probe_x = np.array([2049, 100000, -100000, 16777217, -16777217], dtype=np.int32)

    @mb.program(input_specs=[mb.TensorSpec(shape=(5,), dtype=types.int32)], opset_version=ct.target.iOS18)
    def prog_add(x):
        return mb.add(x=x, y=np.int32(1))

    @mb.program(input_specs=[mb.TensorSpec(shape=(5,), dtype=types.int32)], opset_version=ct.target.iOS18)
    def prog_concat(x):
        c1 = mb.const(val=np.array([100000], dtype=np.int32))
        return mb.concat(values=[c1, x], axis=0)

    for label, prog in (("add_1", prog_add), ("concat", prog_concat)):
        for cu in (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.ALL):
            pipe = ct.PassPipeline.DEFAULT
            pipe.remove_passes(["common::add_int16_cast"])
            m = ct.convert(
                prog,
                source="milinternal",
                minimum_deployment_target=ct.target.iOS18,
                pass_pipeline=pipe,
                compute_units=cu,
            )
            try:
                out = np.asarray(next(iter(m.predict({"x": probe_x}).values())))
                plan = ct.models.compute_plan.MLComputePlan.load_from_path(
                    m.get_compiled_model_path(), compute_units=cu
                )
                devices = []
                for op in plan.model_structure.program.functions["main"].block.operations:
                    if op.operator_name != "const":
                        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                        pref = type(usage.preferred_compute_device).__name__ if usage else None
                        supp = [type(d).__name__ for d in usage.supported_compute_devices] if usage else None
                        devices.append(f"{op.operator_name}:pref={pref},supp={supp}")
                lines.append(f"probe {label}[{cu.name}]: out={out.tolist()} devices={devices}")
            finally:
                release_coreml_proxy(m)
    return "\n".join(lines)


def _predict_default_fp16_pipeline(jax_func, inputs):
    """Export ``jax_func`` and predict through CoreML's default fp16 pipeline
    (keeping ``common::add_fp16_cast``)."""
    hlo_module = export_hlo_module(jax_func, inputs)
    mil_program = convert(hlo_module, minimum_deployment_target=ct.target.iOS18)
    cml_model = ct.convert(
        mil_program,
        source="milinternal",
        minimum_deployment_target=ct.target.iOS18,
        pass_pipeline=build_pass_pipeline(),
        compute_units=ct.ComputeUnit.CPU_ONLY,
    )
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
        """Integers > 2048, > 65504, and > 2^24 must not be rounded or overflowed via fp32/fp16."""
        def f(x):
            return jnp.pad(x, (1, 2), constant_values=jnp.int32(100000))

        x = jnp.array([2049, 100000, -100000, 16777217, -16777217], dtype=jnp.int32)
        expected = np.asarray(f(x))
        got = _predict_default_fp16_pipeline(f, (x,))
        if not np.array_equal(got, expected):
            np.testing.assert_array_equal(got, expected, err_msg=_int32_backend_diagnostics())

    def test_pad_int32_2d_exact_under_default_fp16_pipeline(self):
        def f(x):
            return jnp.pad(x, ((1, 0), (2, 1)), constant_values=jnp.int32(-70000))

        x = jnp.array([[2049, 100000], [-100000, 16777217]], dtype=jnp.int32)
        expected = np.asarray(f(x))
        got = _predict_default_fp16_pipeline(f, (x,))
        np.testing.assert_array_equal(got, expected)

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
