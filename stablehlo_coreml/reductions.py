import numpy as np
from coremltools import _logger as logger
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.types.symbolic import any_symbolic, is_symbolic
from jaxlib.mlir.dialects.stablehlo import AddOp, AndOp, DivOp, MaxOp, MinOp, MulOp, OrOp, ReturnOp, SubtractOp

from .shape_utils import slice_shape_scalar
from .translation_context import TranslationContext
from .utils import dtype_str, get_numpy_type, index_by_slices, iterate_indexes_in_shapes, update_tensor_by_slice, zero_tensor


def match_computation(hlo_body):
    if len(hlo_body.blocks) != 1:
        return None, None, None
    args = list(hlo_body.blocks[0].arguments)
    ops = list(hlo_body.blocks[0].operations)

    # Check for the special "update" mode (overwrite)
    # This corresponds to returning the second argument (the update value)
    if len(ops) == 1 and isinstance(ops[0], ReturnOp) and ops[0].operands[0] == args[1]:
        # This is the "update" mode: return args[1] (the update value)
        # We define a lambda that just returns the update value
        def mil_binary_op(x, y):
            return y
        mode = "update"
        return None, mil_binary_op, mode

    # Simple matches are where the `hlo_body` is on the form
    #   return _generic_reduction_op_type_(`args`)
    # In that case, if MIL has an equivalent of `_generic_reduction_op_`, we simply delegate to that
    simple_matches = {
        MaxOp: (mb.reduce_max, mb.maximum, "max"),
        MinOp: (mb.reduce_min, mb.minimum, "min"),
        AddOp: (mb.reduce_sum, mb.add, "add"),
        MulOp: (mb.reduce_prod, mb.mul, "mul"),
        SubtractOp: (None, mb.sub, "sub"),
        DivOp: (None, mb.real_div, "div"),
        OrOp: (None, mb.logical_or, "or"),
        AndOp: (None, mb.logical_and, "and"),
    }

    # Ops for which the operand order does not matter
    commutative_ops = (MaxOp, MinOp, AddOp, MulOp, OrOp, AndOp)

    for generic_reduce_op_type, mil_equivalents in simple_matches.items():
        if len(ops) == 2 and isinstance(ops[0], generic_reduce_op_type) and isinstance(ops[1], ReturnOp):
            operands = list(ops[0].operands)
            operands_match = operands == args or (
                issubclass(generic_reduce_op_type, commutative_ops) and operands == args[::-1]
            )
            if operands_match and list(ops[1].operands) == list(ops[0].results):
                return mil_equivalents

    return None, None, None


def match_simple_reduce_window(body, inputs, init_values, window_dimensions, window_strides):
    _, _, mode = match_computation(body)
    if mode not in ("min", "max", "add"):
        return None
    if len(inputs) != 1:
        return None

    window_dimensions = list(window_dimensions)
    window_strides = list(window_strides)

    x = inputs[0]
    rank = len(window_dimensions)

    # Per the StableHLO spec, the init value participates in every window's reduction:
    #   result = reduce(window_elements, init_value)
    # The pooling/conv ops below do not know about the init value, so we fold it in
    # exactly once after pooling. Note that padded elements are handled separately
    # (the converter pads the input with the init value before calling this function).
    mil_init_fold = {"max": mb.maximum, "min": mb.minimum, "add": mb.add}[mode]

    def fold_init_value(res):
        return mil_init_fold(x=res, y=init_values[0])

    # CoreML pool/conv instructions support up to 3 spatial dimensions for sliding windows.
    spatial_rank = 0
    for i in range(rank):
        if window_dimensions[i] > 1 or window_strides[i] > 1:
            spatial_rank = rank - i
            break

    if spatial_rank == 0:
        # Even for windows of size 1, the init value still seeds each window's reduction.
        return fold_init_value(x)

    if spatial_rank > 3:
        return None

    spatial_kernel = window_dimensions[rank - spatial_rank:rank]
    spatial_strides = window_strides[rank - spatial_rank:rank]

    x_shape = mb.shape(x=x)

    # Flatten all leading dimensions into a single batch dimension, and set channel dimension to 1.
    b_shape = np.array([-1], dtype=np.int32)
    c_shape = np.array([1], dtype=np.int32)
    s_shape = mb.slice_by_size(x=x_shape, begin=[rank - spatial_rank], size=[spatial_rank])
    new_shape = mb.concat(values=[b_shape, c_shape, s_shape], axis=0)

    x_reshaped = mb.reshape(x=x, shape=new_shape)

    # mb.max_pool and mb.conv do not support integer types.
    x_dtype = x.dtype
    is_int_or_bool = types.is_int(x_dtype) or types.is_bool(x_dtype)
    if is_int_or_bool:
        x_reshaped = mb.cast(x=x_reshaped, dtype="fp32")

    match mode:
        case "max":
            pool_res = mb.max_pool(x=x_reshaped, kernel_sizes=spatial_kernel, strides=spatial_strides, pad_type="valid")
        case "min":
            zero = get_numpy_type(x_reshaped)(0.0)
            x_neg = mb.sub(x=zero, y=x_reshaped)
            pool_res = mb.max_pool(x=x_neg, kernel_sizes=spatial_kernel, strides=spatial_strides, pad_type="valid")
            pool_res = mb.sub(x=zero, y=pool_res)
        case "add":
            weight = np.ones((1, 1) + tuple(spatial_kernel), dtype=np.float32 if is_int_or_bool else get_numpy_type(x))
            pool_res = mb.conv(x=x_reshaped, weight=weight, strides=spatial_strides, pad_type="valid")
        case _:
            return None

    if is_int_or_bool:
        pool_res = mb.cast(x=mb.round(x=pool_res), dtype=dtype_str(x_dtype))

    # Reshape back to the output dims mapping
    if rank == spatial_rank:
        out_shape = mb.slice_by_size(x=mb.shape(x=pool_res), begin=[2], size=[spatial_rank])
    else:
        leading_shape = mb.slice_by_size(x=x_shape, begin=[0], size=[rank - spatial_rank])
        pool_res_shape = mb.shape(x=pool_res)
        out_spatial_shape = mb.slice_by_size(x=pool_res_shape, begin=[2], size=[spatial_rank])
        out_shape = mb.concat(values=[leading_shape, out_spatial_shape], axis=0)

    final_res = mb.reshape(x=pool_res, shape=out_shape)

    # Fold in the init value after any cast back to the original dtype, so that the
    # init value (which has the original input dtype) is combined in its own dtype.
    return fold_init_value(final_res)


def _is_identity_init(mode, init_value, x) -> bool:
    """True if `init_value` is a constant equal to the identity element of `mode`.

    Combining a reduction result with the identity element is a no-op, so the
    clamp the StableHLO spec requires can be skipped. The dtype matters for the
    integer/boolean cases (max: the smallest representable value, min: the largest).
    """
    val = getattr(init_value, "val", None)
    if val is None:
        return False
    arr = np.asarray(val)
    if arr.size != 1:
        return False
    value = arr.reshape(-1)[0]

    dtype = x.dtype
    match mode:
        case "add":
            return bool(value == 0)
        case "mul":
            return bool(value == 1)
        case "or":
            return not bool(value)
        case "and":
            return bool(value)
        case "max" | "min":
            if types.is_bool(dtype):
                return bool(value) == (mode == "min")
            if types.is_float(dtype):
                return bool(np.isinf(value)) and ((value < 0) == (mode == "max"))
            if types.is_int(dtype):
                int_info = np.iinfo(types.nptype_from_builtin(dtype))
                return bool(value == (int_info.min if mode == "max" else int_info.max))
    return False


def _can_skip_init_value(mode, dimensions, inputs, init_values) -> bool:
    """True if folding in the reduction init value can be skipped entirely.

    This requires the init value to be the identity element of the reduction, and
    every reduced dimension to be statically known to be non-empty (for an empty
    reduction, the MIL reduce op result is undefined, so the init value must stay).
    """
    if len(inputs) != 1 or len(init_values) != 1:
        return False
    x = inputs[0]
    for dim in dimensions:
        size = x.shape[dim]
        if is_symbolic(size) or int(size) == 0:
            return False
    return _is_identity_init(mode, init_values[0], x)


def compute_reduction(converter, context: TranslationContext, inputs, dimensions, body, init_values, result_types):
    mil_reduction, mil_single_reduction, mode = match_computation(body)
    if mil_reduction and mil_single_reduction and len(inputs) == 1:
        res = mil_reduction(x=inputs[0], axes=np.array(dimensions, dtype=np.int32))
        # Handle initial value. If it is the identity element of the reduction, combining
        # it in is a no-op and we skip it to keep the generated program small.
        if not _can_skip_init_value(mode, dimensions, inputs, init_values):
            res = mil_single_reduction(x=res, y=init_values[0])
        return [res]

    # Boolean Or/And: MIL has no reduce_or/reduce_and, so lower via
    # cast(bool→int32) → reduce_max/reduce_min → cast(→bool) → logical combine.
    if mode in ("or", "and") and len(inputs) == 1 and types.is_bool(inputs[0].dtype):
        axes = np.array(dimensions, dtype=np.int32)
        x_int = mb.cast(x=inputs[0], dtype="int32")
        if mode == "or":
            res = mb.reduce_max(x=x_int, axes=axes)
        else:
            res = mb.reduce_min(x=x_int, axes=axes)
        res = mb.cast(x=res, dtype="bool")
        if not _can_skip_init_value(mode, dimensions, inputs, init_values):
            res = mil_single_reduction(x=res, y=init_values[0])
        return [res]

    # Fall back to loop implementation
    logger.warning("Falling back to while-loop implementation for reduction. This may be slower than expected!")

    input_rank = len(inputs[0].shape)
    input_shape_var = mb.shape(x=inputs[0]) if any_symbolic(inputs[0].shape) else None

    def _dim_extent(dim):
        size = inputs[0].shape[dim]
        if is_symbolic(size):
            return slice_shape_scalar(input_shape_var, dim)
        return int(size)

    # Notice for the loops we treat both `reduce_shape` and `result_shape` as being
    # of the input rank. This is to make computing element indexes easier.
    # When updating the result, we later pick out just the result indices
    # we care about in the actual result.
    reduce_shape = [_dim_extent(dim) if dim in dimensions else 1 for dim in range(input_rank)]
    result_shape = [_dim_extent(dim) if dim not in dimensions else 1 for dim in range(input_rank)]

    def compute_reduction_loop(result_idx, *partial_results):
        def compute_inner(element_idx, *acc):
            element_idx = mb.add(x=result_idx, y=element_idx)
            elements = [mb.reshape(x=index_by_slices(input, [element_idx]), shape=(1,)) for input in inputs]

            args = list(acc) + elements
            hlo_params = list(body.blocks[0].arguments)
            outputs = converter.invoke_hlo_function(context, "reduce_body", hlo_params, body, args)

            return outputs

        reduction_results = iterate_indexes_in_shapes(compute_inner, [reduce_shape], init_values)

        # The result rank is likely less than the input shape.
        # We need to pick the indexes in the result shape we want to update
        result_indices = [dim for dim in range(input_rank) if dim not in dimensions]
        if len(result_indices) != 0:
            result_idx = [mb.gather(x=result_idx, indices=result_indices)]
        else:
            result_idx = []

        return [
            update_tensor_by_slice(acc, result_idx, result)
            for acc, result in zip(partial_results, reduction_results)
        ]

    result_dims = [dim for dim in range(input_rank) if dim not in dimensions]
    if input_shape_var is not None and any(is_symbolic(inputs[0].shape[dim]) for dim in result_dims):
        mil_result_shape = mb.gather(x=input_shape_var, indices=np.array(result_dims, dtype=np.int32), axis=0)
        mil_results = [zero_tensor(mil_result_shape, get_numpy_type(result_type)) for result_type in result_types]
    else:
        mil_results = [zero_tensor(result_type.shape, get_numpy_type(result_type)) for result_type in result_types]
    mil_results = iterate_indexes_in_shapes(compute_reduction_loop, [result_shape], mil_results, unroll_limit=5)
    return mil_results


def compute_windowed_reduction(
    converter,
    context: TranslationContext,
    inputs,
    window_dimensions,
    window_strides,
    body,
    init_values,
    result_types
):
    def move_axis_last(arr, axis):
        permutation = list(range(len(arr.shape)))
        permutation.append(permutation.pop(axis))
        return mb.transpose(x=arr, perm=permutation)

    # First group all the dimensions being reduced over in a group at the end
    inputs_rank = len(window_dimensions)
    partitioned_inputs = []
    for input in inputs:
        transformed = mb.sliding_windows(
            x=input,
            axis=0,
            size=window_dimensions[0],
            stride=window_strides[0]
        )
        transformed = move_axis_last(transformed, 1)
        for axis in range(1, inputs_rank):
            transformed = mb.sliding_windows(
                x=transformed, axis=axis, size=window_dimensions[axis], stride=window_strides[axis])
            transformed = move_axis_last(transformed, axis + 1)
            # Contract the two last dimensions into one
            transformed_rank = len(transformed.shape)
            new_shape = mb.concat(values=[
                mb.slice_by_size(x=mb.shape(x=transformed), begin=[0], size=[transformed_rank - 2]),
                np.array([-1], dtype=np.int32)
            ], axis=0)
            transformed = mb.reshape(x=transformed, shape=new_shape)
        partitioned_inputs.append(transformed)

    # Then use the normal reduce implementation to compute the result
    reduction_dimension = len(partitioned_inputs[0].shape) - 1
    reduction_results = compute_reduction(
        converter=converter,
        context=context,
        inputs=partitioned_inputs,
        dimensions=[reduction_dimension],
        body=body,
        init_values=init_values,
        result_types=result_types,
    )
    return reduction_results
