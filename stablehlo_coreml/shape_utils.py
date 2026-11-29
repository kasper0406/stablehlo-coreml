"""Small reusable MIL shape-vector primitives.

These helpers operate strictly on MIL tensors and 1D int32 MIL shape vectors
(where dynamic dimensions are MIL symbols checked with ``is_symbolic``). MLIR
dynamic dimension sentinels and ``mb.reshape``'s ``-1`` inference marker are
kept separate in their respective callers.
"""

import numpy as np
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil.types.symbolic import any_symbolic, is_symbolic


def slice_shape_range(shape_var, start: int, end: int):
    """Extract contiguous slice ``[start:end]`` from a 1D MIL shape vector."""
    return mb.slice_by_index(
        x=shape_var,
        begin=[start],
        end=[end],
    )


def slice_shape_scalar(shape_var, axis: int):
    """Extract element ``axis`` of a 1D MIL shape vector as a rank-0 int32 scalar Var."""
    return mb.slice_by_index(
        x=shape_var,
        begin=[axis],
        end=[axis + 1],
        squeeze_mask=[True],
    )


def extract_dim_scalar(shape_var, axis: int):
    """Extract element ``axis`` of a 1D shape tensor as a scalar int32 Var.

    Unwraps ``concat(axis=0)`` and single-element ``reshape`` chains before
    falling back to :func:`slice_shape_scalar`, so dead ``concat`` ops on int32
    shape vectors are eliminated before runtime.
    """
    var = shape_var
    idx = axis
    while var.op is not None and var.op.op_type == "concat":
        axis_val = var.op.axis.val
        if axis_val is None or int(axis_val) != 0 or var.op.interleave.val:
            break
        offset = 0
        matched = None
        for part in var.op.values:
            if part.rank != 1 or is_symbolic(part.shape[0]):
                matched = None
                break
            length = int(part.shape[0])
            if offset <= idx < offset + length:
                matched = (part, idx - offset)
                break
            offset += length
        if matched is None:
            break
        var, idx = matched
    while (
        idx == 0
        and var.rank == 1
        and not is_symbolic(var.shape[0])
        and int(var.shape[0]) == 1
        and var.op is not None
        and var.op.op_type == "reshape"
    ):
        src = var.op.x
        if src.rank == 0:
            return src
        if src.rank == 1 and not is_symbolic(src.shape[0]) and int(src.shape[0]) == 1:
            var = src
        else:
            break
    return slice_shape_scalar(var, idx)


def shape_vector(tensor):
    """Return ``tensor``'s shape as a constant int32 vector when concrete or ``mb.shape`` when symbolic."""
    if any_symbolic(tensor.shape):
        return mb.shape(x=tensor)
    return np.array([int(d) for d in tensor.shape], dtype=np.int32)


def dims_equal(a, b) -> bool:
    """Structural equality of two shape dimensions, symbolic-aware.

    A symbolic dimension is only equal to the very same symbol; a symbolic
    dimension is never considered equal to a concrete one (it might happen to
    take that value at runtime, but we cannot prove it).
    """
    a_symbolic, b_symbolic = is_symbolic(a), is_symbolic(b)
    if a_symbolic != b_symbolic:
        return False
    if a_symbolic:
        return bool(a == b)
    return int(a) == int(b)
