"""Dynamic broadcast MIL construction helpers.

Separates compile-time target output dimensions (``known_output_shape``, a
sequence of concrete ``int`` values or ``None`` for dynamic axes translated
from MLIR by the caller) from MIL tensor shapes (whose dynamic axes are MIL
symbols checked with ``is_symbolic``).
"""

import numpy as np
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.types.symbolic import any_symbolic, is_symbolic

from .shape_utils import extract_dim_scalar
from .utils import dtype_str


def _trace_dim_source(dim_var):
    """Trace a scalar dim Var back to ``(source_tensor, source_axis)`` if it came from ``shape(x)[axis]``."""
    var = dim_var
    while var.op is not None and var.op.op_type == "cast":
        var = var.op.x
    if var.op is not None and var.op.op_type == "slice_by_index":
        src = var.op.x
        begin = var.op.begin.val
        begin_mask = var.op.begin_mask.val if var.op.begin_mask is not None else None
        if (
            src.op is not None
            and src.op.op_type == "shape"
            and begin is not None
            and len(begin) == 1
            and int(begin[0]) >= 0
            and (begin_mask is None or not begin_mask[0])
        ):
            return (src.op.x, int(begin[0]))
    return None


def _find_fill_like_reference(known_output_shape, target_shape):
    """Build a MIL tensor with exact ``known_output_shape`` derived from graph inputs for ``mb.fill_like``.

    Returns ``None`` if dynamic dims cannot be traced to a single source tensor.
    Using ``fill_like(ref_tensor=...)`` instead of ``fill(shape=target_shape)`` or
    ``range_1d`` avoids Espresso dynamic execution failures (both dynamic ``fill``
    and 2-way broadcasts against ``range_1d``-derived tensors fail at runtime on
    virtualized macOS CPU runners).
    """
    rank = len(known_output_shape)
    dynamic_sources = {}
    for axis, out_dim in enumerate(known_output_shape):
        if out_dim is None:
            dim_scalar = extract_dim_scalar(target_shape, axis)
            src = _trace_dim_source(dim_scalar)
            if src is None:
                return None
            dynamic_sources[axis] = src

    if not dynamic_sources:
        return None

    src_tensors = {src for src, _ in dynamic_sources.values()}
    if len(src_tensors) != 1:
        return None
    ref = next(iter(src_tensors))

    # Fast path: `ref` already has the exact target shape.
    if ref.rank == rank and all(
        (axis in dynamic_sources and dynamic_sources[axis][1] == axis)
        or (
            axis not in dynamic_sources
            and not is_symbolic(ref.shape[axis])
            and int(ref.shape[axis]) == int(known_output_shape[axis])
        )
        for axis in range(rank)
    ):
        return ref

    # General single-source path: slice unused axes of `ref` to size 1, reorder the
    # dynamic axes to match `known_output_shape`, insert unit dims, and tile static dims > 1.
    src_axes = [dynamic_sources[a][1] for a in sorted(dynamic_sources)]
    if len(set(src_axes)) != len(src_axes):
        return None
    used_src_axes = set(src_axes)
    if len(used_src_axes) < ref.rank:
        end = [0 if a in used_src_axes else 1 for a in range(ref.rank)]
        end_mask = [a in used_src_axes for a in range(ref.rank)]
        ref = mb.slice_by_index(
            x=ref,
            begin=[0] * ref.rank,
            end=end,
            end_mask=end_mask,
        )
        squeeze_axes = [a for a in range(ref.rank) if a not in used_src_axes]
        if squeeze_axes:
            ref = mb.squeeze(x=ref, axes=squeeze_axes)
    sorted_src_axes = sorted(used_src_axes)
    perm = [sorted_src_axes.index(a) for a in src_axes]
    if perm != list(range(len(perm))):
        ref = mb.transpose(x=ref, perm=perm)
    static_positions = [a for a in range(rank) if a not in dynamic_sources]
    if static_positions:
        ref = mb.expand_dims(x=ref, axes=static_positions)
    reps = [
        int(known_output_shape[a]) if (a not in dynamic_sources and int(known_output_shape[a]) > 1) else 1
        for a in range(rank)
    ]
    if any(r > 1 for r in reps):
        ref = mb.tile(x=ref, reps=reps)
    return ref


def materialize_broadcast(
    x,
    known_output_shape,
    target_shape,
    *,
    consumers_broadcast: bool = False,
    consumers_strip_tile: bool = False,
):
    """Materialize size-1 broadcasts in MIL tensor ``x`` to match ``known_output_shape``.

    ``known_output_shape`` holds each target axis's compile-time size as an
    ``int`` or ``None`` when dynamic (translated from an MLIR output shape by
    the caller). ``x`` is a MIL tensor (with MIL symbols on dynamic axes), and
    ``target_shape`` is the 1D int32 runtime shape tensor.

    - Static-only tensors (or broadcasts whose consumers let
      ``remove_broadcast_tiles`` strip the tile) use ``mb.tile`` for static dims > 1.
    - Otherwise, prefer ``mb.fill_like(ref_tensor=...)`` when ``target_shape`` traces
      to an existing graph tensor so the broadcast is a 1-way ``add``/``logical_or``
      against a tensor carrying the full dynamic shape (matching ``broadcast_select_operands``).
    - If no single reference tensor exists, fall back to per-axis zero tensors
      (static zeros for static dims, ``range_1d`` zeros for dynamic dims), casting
      ``bool`` through ``int32`` because E5RT fails on ``logical_or`` broadcasting
      of ``range_1d``-derived ``bool`` tensors.
    - When ``consumers_broadcast`` is True, dynamic broadcasts are left for MIL
      auto-broadcast (or ``broadcast_select_operands``) on the consumer.
    """
    rank = len(known_output_shape)
    static_axes = []
    dynamic_axes = []
    for axis, (in_dim, out_dim) in enumerate(zip(x.shape, known_output_shape)):
        if is_symbolic(in_dim) or int(in_dim) != 1:
            continue
        if out_dim is None:
            dynamic_axes.append(axis)
        elif out_dim > 1:
            static_axes.append((axis, int(out_dim)))

    if static_axes and (not any_symbolic(x.shape) or consumers_strip_tile):
        reps = [1] * rank
        for axis, out_dim in static_axes:
            reps[axis] = out_dim
        x = mb.tile(x=x, reps=reps)
        static_axes = []

    if consumers_broadcast:
        dynamic_axes = []

    if not static_axes and not dynamic_axes:
        return x

    orig_dtype = x.dtype
    ref_tensor = _find_fill_like_reference(known_output_shape, target_shape)
    if ref_tensor is not None:
        fill_dtype = types.int32 if (types.is_int(orig_dtype) and orig_dtype != types.int32) else orig_dtype
        zeros = mb.fill_like(
            ref_tensor=ref_tensor,
            value=types.nptype_from_builtin(fill_dtype)(0),
        )
        if fill_dtype != orig_dtype:
            zeros = mb.cast(x=zeros, dtype=dtype_str(orig_dtype))
        return mb.logical_or(x=x, y=zeros) if types.is_bool(orig_dtype) else mb.add(x=x, y=zeros)

    cast_bool = types.is_bool(orig_dtype)
    work_dtype = types.int32 if cast_bool else orig_dtype
    if cast_bool:
        x = mb.cast(x=x, dtype="int32")

    for axis, out_dim in static_axes:
        zero_shape = [1] * rank
        zero_shape[axis] = out_dim
        zeros_static = np.zeros(zero_shape, dtype=types.nptype_from_builtin(work_dtype))
        x = mb.add(x=x, y=zeros_static)

    for axis in dynamic_axes:
        dim_size = extract_dim_scalar(target_shape, axis)
        r = mb.range_1d(start=np.int32(0), end=dim_size, step=np.int32(1))
        zeros_1d = mb.mul(x=r, y=np.int32(0))
        if work_dtype != types.int32:
            zeros_1d = mb.cast(x=zeros_1d, dtype=dtype_str(work_dtype))
        axes_to_add = [d for d in range(rank) if d != axis]
        zeros_nd = mb.expand_dims(x=zeros_1d, axes=axes_to_add) if axes_to_add else zeros_1d
        x = mb.add(x=x, y=zeros_nd)

    if cast_bool:
        x = mb.cast(x=x, dtype="bool")
    return x
