"""MIL lowering for single-index scatter with partial window updates."""

import numpy as np
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.types.symbolic import any_symbolic, is_symbolic

from .shape_utils import dims_equal, shape_vector, slice_shape_range


def scatter_single_index(operand, scatter_indices, updates, reduction, mil_binary_op):
    """Single-index (rank-0 reduction) scatter supporting partial axis-0 window updates."""
    assert scatter_indices.shape == (1,), (
        f"unexpected input shape for scatter indices of {scatter_indices.shape}"
    )
    if updates.rank == operand.rank - 1:
        updates = mb.expand_dims(x=updates, axes=[0])
    assert updates.rank == operand.rank

    if (
        not is_symbolic(operand.shape[0])
        and not is_symbolic(updates.shape[0])
        and int(updates.shape[0]) > int(operand.shape[0])
    ):
        # Window can never fit inside axis 0; StableHLO scatter drops OOB windows.
        return operand

    operand_shape = mb.shape(x=operand) if is_symbolic(operand.shape[0]) else None

    # Helper to construct indices along axis 0, padded with zeros for trailing axes.
    def axis0_indices(bound):
        if operand.rank <= 1:
            return bound
        return mb.concat(values=(bound, np.zeros(operand.rank - 1, dtype=np.int32)), axis=0)

    if is_symbolic(updates.shape[0]):
        update_window_size = slice_shape_range(mb.shape(x=updates), 0, 1)
    else:
        update_window_size = np.int32(updates.shape[0])
    if operand_shape is not None:
        operand_dim0 = slice_shape_range(operand_shape, 0, 1)
    else:
        operand_dim0 = np.int32(operand.shape[0])

    # Out-of-bounds windows are skipped (StableHLO/XLA scatter semantics). Clamp
    # the slice start into [0, dim0 - window] so every runtime slice/index stays
    # in bounds, and guard the update with scalar `is_valid_index`.
    max_start = mb.maximum(x=mb.sub(x=operand_dim0, y=update_window_size), y=np.int32(0))
    start_index = mb.minimum(x=mb.maximum(x=scatter_indices, y=np.int32(0)), y=max_start)
    window_fits = mb.squeeze(
        x=mb.less_equal(x=mb.add(x=scatter_indices, y=update_window_size), y=operand_dim0),
        axes=[0],
    )
    is_valid_index = mb.logical_and(x=reduction, y=window_fits)

    is_full_axis0 = (
        not is_symbolic(operand.shape[0])
        and not is_symbolic(updates.shape[0])
        and int(operand.shape[0]) == int(updates.shape[0])
    )
    is_single_row_full_slice = (
        not is_symbolic(updates.shape[0])
        and int(updates.shape[0]) == 1
        and all(
            dims_equal(u, o)
            for u, o in zip(updates.shape[1:], operand.shape[1:])
        )
    )

    if is_full_axis0:
        # The window covers all of axis 0.
        return mb.select(
            cond=is_valid_index,
            a=mil_binary_op(x=operand, y=updates),
            b=operand,
        )

    if is_single_row_full_slice:
        # Single-row full-slice update: read the clamped row, apply the update
        # conditionally (keeping the select on the static-axis0 window rather
        # than a symbolic operand), and write back via `scatter_nd` with a
        # static (1, 1) in-bounds index so OOB writes back the unchanged row.
        if types.is_float(operand.dtype):
            current_value_slice = mb.gather(x=operand, indices=start_index, axis=0)
        else:
            update_shape = shape_vector(updates)
            current_value_slice = mb.slice_by_size(
                x=operand,
                begin=axis0_indices(start_index),
                size=update_shape,
            )
        new_value_slice = mil_binary_op(x=current_value_slice, y=updates)
        effective_update = mb.select(
            cond=is_valid_index,
            a=new_value_slice,
            b=current_value_slice,
        )
        return mb.scatter_nd(
            data=operand,
            indices=mb.expand_dims(x=start_index, axes=[1]),
            updates=effective_update,
            mode="update",
        )

    if not any_symbolic(operand.shape):
        # Multi-row window on a static operand: stitch before/window/after.
        end_index = mb.add(x=start_index, y=update_window_size)
        trailing_end_mask = [False] + [True] * (operand.rank - 1)
        before = mb.slice_by_index(
            x=operand,
            begin=(0,) * operand.rank,
            end=axis0_indices(start_index),
            end_mask=trailing_end_mask,
        )
        after = mb.slice_by_index(
            x=operand,
            begin=axis0_indices(end_index),
            end=(0,) * operand.rank,
            end_mask=[True] * operand.rank,
        )
        current_value_slice = mb.slice_by_index(
            x=operand,
            begin=axis0_indices(start_index),
            end=axis0_indices(end_index),
            end_mask=trailing_end_mask,
        )
        new_value_slice = mil_binary_op(x=current_value_slice, y=updates)
        result_if_valid = mb.concat(values=(before, new_value_slice, after), axis=0)
        result_if_valid = mb.reshape(
            x=result_if_valid,
            shape=shape_vector(operand),
        )
        return mb.select(
            cond=is_valid_index,
            a=result_if_valid,
            b=operand,
        )

    # Multi-row window on a symbolic operand: slice/select/slice_update.
    begin_indices = axis0_indices(start_index)
    update_shape = shape_vector(updates)
    end_indices = mb.add(x=begin_indices, y=update_shape)
    current_value_slice = mb.slice_by_size(
        x=operand,
        begin=begin_indices,
        size=update_shape,
    )
    new_value_slice = mil_binary_op(x=current_value_slice, y=updates)
    effective_update = mb.select(
        cond=is_valid_index,
        a=new_value_slice,
        b=current_value_slice,
    )
    return mb.slice_update(
        x=operand,
        update=effective_update,
        begin=begin_indices,
        end=end_indices,
    )
