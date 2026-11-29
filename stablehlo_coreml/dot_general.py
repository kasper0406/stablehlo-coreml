"""MIL lowering for StableHLO ``dot_general``."""

from math import prod

import numpy as np
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil.types.symbolic import any_symbolic, is_symbolic

from .shape_utils import slice_shape_range

# Maximum static product of rhs result dims before the trailing axis for the
# Espresso unflattened-lhs split+stack workaround.
_MAX_UNFLATTENED_RHS_SPLIT_PRODUCT = 64


def _reshape_product(dims) -> int:
    """Return the integer product of ``dims``, or ``-1`` (reshape inference marker) if any dim is symbolic."""
    if any_symbolic(dims):
        return -1
    return prod(int(dim) for dim in dims)


def _reshape_operand_for_matmul(
    tensor,
    batch_shape,
    result_dims,
    contracting_dims,
    result_count: int,
    contracted_count: int,
    side_name: str,
):
    """Reshape a transposed operand from ``(batch…, result…, contract…)`` to ``(batch…, R, K)``.

    When ``len(result_dims) == 1`` and ``len(contracting_dims) == 1`` the tensor is
    already in the right layout and we skip the reshape entirely, which avoids the
    two-unknown-dims problem when both are symbolic.
    """
    if len(result_dims) == 1 and len(contracting_dims) == 1:
        return tensor
    if result_count == -1 and contracted_count == -1:
        raise ValueError(
            f"dot_general: cannot reshape {side_name} — "
            f"both result-dim product and contracting-dim product are symbolic."
        )
    target = list(batch_shape) + [result_count, contracted_count]
    n_unknown = sum(1 for d in target if is_symbolic(d) or d == -1)
    if n_unknown <= 1:
        mil_shape = [-1 if is_symbolic(d) else int(d) for d in target]
        return mb.reshape(x=tensor, shape=mil_shape)

    # Multiple symbolic dims: assemble the target shape dynamically from `tensor`'s
    # runtime shape (batch dims sit at axes 0..n_batch-1 after the transpose).
    n_batch = len(batch_shape)
    tensor_shape = mb.shape(x=tensor)
    parts = []
    if n_batch > 0:
        parts.append(slice_shape_range(tensor_shape, 0, n_batch))
    if result_count == -1 and len(result_dims) == 1:
        parts.append(slice_shape_range(tensor_shape, n_batch, n_batch + 1))
    else:
        parts.append(np.array([result_count], dtype=np.int32))
    if contracted_count == -1 and len(contracting_dims) == 1:
        contract_axis = n_batch + len(result_dims)
        parts.append(slice_shape_range(tensor_shape, contract_axis, contract_axis + 1))
    else:
        parts.append(np.array([contracted_count], dtype=np.int32))
    return mb.reshape(x=tensor, shape=mb.concat(values=parts, axis=0))


def _restore_result_shape(
    result,
    t_lhs,
    t_rhs,
    batch_shape,
    lhs_result_dims,
    rhs_result_dims,
    final_shape,
    n_final_sym: int,
):
    """Squeeze dummy result axes and unflatten multi-dim result groups after ``mb.matmul``."""
    n_batch = len(batch_shape)

    # Squeeze fake dims when a side has no result dims
    if len(lhs_result_dims) == 0 and len(rhs_result_dims) == 0:
        if batch_shape:
            result = mb.squeeze(x=result, axes=[-2, -1])
        else:
            result = mb.reshape(x=result, shape=(1,))
    elif len(lhs_result_dims) == 0:
        result = mb.squeeze(x=result, axes=[n_batch])
    elif len(rhs_result_dims) == 0:
        result = mb.squeeze(x=result, axes=[-1])

    # Reshape from (batch…, M, N) back to (batch…, L1, …, Ln, R1, …, Rm).
    # Only needed when at least one side flattened >1 result dimensions.
    if len(lhs_result_dims) > 1 or len(rhs_result_dims) > 1:
        if n_final_sym == 0:
            if list(result.shape) != final_shape:
                result = mb.reshape(x=result, shape=final_shape)
        elif n_final_sym == 1:
            mil_shape = [int(d) if not is_symbolic(d) else -1 for d in final_shape]
            result = mb.reshape(x=result, shape=mil_shape)
        else:
            # Multiple symbolic dims: assemble the target shape dynamically from
            # `t_lhs` (batch + lhs result dims) and `t_rhs` (rhs result dims).
            parts = []
            lhs_shape_var = mb.shape(x=t_lhs)
            if n_batch + len(lhs_result_dims) > 0:
                parts.append(slice_shape_range(lhs_shape_var, 0, n_batch + len(lhs_result_dims)))
            if len(rhs_result_dims) > 0:
                rhs_shape_var = mb.shape(x=t_rhs)
                parts.append(slice_shape_range(rhs_shape_var, n_batch, n_batch + len(rhs_result_dims)))
            dynamic_final_shape = parts[0] if len(parts) == 1 else mb.concat(values=parts, axis=0)
            result = mb.reshape(x=result, shape=dynamic_final_shape)

    return result


def dot_general(
    lhs,
    rhs,
    lhs_batching_dims,
    rhs_batching_dims,
    lhs_contracting_dims,
    rhs_contracting_dims,
    *,
    lhs_rank: int | None = None,
    rhs_rank: int | None = None,
):
    """Lower a general batched contraction via transpose → reshape → matmul → reshape.

    See https://github.com/openxla/stablehlo/blob/main/docs/spec.md#dot_general.

    Handles both static and dynamic (symbolic) shapes in a single code path. For
    static shapes every reshape target is a known integer. For symbolic shapes we
    use ``-1`` to let MIL infer one unknown dimension per reshape (MIL limitation:
    at most one ``-1`` per reshape call), and assemble dynamic shape vectors or
    use the Espresso unflattened-lhs workaround when multiple dims are symbolic.

    ``lhs_rank`` / ``rhs_rank`` may be passed explicitly by callers whose rank-0
    scalars were promoted to shape ``(1,)`` in MIL.
    """
    lhs_batching_dims = [int(d) for d in lhs_batching_dims]
    rhs_batching_dims = [int(d) for d in rhs_batching_dims]
    lhs_contracting_dims = [int(d) for d in lhs_contracting_dims]
    rhs_contracting_dims = [int(d) for d in rhs_contracting_dims]

    if lhs_rank is None:
        lhs_rank = len(lhs.shape)
    if rhs_rank is None:
        rhs_rank = len(rhs.shape)

    lhs_result_dims = [d for d in range(lhs_rank) if d not in lhs_batching_dims + lhs_contracting_dims]
    rhs_result_dims = [d for d in range(rhs_rank) if d not in rhs_batching_dims + rhs_contracting_dims]

    # Transpose to [batch…, result…, contract…]
    lhs_perm = lhs_batching_dims + lhs_result_dims + lhs_contracting_dims
    rhs_perm = rhs_batching_dims + rhs_result_dims + rhs_contracting_dims
    t_lhs = lhs if lhs_perm == list(range(lhs_rank)) else mb.transpose(x=lhs, perm=lhs_perm)
    t_rhs = rhs if rhs_perm == list(range(rhs_rank)) else mb.transpose(x=rhs, perm=rhs_perm)

    n_batch = len(lhs_batching_dims)
    batch_shape = tuple(
        lhs.shape[d] if is_symbolic(lhs.shape[d]) else int(lhs.shape[d])
        for d in lhs_batching_dims
    )

    contracted_count = _reshape_product([lhs.shape[d] for d in lhs_contracting_dims])

    lhs_result_shapes = [lhs.shape[d] for d in lhs_result_dims]
    rhs_result_shapes = [rhs.shape[d] for d in rhs_result_dims]
    lhs_result_count = _reshape_product(lhs_result_shapes)
    rhs_result_count = _reshape_product(rhs_result_shapes)

    final_shape = list(batch_shape)
    final_shape += [int(d) if not is_symbolic(d) else d for d in lhs_result_shapes]
    final_shape += [int(d) if not is_symbolic(d) else d for d in rhs_result_shapes]
    n_final_sym = sum(1 for d in final_shape if is_symbolic(d))

    # When the final shape has >1 symbolic dim, a dynamic-shape `reshape` fails
    # to execute under Core ML's Espresso CPU backend (e.g. virtualized macOS
    # runners). When contracting has 1 dim and rhs result dims are static, keep
    # lhs's result dims unflattened through `matmul` and split the trailing
    # static rhs result dims with `split` + `stack` instead of dynamic reshape.
    can_keep_lhs_unflattened = (
        n_final_sym > 1
        and len(lhs_contracting_dims) == 1
        and bool(lhs_result_dims)
        and bool(rhs_result_dims)
        and len(final_shape) <= 5
        and not any_symbolic(rhs_result_shapes)
        and prod(int(dim) for dim in rhs_result_shapes[:-1]) <= _MAX_UNFLATTENED_RHS_SPLIT_PRODUCT
        and (not batch_shape or sum(is_symbolic(d) for d in batch_shape) + (contracted_count == -1) <= 1)
    )
    if can_keep_lhs_unflattened:
        c_lhs = t_lhs
        c_rhs = _reshape_operand_for_matmul(
            t_rhs,
            batch_shape,
            rhs_result_dims,
            rhs_contracting_dims,
            rhs_result_count,
            contracted_count,
            "rhs",
        )
        if n_batch > 0 and len(lhs_result_dims) > 1:
            c_rhs = mb.expand_dims(
                x=c_rhs,
                axes=list(range(n_batch, n_batch + len(lhs_result_dims) - 1)),
            )
        result = mb.matmul(x=c_lhs, y=c_rhs, transpose_y=True)
        for dim_size in rhs_result_shapes[:-1]:
            dim_int = int(dim_size)
            if dim_int == 1:
                result = mb.expand_dims(x=result, axes=[-2])
            else:
                parts = mb.split(x=result, num_splits=dim_int, axis=-1)
                result = mb.stack(values=parts, axis=-2)
        return result

    c_lhs = _reshape_operand_for_matmul(
        t_lhs,
        batch_shape,
        lhs_result_dims,
        lhs_contracting_dims,
        lhs_result_count,
        contracted_count,
        "lhs",
    )
    c_rhs = _reshape_operand_for_matmul(
        t_rhs,
        batch_shape,
        rhs_result_dims,
        rhs_contracting_dims,
        rhs_result_count,
        contracted_count,
        "rhs",
    )

    # (batch…, M, K) × (batch…, N, K)^T → (batch…, M, N)
    result = mb.matmul(x=c_lhs, y=c_rhs, transpose_y=True)

    return _restore_result_shape(
        result,
        t_lhs,
        t_rhs,
        batch_shape,
        lhs_result_dims,
        rhs_result_dims,
        final_shape,
        n_final_sym,
    )
