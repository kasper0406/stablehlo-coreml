"""MIL pass: lower a dense layer's ``matmul`` against a constant weight to ``linear``.

The converter implements every ``dot_general`` as ``[transpose] -> [reshape] ->
matmul -> [reshape]`` (see ``op_dot_general``). For the most common contraction
of all -- an activation times a constant weight matrix, i.e. a dense layer --
that is::

    %flat = reshape(x=%x, shape=[B*T, K])                   # x: (B, T, K)
    %mm   = matmul(x=%flat, y=%W, transpose_y=True)         # W: const (N, K)
    %out  = reshape(x=%mm, shape=[B, T, N])
    %y    = add(x=%out, y=<const bias broadcast over N>)   # only with a bias

coremltools' own ``fuse_matmul_weight_bias`` only turns a ``matmul`` into
``linear`` when an ``add`` *directly* follows it, so it never fires here: the
reshape back to the activation's layout sits in between, and projections without
a bias (attention Q/K/V/O in most transformers) have no ``add`` at all. The
dense layers then stay generic batched matmuls, sandwiched between two reshapes.

``linear`` accepts an input of rank 1 to 3 and applies the weight to the last
axis, so for those ranks the whole sandwich is a single op::

    %y = linear(x=%x, weight=%W, bias=<bias>)

A vmapped ``W @ x`` (``equinox.nn.Linear`` under ``jax.vmap``) arrives with the
operands the other way round: ``dot_general`` yields ``(N, rows...)`` and JAX
moves the output axis last with a ``transpose``::

    %mm  = matmul(x=%W, y=%flat, transpose_y=True)          # (N, B*T)
    %out = reshape(x=%mm, shape=[N, B, T])                  # optional
    %t   = transpose(x=%out, perm=[1, 2, 0])                # (B, T, N)

which is the same ``linear`` once the transpose is part of the match.

Why a pass and not ``op_dot_general`` emitting ``linear`` directly: whether the
weight is a compile-time constant is only reliably known once constants are
folded (a weight often reaches the ``dot_general`` through a ``transpose`` or
``convert`` of the parameter), and running *after* the other fusion passes keeps
``fuse_attention_to_sdpa`` -- which matches ``matmul`` pairs -- seeing exactly the
graph it always has. The bias ``add`` and the output transpose are separate
StableHLO ops, so recognising them needs the graph anyway.

Rewrite rules -- each one keeps the computation exactly the same:

* The ``matmul`` has one non-constant float operand (the activation) and one
  constant rank-2 operand of the same type (the weight), and no
  ``transpose_x``.

  - Activation on the left: with ``transpose_y=True`` the weight is ``y``
    itself; otherwise it is ``y`` transposed, which is only done when ``y`` has
    no other reader (so a shared weight is never stored twice).
  - Weight on the left (``W @ act^T``, ``transpose_y=True``, rank-2 activation):
    the result is ``linear(act)`` transposed, so the match must continue through
    an optional ``reshape`` that keeps the leading ``N`` (it splits the row axis)
    and a ``transpose`` moving that axis last, keeping the others in order.

* A ``reshape`` feeding the activation is bypassed when its input has rank <= 3
  and the same last dimension ``K``: such a reshape only regroups whole rows, and
  ``linear`` treats every leading axis as a row axis, so it produces the same
  rows in the same (row-major) order.
* A ``reshape`` following the (activation-on-the-left) ``matmul`` is absorbed
  when it keeps the last dimension ``N`` (it again only regroups rows).
* A constant ``add`` after that is folded into ``linear``'s bias when the
  constant varies along the last axis only (every other dimension is 1) and does
  not broadcast the sum to a larger shape. Adding a per-column bias commutes with
  a row-regrouping reshape, which is what makes the fold valid across it.
* If the ``linear`` output does not have the shape of the value it replaces, a
  ``reshape`` (always a row regrouping) is emitted after it.
* Every intermediate value has the next op of the chain as its only consumer and
  is not a block output.

Activations of rank > 3 that no reshape flattens are left as ``matmul``
(``linear`` cannot take them).
"""

import numpy as np
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.passes.pass_registry import register_pass
from coremltools.converters.mil.mil.types.symbolic import any_symbolic, is_symbolic

from .pattern_utils import RewritePass, const_int_list, dims_equal, shapes_equal, sole_consumer

# `linear` takes `x` of rank 1 to 3.
_MAX_LINEAR_RANK = 3
_FLOAT_TYPES = (types.fp16, types.fp32)


def _is_constant_matrix(var) -> bool:
    return var.val is not None and var.rank == 2 and not any(is_symbolic(dim) for dim in var.shape)


def _sole_reader(var) -> bool:
    """Whether ``var`` is read by exactly one op and is not a block output."""
    if len({id(op) for op in var.child_ops}) != 1:
        return False
    return var.op is None or var not in var.op.enclosing_block.outputs


def _operands(matmul_op):
    """Split a dense ``matmul`` into ``(activation, weight, weight_on_left)``.

    ``weight`` has the ``(N, K)`` layout ``linear`` wants: the operand var itself
    when it already has it, a transposed numpy copy otherwise. Returns ``None``
    when the ``matmul`` is not a dense layer this pass handles.
    """
    if bool(matmul_op.transpose_x.val):
        return None
    x, y = matmul_op.x, matmul_op.y
    if x.dtype not in _FLOAT_TYPES or x.dtype != y.dtype:
        return None
    transpose_y = bool(matmul_op.transpose_y.val)

    if x.val is None and _is_constant_matrix(y):
        if transpose_y:
            return x, y, False
        # A transposed copy of a weight that is also read elsewhere would store it twice.
        if not _sole_reader(y):
            return None
        return x, np.ascontiguousarray(np.asarray(y.val).T), False

    if y.val is None and _is_constant_matrix(x) and transpose_y and y.rank == 2:
        return y, x, True

    return None


def _row_preserving_reshape_input(var, last_dim, block):
    """The input of the ``reshape`` producing ``var``, if bypassing it is exact.

    That is the case when the reshape keeps the (static) last dimension: it then
    only regroups whole rows, which ``linear`` does not care about.
    """
    op = var.op
    if op is None or op.op_type != "reshape" or op.enclosing_block is not block:
        return None
    src = op.x
    if src.val is not None or src.rank is None or not 1 <= src.rank <= _MAX_LINEAR_RANK:
        return None
    if not dims_equal(src.shape[-1], last_dim):
        return None
    return src


def _bias_vector(val, n_out, rank):
    """``val`` as a length-``n_out`` bias vector, or ``None``.

    Only constants varying along the last axis alone qualify, with no more
    dimensions than the value they are added to.
    """
    val = np.asarray(val)
    if val.ndim > rank:
        return None
    if val.ndim > 0 and (any(dim != 1 for dim in val.shape[:-1]) or val.shape[-1] not in (1, n_out)):
        return None
    return np.broadcast_to(val.reshape(-1), (n_out,)).copy()


def _in_block(op, op_type, block) -> bool:
    return op is not None and op.op_type == op_type and op.enclosing_block is block


def _rows_to_columns_chain(matmul_op, n_out, block):
    """For ``W @ act^T`` (shape ``(N, M)``): the ops that turn it into ``(rows..., N)``.

    Accepts an optional ``reshape`` keeping the leading ``N`` followed by a
    ``transpose`` moving axis 0 last. Returns the matched ops in program order,
    or ``None``.
    """
    current = matmul_op.outputs[0]
    chain = []
    consumer = sole_consumer(current)
    if _in_block(consumer, "reshape", block) and dims_equal(consumer.outputs[0].shape[0], n_out):
        chain.append(consumer)
        current = consumer.outputs[0]
        consumer = sole_consumer(current)
    if not _in_block(consumer, "transpose", block):
        return None
    rank = current.rank
    if const_int_list(consumer.perm) != list(range(1, rank)) + [0]:
        return None
    chain.append(consumer)
    return chain


def _match(matmul_op, block):
    """Match the dense chain rooted at ``matmul_op``.

    Returns ``(x, weight, bias, reshape_shape, tail_op, dead)``: the ``linear``
    input, its weight (var or array) and bias (array or ``None``), the shape to
    reshape the ``linear`` output to (or ``None``), the last op of the chain, and
    the ops the rewrite replaces in removal order.
    """
    operands = _operands(matmul_op)
    if operands is None:
        return None
    act, weight, weight_on_left = operands
    if act.rank is None or not 1 <= act.rank <= _MAX_LINEAR_RANK:
        return None
    n_out, n_in = weight.shape
    if not dims_equal(act.shape[-1], n_in):
        return None

    # -- forward: get to a (rows..., N) value -----------------------------------
    if weight_on_left:
        chain = _rows_to_columns_chain(matmul_op, n_out, block)
        if chain is None:
            return None
    else:
        # An optional reshape regrouping the rows.
        chain = []
        consumer = sole_consumer(matmul_op.outputs[0])
        if _in_block(consumer, "reshape", block) and dims_equal(consumer.outputs[0].shape[-1], n_out):
            chain.append(consumer)
    current = (chain[-1] if chain else matmul_op).outputs[0]

    # -- an optional per-column bias --------------------------------------------
    bias = None
    consumer = sole_consumer(current)
    if _in_block(consumer, "add", block):
        other = consumer.y if consumer.x is current else consumer.x
        if other is not current and other.val is not None and shapes_equal(consumer.outputs[0].shape, current.shape):
            bias = _bias_vector(other.val, n_out, current.rank)
            if bias is not None:
                chain.append(consumer)
                current = consumer.outputs[0]

    # -- backward: bypass a reshape that only flattened the leading axes -------
    candidates = []
    flat_src = _row_preserving_reshape_input(act, n_in, block)
    if flat_src is not None:
        candidates.append(flat_src)
    candidates.append(act)

    linear_x, reshape_shape = None, None
    for candidate in candidates:
        if shapes_equal(tuple(candidate.shape[:-1]) + (n_out,), current.shape):
            linear_x = candidate
            break
    if linear_x is None:
        # The rows are the same, only grouped differently: reshape the result.
        if current.shape is not None and not any_symbolic(current.shape):
            linear_x = candidates[0]
            reshape_shape = [int(dim) for dim in current.shape]
        elif not weight_on_left and chain and chain[0].op_type == "reshape":
            # Symbolic: `act` gives exactly the matmul's own output, and the
            # reshape after it can be re-emitted with its own shape operand.
            linear_x = act
            reshape_shape = chain[0].shape
        else:
            return None

    tail_op = chain[-1] if chain else matmul_op
    dead = list(reversed([matmul_op] + chain))
    return linear_x, weight, bias, reshape_shape, tail_op, dead


@register_pass(namespace="common")
class fuse_matmul_to_linear(RewritePass):
    """
    Lower ``matmul`` against a constant rank-2 weight (a dense layer) to ``linear``,
    absorbing the reshapes and transposes the converter wraps around it and a
    following per-column bias ``add``.

    Given (what ``op_dot_general`` emits for ``x @ W.T + b`` with ``x: (B, T, K)``):
        %1 = reshape(x=%x, shape=[B*T, K])
        %2 = matmul(x=%1, y=%W, transpose_x=False, transpose_y=True)
        %3 = reshape(x=%2, shape=[B, T, N])
        %4 = add(x=%3, y=<const (1, 1, N)>)

    Result:
        %4 = linear(x=%x, weight=%W, bias=<const (N,)>)

    See the module docstring for the exact conditions.
    """

    _REWRITES = "dense matmul(s)"

    def visit(self, op, block) -> bool:
        if op.op_type != "matmul":
            return False

        match = _match(op, block)
        if match is None:
            return False
        linear_x, weight, bias, reshape_shape, tail_op, dead = match

        out_name = tail_op.outputs[0].name
        kwargs = {"x": linear_x, "weight": weight, "before_op": tail_op}
        if bias is not None:
            kwargs["bias"] = bias.astype(types.nptype_from_builtin(linear_x.dtype))
        if reshape_shape is None:
            result = mb.linear(name=out_name, **kwargs)
        else:
            result = mb.linear(name=out_name + "_linear", **kwargs)
            result = mb.reshape(x=result, shape=reshape_shape, before_op=tail_op, name=out_name)

        block.replace_uses_of_var_after_op(anchor_op=tail_op, old_var=tail_op.outputs[0], new_var=result)
        block.remove_ops(dead)
        return True
