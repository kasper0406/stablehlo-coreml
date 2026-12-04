"""MIL pass: collapse the two-pass LayerNorm chain onto the ``layer_norm`` op.

``equinox.nn.LayerNorm`` (and ``flax`` with ``use_fast_variance=False``) compute
the variance as the mean of the squared deviations, which the converter --
helped by ``fuse_reduce_keep_dims`` and coremltools' ``fuse_reduce_mean`` --
lowers to::

    %m1  = reduce_mean(x=%x, axes=A, keep_dims=True)
    %d1  = sub(x=%x, y=%m1)
    %sq  = mul(x=%d1, y=%d1)
    %var = reduce_mean(x=%sq, axes=A, keep_dims=True)
    %var = maximum(x=0, y=%var)              # equinox clamps the variance
    %ve  = add(x=%var, y=eps)
    %inv = rsqrt(x=%ve)
    %m2  = reduce_mean(x=%x, axes=A, keep_dims=True)    # jnp.var recomputes the
    %d2  = sub(x=%x, y=%m2)                             # mean: %d2 may be %d1
    %n   = mul(x=%d2, y=%inv)
    %g   = mul(x=<const gamma>, y=%n)        # optional
    %out = add(x=%g, y=<const beta>)         # optional

which is ``layer_norm(x, axes=A, gamma, beta, epsilon=eps)``. coremltools'
``fuse_layernorm_or_instancenorm`` never sees it: it runs before
``fuse_reduce_mean`` creates the ``reduce_mean``s, and its patterns expect a
``square`` (not ``mul(d, d)``), no ``maximum`` and a single mean.

Exactness of the rewrite:

* ``layer_norm`` is defined as ``gamma * (x - E[x]) / sqrt(Var[x] + eps) + beta``
  with the biased variance ``Var[x] = E[(x - E[x])^2]`` -- exactly the two-pass
  form above. The one-pass form ``E[x^2] - E[x]^2`` (flax's default
  ``use_fast_variance=True``) is *not* matched.
* ``maximum(0, var)`` is dropped. It guards the one-pass form against negative
  round-off; a mean of squares is never negative, so it is the identity here.
* ``rsqrt``'s own ``epsilon`` is folded into the ``add``'s, like ``fuse_rmsnorm``
  does.
* All three reductions must be over the same axes of one and the same ``x``,
  with static sizes on those axes. The axes need not be the trailing ones:
  ``layer_norm`` takes any axes, and the converter regularly produces leading
  ones -- ``reduce_transposes`` moves the transposes of a channels-first norm
  (``(C, T, F)`` normalized over ``C``) out of the way, leaving ``axes=[0]``.
* ``gamma``/``beta`` must be constants that only vary along the normalized axes
  and do not broadcast the result to a larger shape. A scale applied to the
  ``rsqrt`` result before the normalize ``mul`` (flax's spelling) folds in too.
* Every intermediate value is consumed only inside the chain and is not a block
  output. ``x`` itself may have other readers (a residual path); the rewrite does
  not remove the op producing it.

The fused op always carries explicit ``gamma``/``beta`` (ones/zeros when the
chain has none). That is not needed for the semantics, but Core ML's runtime
(macOS 27, CPU and GPU) miscomputes a ``layer_norm`` *without* them when it is
followed by a constant ``mul`` and an ``add`` -- the shape of a pre-norm block
with a layer scale -- returning inf/NaN, while the same graph with
ones/zeros given is correct.

The pass runs before ``fuse_rmsnorm``: the tail of a layer norm,
``d * rsqrt(mean(d * d) + eps)``, is an RMSNorm of the centered ``d``, and that
pass would otherwise take it apart into ``sub`` + ``l2_norm`` on the shapes it
supports.
"""

import numpy as np
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.passes.pass_registry import register_pass
from coremltools.converters.mil.mil.types.symbolic import is_symbolic

from .pattern_utils import RewritePass, shapes_equal, sole_consumer, uniform_const_operand, uniform_scalar_value

_FLOAT_TYPES = (types.fp16, types.fp32)


def _op_in_block(var, op_type, block):
    """``var``'s producing op if it is an ``op_type`` op of ``block``, else ``None``."""
    op = getattr(var, "op", None)
    if op is None or op.op_type != op_type or op.enclosing_block is not block:
        return None
    return op


def _keep_dims_mean_axes(op):
    """The sorted non-negative axes of a ``keep_dims=True`` ``reduce_mean``, or ``None``."""
    if op.keep_dims is None or op.keep_dims.val is not True:
        return None
    if op.axes is None or op.axes.val is None or op.x.rank is None:
        return None
    rank = op.x.rank
    axes = sorted({int(axis) % rank for axis in np.asarray(op.axes.val).reshape(-1)})
    return axes


def _centered(var, axes, block):
    """Match ``var = sub(x, reduce_mean(x, axes, keep_dims=True))``.

    Returns ``(x, sub_op, mean_op)`` or ``None``.
    """
    sub_op = _op_in_block(var, "sub", block)
    if sub_op is None:
        return None
    mean_op = _op_in_block(sub_op.y, "reduce_mean", block)
    if mean_op is None or mean_op.x is not sub_op.x or _keep_dims_mean_axes(mean_op) != axes:
        return None
    return sub_op.x, sub_op, mean_op


def _squared(var, block):
    """The ``d`` of ``var = mul(d, d)`` or ``var = square(d)``, with its op; else ``None``."""
    op = getattr(var, "op", None)
    if op is None or op.enclosing_block is not block:
        return None
    if op.op_type == "mul" and op.x is op.y:
        return op.x, op
    if op.op_type == "square":
        return op.x, op
    return None


def _per_axis(val, x_shape, axes):
    """``val`` as an array of shape ``x_shape[axes]``, or ``None``.

    The constant may carry size-1 (or constant-along) dimensions elsewhere, but
    must not vary along any axis that is not normalized.
    """
    rank = len(x_shape)
    val = np.asarray(val)
    if val.ndim > rank:
        return None
    val = val.reshape((1,) * (rank - val.ndim) + val.shape)
    for axis in range(rank):
        if axis in axes:
            if val.shape[axis] not in (1, int(x_shape[axis])):
                return None
        elif val.shape[axis] != 1:
            first = np.take(val, [0], axis=axis)
            if not np.array_equal(val, np.broadcast_to(first, val.shape)):
                return None
            val = first
    target = [int(x_shape[axis]) for axis in axes]
    full = [int(x_shape[axis]) if axis in axes else 1 for axis in range(rank)]
    return np.ascontiguousarray(np.broadcast_to(val, full).reshape(target))


def _const_mul_operand(op, var):
    """For ``op = mul(var, c)`` / ``mul(c, var)`` with a constant ``c``, return ``c``'s value."""
    if op.op_type != "mul":
        return None
    other = op.y if op.x is var else op.x
    if other is var or other.val is None:
        return None
    return other.val


def _match(rsqrt_op, block):
    """Match the LayerNorm chain around ``rsqrt_op``.

    Returns ``(x, axes, eps, gamma, beta, tail_op, ops)`` -- ``gamma``/``beta`` as
    arrays of shape ``x.shape[axes]`` or ``None``, and ``ops`` every op the
    rewrite replaces -- or ``None``.
    """
    eps = uniform_scalar_value(rsqrt_op.inputs.get("epsilon")) or 0.0

    # -- variance: rsqrt(add(maximum(0, reduce_mean(d * d)), eps)) ------------
    add_op = _op_in_block(rsqrt_op.x, "add", block)
    if add_op is None:
        return None
    shifted = uniform_const_operand(add_op)
    if shifted is None:
        return None
    eps_add, variance = shifted
    eps += eps_add
    ops = [rsqrt_op, add_op]

    clamp_op = _op_in_block(variance, "maximum", block)
    if clamp_op is not None:
        clamped = uniform_const_operand(clamp_op)
        if clamped is None or clamped[0] != 0.0:
            return None
        variance = clamped[1]
        ops.append(clamp_op)

    var_op = _op_in_block(variance, "reduce_mean", block)
    if var_op is None:
        return None
    axes = _keep_dims_mean_axes(var_op)
    if not axes:
        return None
    ops.append(var_op)

    squared = _squared(var_op.x, block)
    if squared is None:
        return None
    centered_v, square_op = squared
    ops.append(square_op)

    centered = _centered(centered_v, axes, block)
    if centered is None:
        return None
    x, sub_v, mean_v = centered
    ops += [sub_v, mean_v]

    if x.dtype not in _FLOAT_TYPES or x.dtype != rsqrt_op.outputs[0].dtype or x.rank is None:
        return None
    if any(is_symbolic(x.shape[axis]) for axis in axes):
        return None

    # -- normalize: (x - mean) * [scale *] rsqrt -------------------------------
    gamma = None
    stat = rsqrt_op.outputs[0]
    consumer = sole_consumer(stat)
    if consumer is None or consumer.enclosing_block is not block or consumer.op_type != "mul":
        return None
    other = consumer.y if consumer.x is stat else consumer.x
    if other.val is not None:
        # A scale folded onto the rsqrt result before the normalize mul (flax).
        gamma = _per_axis(other.val, x.shape, axes)
        if gamma is None:
            return None
        ops.append(consumer)
        stat = consumer.outputs[0]
        consumer = sole_consumer(stat)
        if consumer is None or consumer.enclosing_block is not block or consumer.op_type != "mul":
            return None
        other = consumer.y if consumer.x is stat else consumer.x
    norm_mul = consumer
    if other is stat:
        return None
    if other is not centered_v:
        centered_o = _centered(other, axes, block)
        if centered_o is None or centered_o[0] is not x:
            return None
        ops += [centered_o[1], centered_o[2]]
    if not shapes_equal(norm_mul.outputs[0].shape, x.shape):
        return None
    ops.append(norm_mul)

    # -- optional trailing scale and shift --------------------------------------
    tail_op = norm_mul
    consumer = sole_consumer(tail_op.outputs[0])
    if consumer is not None and consumer.enclosing_block is block:
        val = _const_mul_operand(consumer, tail_op.outputs[0])
        if val is not None and shapes_equal(consumer.outputs[0].shape, x.shape):
            scale = _per_axis(val, x.shape, axes)
            if scale is not None:
                gamma = scale if gamma is None else gamma.astype(np.float64) * scale
                tail_op = consumer
                ops.append(consumer)

    beta = None
    consumer = sole_consumer(tail_op.outputs[0])
    if consumer is not None and consumer.enclosing_block is block and consumer.op_type == "add":
        other = consumer.y if consumer.x is tail_op.outputs[0] else consumer.x
        if other is not tail_op.outputs[0] and other.val is not None and shapes_equal(consumer.outputs[0].shape, x.shape):
            beta = _per_axis(other.val, x.shape, axes)
            if beta is not None:
                tail_op = consumer
                ops.append(consumer)

    # -- nothing but the tail may be read outside the chain ---------------------
    # (Both `sub`s may share one mean; keep every op once.)
    ops = list({id(op): op for op in ops}.values())
    matched = {id(op) for op in ops}
    for op in ops:
        if op is tail_op:
            continue
        for out in op.outputs:
            if out in block.outputs:
                return None
            if any(id(child) not in matched for child in out.child_ops):
                return None

    return x, axes, eps, gamma, beta, tail_op, ops


@register_pass(namespace="common")
class fuse_layernorm(RewritePass):
    """
    Fuse the two-pass LayerNorm elementwise chain into ``layer_norm``.

    Given (equinox's spelling, after ``fuse_reduce_mean``):
        %1 = reduce_mean(x=%x, axes=[-1], keep_dims=True)
        %2 = sub(x=%x, y=%1)
        %3 = mul(x=%2, y=%2)
        %4 = reduce_mean(x=%3, axes=[-1], keep_dims=True)
        %5 = maximum(x=0.0, y=%4)                # optional
        %6 = add(x=%5, y=1e-5)
        %7 = rsqrt(x=%6)
        %8 = mul(x=%2, y=%7)                     # %2 may be a second sub(x, mean(x))
        %9 = mul(x=<const gamma>, y=%8)          # optional
        %10 = add(x=%9, y=<const beta>)          # optional

    Result:
        %10 = layer_norm(x=%x, axes=[-1], gamma=gamma, beta=beta, epsilon=1e-5 + rsqrt eps)

    See the module docstring for the exact conditions.
    """

    _REWRITES = "LayerNorm chain(s)"

    def visit(self, op, block) -> bool:
        if op.op_type != "rsqrt":
            return False

        match = _match(op, block)
        if match is None:
            return False
        x, axes, eps, gamma, beta, tail_op, ops = match

        np_dtype = types.nptype_from_builtin(x.dtype)
        # Always explicit (see the module docstring): Core ML miscomputes some
        # graphs around a `layer_norm` that has no gamma/beta.
        shape = [int(x.shape[axis]) for axis in axes]
        kwargs = {
            "gamma": (np.ones(shape) if gamma is None else gamma).astype(np_dtype),
            "beta": (np.zeros(shape) if beta is None else beta).astype(np_dtype),
        }

        normalized = mb.layer_norm(
            x=x,
            axes=axes,
            epsilon=np_dtype(eps),
            before_op=tail_op,
            name=tail_op.outputs[0].name,
            **kwargs,
        )
        block.replace_uses_of_var_after_op(anchor_op=tail_op, old_var=tail_op.outputs[0], new_var=normalized)

        # Reverse program order, so `remove_ops` never sees a live consumer.
        position = {id(op): index for index, op in enumerate(block.operations)}
        block.remove_ops(sorted(ops, key=lambda op: position[id(op)], reverse=True))
        return True
