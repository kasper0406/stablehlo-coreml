import numpy as np
from coremltools.converters.mil.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.types.symbolic import is_symbolic

from .utils import dtype_str, get_mil_type


def _pad_constant_via_concat(x, pad, constant_val):
    """Constant-pad an integer or boolean tensor using ``fill`` + ``concat``.

    MIL's ``mb.pad`` only accepts fp16/fp32 inputs. Routing integers through
    fp32 loses precision for ``|x| > 2^24`` and gets downcast to fp16 under
    CoreML's default ``add_fp16_cast`` pass (corrupting integers ``> 2048``
    and overflowing ``> 65504``). Using ``fill`` + ``concat`` stays exact in
    ``int32`` / ``bool``, supports boolean tensors, and handles symbolic shapes
    and runtime ``constant_val``.
    """
    mil_type = get_mil_type(x)
    is_bool = types.is_bool(mil_type)
    needs_int32_cast = types.is_int(mil_type) and mil_type != types.int32
    work_dtype = types.int32 if needs_int32_cast else mil_type
    work_np_dtype = types.nptype_from_builtin(work_dtype)

    result = mb.cast(x=x, dtype="int32") if needs_int32_cast else x
    if constant_val is None:
        fill_val = work_np_dtype(0)
    else:
        fill_val = mb.cast(x=constant_val, dtype="int32") if needs_int32_cast else constant_val
        if hasattr(fill_val, "shape") and len(fill_val.shape) > 0:
            fill_val = mb.squeeze(x=fill_val)

    pad_arr = np.asarray(pad, dtype=np.int32).reshape(-1)
    rank = len(result.shape)

    def _make_slab(slab_shape):
        const_scalar = getattr(fill_val, "val", None)
        if const_scalar is not None:
            return mb.fill(shape=slab_shape, value=work_np_dtype(np.asarray(const_scalar).reshape(-1)[0]))
        if isinstance(fill_val, (np.generic, int, bool)):
            return mb.fill(shape=slab_shape, value=work_np_dtype(fill_val))
        # Runtime `constant_val`: `mb.fill` requires a compile-time scalar.
        # Use `tile` for static slab shapes (1 op, and avoids `add_int16_cast`
        # narrowing `int32` arithmetic under CoreML's default pipeline); fall
        # back to `fill(0) + val` when `slab_shape` is dynamic.
        if isinstance(slab_shape, np.ndarray):
            reshaped = mb.reshape(x=fill_val, shape=[1] * rank)
            return mb.tile(x=reshaped, reps=slab_shape)
        zeros = mb.fill(shape=slab_shape, value=work_np_dtype(0))
        return mb.logical_or(x=fill_val, y=zeros) if is_bool else mb.add(x=fill_val, y=zeros)

    for axis in range(rank):
        pad_low = int(pad_arr[2 * axis])
        pad_high = int(pad_arr[2 * axis + 1])
        if pad_low == 0 and pad_high == 0:
            continue

        cur_shape = result.shape
        other_sym_count = sum(1 for j, d in enumerate(cur_shape) if j != axis and is_symbolic(d))
        shape_var = mb.shape(x=result) if other_sym_count > 0 else None

        def _make_axis_slab(
            pad_size,
            _axis=axis,
            _cur_shape=cur_shape,
            _other_sym_count=other_sym_count,
            _shape_var=shape_var,
        ):
            if _other_sym_count == 0:
                dims = [int(d) if j != _axis else pad_size for j, d in enumerate(_cur_shape)]
                return _make_slab(np.array(dims, dtype=np.int32))
            parts = []
            if _axis > 0:
                parts.append(
                    mb.slice_by_size(
                        x=_shape_var,
                        begin=np.array([0], dtype=np.int32),
                        size=np.array([_axis], dtype=np.int32),
                    )
                )
            parts.append(np.array([pad_size], dtype=np.int32))
            if _axis + 1 < rank:
                parts.append(
                    mb.slice_by_size(
                        x=_shape_var,
                        begin=np.array([_axis + 1], dtype=np.int32),
                        size=np.array([rank - _axis - 1], dtype=np.int32),
                    )
                )
            slab_shape = parts[0] if len(parts) == 1 else mb.concat(values=parts, axis=0)
            slab = _make_slab(slab_shape)
            if _other_sym_count == 1:
                # Preserve static dimensions in MIL shape inference (mb.fill with a dynamic
                # shape tensor marks every output dimension symbolic).
                reshape_target = [
                    pad_size if j == _axis else (-1 if is_symbolic(d) else int(d))
                    for j, d in enumerate(_cur_shape)
                ]
                slab = mb.reshape(x=slab, shape=reshape_target)
            return slab

        pieces = []
        if pad_low > 0:
            pieces.append(_make_axis_slab(pad_low))
        pieces.append(result)
        if pad_high > 0:
            pieces.append(_make_axis_slab(pad_high))
        result = mb.concat(values=pieces, axis=axis)

    if needs_int32_cast:
        result = mb.cast(x=result, dtype=dtype_str(mil_type))
    return result


def pad_with_cast(x, pad, mode="constant", constant_val=None):
    """
    Helper function to handle padding for float, integer, and boolean tensors.
    mb.pad only supports fp16 and fp32 inputs; constant padding on integer and
    boolean tensors is lowered via fill + concat to preserve exact values and
    support bool.
    """
    mil_type = get_mil_type(x)
    is_non_float = types.is_int(mil_type) or types.is_bool(mil_type)
    if is_non_float and mode == "constant":
        return _pad_constant_via_concat(x, pad, constant_val)

    if is_non_float:
        x = mb.cast(x=x, dtype="fp32")
        if constant_val is not None:
            constant_val = mb.cast(x=constant_val, dtype="fp32")

    if constant_val is not None and len(constant_val.shape) > 0:
        constant_val = mb.squeeze(x=constant_val)

    padded = mb.pad(x=x, pad=pad, mode=mode, constant_val=constant_val)

    if is_non_float:
        padded = mb.cast(x=padded, dtype=dtype_str(mil_type))

    return padded
