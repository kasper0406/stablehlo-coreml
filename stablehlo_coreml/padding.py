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
    pad_arr = np.asarray(pad, dtype=np.int32).reshape(-1)
    rank = len(result.shape)

    # Extract a compile-time constant scalar when available. For a runtime
    # `constant_val`, avoid `mb.squeeze` because coremltools' `add_int16_cast`
    # narrows `squeeze` on `int32` to `int16` (overflowing values > 32767);
    # reshape directly to `[1] * rank` instead.
    const_val = None
    runtime_val = None
    if constant_val is None:
        const_val = work_np_dtype(0)
    else:
        fill_val = mb.cast(x=constant_val, dtype="int32") if needs_int32_cast else constant_val
        raw_const = getattr(fill_val, "val", None)
        if raw_const is not None:
            const_val = work_np_dtype(np.asarray(raw_const).reshape(-1)[0])
        elif isinstance(fill_val, (np.generic, int, bool)):
            const_val = work_np_dtype(fill_val)
        else:
            runtime_val = mb.reshape(x=fill_val, shape=[1] * rank) if rank > 0 else fill_val

    def _make_static_slab(dims):
        shape_arr = np.array(dims, dtype=np.int32)
        if const_val is not None:
            return mb.fill(shape=shape_arr, value=const_val)
        return mb.tile(x=runtime_val, reps=shape_arr)

    def _make_dynamic_fill_slab(axis, pad_size, cur_shape, shape_var):
        """Fallback slab using dynamic ``mb.fill`` when ``cur_shape[axis] == 0``."""
        parts = []
        if axis > 0:
            parts.append(
                mb.slice_by_size(
                    x=shape_var,
                    begin=np.array([0], dtype=np.int32),
                    size=np.array([axis], dtype=np.int32),
                )
            )
        parts.append(np.array([pad_size], dtype=np.int32))
        if axis + 1 < rank:
            parts.append(
                mb.slice_by_size(
                    x=shape_var,
                    begin=np.array([axis + 1], dtype=np.int32),
                    size=np.array([rank - axis - 1], dtype=np.int32),
                )
            )
        slab_shape = parts[0] if len(parts) == 1 else mb.concat(values=parts, axis=0)
        if const_val is not None:
            slab = mb.fill(shape=slab_shape, value=const_val)
        else:
            zeros = mb.fill(shape=slab_shape, value=work_np_dtype(0))
            slab = mb.logical_or(x=runtime_val, y=zeros) if is_bool else mb.add(x=runtime_val, y=zeros)
        other_sym_count = sum(1 for j, d in enumerate(cur_shape) if j != axis and is_symbolic(d))
        if other_sym_count == 1:
            reshape_target = [
                pad_size if j == axis else (-1 if is_symbolic(d) else int(d))
                for j, d in enumerate(cur_shape)
            ]
            slab = mb.reshape(x=slab, shape=reshape_target)
        return slab

    def _make_unit_slab_from_tensor(tensor, axis):
        """Derive a width-1 slab along ``axis`` directly from ``tensor``.

        Avoids ``mb.shape`` + dynamic ``mb.fill(shape=...)``, whose data-dependent
        output shape fails E5RT execution planning on macOS runners when
        concatenated with a statically range-bounded tensor. Slicing a single
        element along ``axis`` keeps every symbolic dimension tied to ``tensor``'s
        RangeDim bounds.
        """
        begin = np.zeros(rank, dtype=np.int32)
        end = np.array([1 if j == axis else 0 for j in range(rank)], dtype=np.int32)
        end_mask = np.array([j != axis for j in range(rank)], dtype=bool)
        unit_slice = mb.slice_by_index(x=tensor, begin=begin, end=end, end_mask=end_mask)
        if is_bool:
            if const_val is not None:
                if bool(const_val):
                    return mb.logical_or(x=unit_slice, y=np.bool_(True))
                return mb.logical_and(x=unit_slice, y=np.bool_(False))
            return mb.logical_or(
                x=mb.logical_and(x=unit_slice, y=np.bool_(False)),
                y=runtime_val,
            )
        zeros = mb.mul(x=unit_slice, y=np.int32(0))
        if const_val is not None:
            if int(const_val) == 0:
                return zeros
            return mb.add(x=zeros, y=const_val)
        return mb.add(x=zeros, y=runtime_val)

    for axis in range(rank):
        pad_low = int(pad_arr[2 * axis])
        pad_high = int(pad_arr[2 * axis + 1])
        if pad_low == 0 and pad_high == 0:
            continue

        cur_shape = result.shape
        has_other_sym = any(is_symbolic(d) for j, d in enumerate(cur_shape) if j != axis)

        if not has_other_sym:
            def _make_slab(pad_size, _axis=axis, _cur_shape=cur_shape):
                dims = [int(d) if j != _axis else pad_size for j, d in enumerate(_cur_shape)]
                return _make_static_slab(dims)
        elif is_symbolic(cur_shape[axis]) or int(cur_shape[axis]) > 0:
            unit_slab = _make_unit_slab_from_tensor(result, axis)
            slab_cache = {1: unit_slab}

            def _make_slab(pad_size, _axis=axis, _unit=unit_slab, _cache=slab_cache):
                if pad_size not in _cache:
                    reps = np.array([pad_size if j == _axis else 1 for j in range(rank)], dtype=np.int32)
                    _cache[pad_size] = mb.tile(x=_unit, reps=reps)
                return _cache[pad_size]
        else:
            shape_var = mb.shape(x=result)

            def _make_slab(pad_size, _axis=axis, _cur_shape=cur_shape, _shape_var=shape_var):
                return _make_dynamic_fill_slab(_axis, pad_size, _cur_shape, _shape_var)

        pieces = []
        if pad_low > 0:
            pieces.append(_make_slab(pad_low))
        pieces.append(result)
        if pad_high > 0:
            pieces.append(_make_slab(pad_high))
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
