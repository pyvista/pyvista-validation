"""Array casting functions."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from typing import cast
from typing import overload

import numpy as np

from pyvista_validation._messages import _dtype_text

if TYPE_CHECKING:
    import numpy.typing as npt

    from pyvista_validation._typing import _AnyArrayLikeOrScalar
    from pyvista_validation._typing import _AnyDType
    from pyvista_validation._typing import _AnyNumeric
    from pyvista_validation._typing import _AnyScalar
    from pyvista_validation._typing import _ArrayLikeOrScalar
    from pyvista_validation._typing import _DTypeLike
    from pyvista_validation._typing import _EmptyList
    from pyvista_validation._typing import _Floating
    from pyvista_validation._typing import _Integer
    from pyvista_validation._typing import _NestedBool
    from pyvista_validation._typing import _NestedFloat
    from pyvista_validation._typing import _NestedInt
    from pyvista_validation._typing import _NestedStr
    from pyvista_validation._typing import _Scalar
    from pyvista_validation._typing import _ToAnyList
    from pyvista_validation._typing import _ToAnyTuple
    from pyvista_validation._typing import _ToList
    from pyvista_validation._typing import _ToListBool
    from pyvista_validation._typing import _ToListFloat
    from pyvista_validation._typing import _ToListInt
    from pyvista_validation._typing import _ToListStr
    from pyvista_validation._typing import _ToTuple
    from pyvista_validation._typing import _ToTupleBool
    from pyvista_validation._typing import _ToTupleFloat
    from pyvista_validation._typing import _ToTupleInt
    from pyvista_validation._typing import _ToTupleStr

if sys.version_info >= (3, 13):
    from typing import TypeVar
else:
    from typing_extensions import TypeVar

# For overload signatures that return the same dtype they are given; bare, it is any of them.
_ScalarT = TypeVar('_ScalarT', bound='_Scalar', default='_Scalar')
# The same for an input array, whose dtype may be an abstract NumPy family.
_AnyScalarInT = TypeVar('_AnyScalarInT', bound='_AnyNumeric', default='_Scalar')


# Overloads follow NumPy's dtype inference: NumPy inputs keep their dtype, Python bools, ints
# and floats become bool, int64 and float64. Empty lists come first so that they are typed
# as float64 rather than matching the bool sequence overload. Since bool subclasses int and
# np.float64 subclasses float, mypy flags those pairs as overlapping; NumPy tells them apart
# at runtime, so the overlap is ignored where it is reported.


# fmt: off
@overload
def _cast_to_list(arr: _EmptyList, /) -> _ToListFloat: ...  # type: ignore[overload-overlap]
@overload
def _cast_to_list(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool, /) -> _ToListBool: ...
@overload
def _cast_to_list(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt, /) -> _ToListInt: ...
@overload
def _cast_to_list(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat, /) -> _ToListFloat: ...
@overload
def _cast_to_list(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr, /) -> _ToListStr: ...
@overload
def _cast_to_list(arr: _ArrayLikeOrScalar, /) -> _ToList: ...
@overload
def _cast_to_list(arr: _AnyArrayLikeOrScalar, /) -> _ToAnyList: ...
# fmt: on
def _cast_to_list(arr: _AnyArrayLikeOrScalar, /) -> _ToAnyList:
    """Cast an array to a nested list.

    Parameters
    ----------
    arr : float | ArrayLikeFloat
        Array to cast.

    Returns
    -------
    list
        List or nested list array.

    """
    return _tolist(_cast_to_numpy(arr))


# fmt: off
@overload
def _cast_to_tuple(arr: _EmptyList, /) -> _ToTupleFloat: ...  # type: ignore[overload-overlap]
@overload
def _cast_to_tuple(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool, /) -> _ToTupleBool: ...
@overload
def _cast_to_tuple(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt, /) -> _ToTupleInt: ...
@overload
def _cast_to_tuple(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat, /) -> _ToTupleFloat: ...
@overload
def _cast_to_tuple(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr, /) -> _ToTupleStr: ...
@overload
def _cast_to_tuple(arr: _ArrayLikeOrScalar, /) -> _ToTuple: ...
@overload
def _cast_to_tuple(arr: _AnyArrayLikeOrScalar, /) -> _ToAnyTuple: ...
# fmt: on
def _cast_to_tuple(arr: _AnyArrayLikeOrScalar, /) -> _ToAnyTuple:
    """Cast an array to a nested tuple.

    Parameters
    ----------
    arr : float | ArrayLikeFloat
        Array to cast.

    Returns
    -------
    tuple
        Tuple or nested tuple array.

    """
    if type(arr) is not np.ndarray or arr.dtype.kind == 'O':
        return cast('_ToAnyTuple', _to_tuple(_cast_to_list(arr)))
    # The lists of a 1-D or 2-D array hold no deeper list
    if arr.ndim == 1:
        return cast('_ToAnyTuple', tuple(cast('list[object]', _tolist(arr))))
    if arr.ndim == 2:
        return cast('_ToAnyTuple', tuple(map(tuple, cast('list[list[object]]', _tolist(arr)))))
    return cast('_ToAnyTuple', _to_tuple(_tolist(arr)))


# fmt: off
@overload
def _cast_to_numpy(arr: npt.NDArray[_AnyScalarInT] | _AnyScalarInT, /, *, as_any: bool = ..., dtype: None = None, copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[_AnyScalarInT]: ...  # type: ignore[overload-overlap]
@overload
def _cast_to_numpy(arr: _EmptyList, /, *, as_any: bool = ..., dtype: None = None, copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[np.float64]: ...  # type: ignore[overload-overlap]
@overload
def _cast_to_numpy(arr: bool | _NestedBool, /, *, as_any: bool = ..., dtype: None = None, copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def _cast_to_numpy(arr: int | _NestedInt, /, *, as_any: bool = ..., dtype: None = None, copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[np.int64]: ...
@overload
def _cast_to_numpy(arr: float | _NestedFloat, /, *, as_any: bool = ..., dtype: None = None, copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[np.float64]: ...
@overload
def _cast_to_numpy(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr, /, *, as_any: bool = ..., dtype: None = None, copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[np.str_]: ...
@overload
def _cast_to_numpy(arr: _ArrayLikeOrScalar, /, *, as_any: bool = ..., dtype: type[_ScalarT], copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[_ScalarT]: ...  # type: ignore[overload-overlap]
@overload
def _cast_to_numpy(arr: _ArrayLikeOrScalar, /, *, as_any: bool = ..., dtype: type[bool], copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def _cast_to_numpy(arr: _ArrayLikeOrScalar, /, *, as_any: bool = ..., dtype: type[int], copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[np.int64]: ...
@overload
def _cast_to_numpy(arr: _ArrayLikeOrScalar, /, *, as_any: bool = ..., dtype: type[float], copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[np.float64]: ...
@overload
def _cast_to_numpy(arr: _ArrayLikeOrScalar, /, *, as_any: bool = ..., dtype: _DTypeLike | None = None, copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[_Scalar]: ...
@overload
def _cast_to_numpy(arr: _AnyArrayLikeOrScalar, /, *, as_any: bool = ..., dtype: _DTypeLike | None = None, copy: bool = ..., must_be_real: bool = ..., name: str | None = ...) -> npt.NDArray[_AnyScalar]: ...
# fmt: on
def _cast_to_numpy(
    arr: _AnyArrayLikeOrScalar,
    /,
    *,
    as_any: bool = True,
    dtype: _DTypeLike | None = None,
    copy: bool = False,
    must_be_real: bool = False,
    name: str | None = None,
) -> npt.NDArray[_AnyDType]:
    """Cast array to a NumPy ``ndarray``.

    Object arrays are not allowed but the ``dtype`` is otherwise unchecked by default.
    String arrays and complex numbers are therefore allowed.

    .. warning::

        Arrays intended for use with vtk should set ``must_be_real=True``
        since ``numpy_to_vtk`` uses the array values directly without
        checking for complex arrays.

    Parameters
    ----------
    arr : float | ArrayLikeFloat
        Array to cast.

    as_any : bool, default: True
        Allow subclasses of ``np.ndarray`` to pass through. Otherwise, a
        subclass is returned as a base ``np.ndarray`` view of the same data.

    dtype : DTypeLike, optional
        The data-type of the returned array.

    copy : bool, default: False
        If ``True``, the returned array shares no memory with the input. A new
        array is always made from a sequence, and one may also be made to satisfy
        ``dtype``.

    must_be_real : bool, default: True
        Raise a ``TypeError`` if the array does not have real numbers, that is
        its data type is not integer or floating. Boolean and text arrays are
        not real.

    name : str, optional
        Variable name to use in the error messages if any are raised.

    Raises
    ------
    ValueError
        If input cannot be cast as a NumPy ``ndarray``.
    TypeError
        If an object array is created or if the data is not real numbers
        and ``must_be_real`` is ``True``.

    Returns
    -------
    np.ndarray
        NumPy ``ndarray``.

    """
    try:
        out = _asarray(arr, dtype=dtype, as_any=as_any)
        if copy:
            if isinstance(arr, np.ndarray):
                # A base-class view of a subclass still shares its memory
                if np.may_share_memory(out, arr):
                    out = out.copy()
            elif type(arr) not in _NEW_ARRAY_TYPES and (
                not isinstance(arr, np.generic) or isinstance(arr, np.void)
            ):
                # A structured scalar is a view of the array it comes from
                out = out.copy()
    except ValueError as e:
        ragged = ' Its items have different shapes.' if 'inhomogeneous' in str(e) else ''
        msg = f'{name or "Input"} cannot be cast as {np.ndarray}.{ragged}'
        raise ValueError(msg) from e
    if _is_huge_int(arr) and out.dtype.kind == 'O':
        as_float = _float_array(cast('int', arr))
        out = out if as_float is None else as_float
    if must_be_real and out.dtype.kind not in 'iuf':
        msg = f'{name or "Array"} must have real numbers. Got dtype {_dtype_text(out.dtype)} instead.'
        raise TypeError(msg)
    if out.dtype.kind == 'O':
        raise _object_array_error(arr, name)
    return out


# The types NumPy always makes a new array from, so one never shares memory with its input.
_NEW_ARRAY_TYPES = frozenset({list, tuple, range, bool, int, float, complex, str, bytes})


def _object_array_error(arr: object, name: str | None = None, /) -> TypeError:
    """Return the error for input that only an object array holds."""
    shown = arr.decode(errors='replace') if isinstance(arr, bytes) else arr
    casting = f'casting {name}' if name else 'casting'
    return TypeError(
        f'Object arrays are not supported. Got {shown} when {casting} to a NumPy array.'
    )


def _is_huge_int(obj: object, /) -> bool:
    """Return whether an object is a Python ``int`` that no 64-bit integer holds."""
    return type(obj) is int and not -(2**63) <= obj < 2**64


def _float_array(number: int, /) -> npt.NDArray[np.float64] | None:
    """Return an integer as a ``float64`` array, or None if it is beyond ``float64``."""
    try:
        return np.asarray(float(number), dtype=np.float64)
    except OverflowError:
        return None


def _asarray(
    arr: _AnyArrayLikeOrScalar, /, *, dtype: _DTypeLike | None, as_any: bool
) -> npt.NDArray[_AnyScalar]:
    """Call NumPy's array constructors, whose dynamic return types stop here."""
    return cast(
        'npt.NDArray[_AnyScalar]',
        np.asanyarray(arr, dtype=dtype) if as_any else np.asarray(arr, dtype=dtype),
    )


def _tolist(array: npt.NDArray[np.generic[object]], /) -> _ToAnyList:
    """Convert an array to nested lists, typing what NumPy leaves as ``Any``."""
    return cast('_ToAnyList', array.tolist())


def _to_tuple(obj: object, /) -> object:
    """Recursively convert nested lists to nested tuples."""
    return tuple(_to_tuple(item) for item in obj) if isinstance(obj, list) else obj
