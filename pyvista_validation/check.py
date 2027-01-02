"""Functions that check the type and/or value of inputs.

A ``check`` function typically:

* Performs a simple validation on a single input variable.
* Raises an error if the check fails due to invalid input.
* Does not modify its input, and returns it unchanged, typed as what the check
  established, so a check can be used inline.

"""

from __future__ import annotations

from collections.abc import Container
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from collections.abc import Sized
import math
import numbers
import operator
import reprlib
import sys
from types import UnionType
from typing import TYPE_CHECKING
from typing import Union
from typing import cast
from typing import get_args
from typing import get_origin
from typing import overload

import numpy as np

from pyvista_validation._accelerate import accelerate
from pyvista_validation._cast_array import _cast_to_numpy
from pyvista_validation._cast_array import _is_huge_int
from pyvista_validation._conflicts import _conflict_message
from pyvista_validation._conflicts import _is_one_size
from pyvista_validation._conflicts import _Options
from pyvista_validation._messages import _bound_text
from pyvista_validation._messages import _count_text
from pyvista_validation._messages import _dtype_text
from pyvista_validation._messages import _first_failure
from pyvista_validation._messages import _got_first
from pyvista_validation._messages import _item_at
from pyvista_validation._messages import _one_of
from pyvista_validation._messages import _shape_text
from pyvista_validation._messages import _value_text

if sys.version_info >= (3, 13):
    from typing import TypeVar
else:
    # Type variable defaults (PEP 696) reached the standard library in 3.13.
    from typing_extensions import TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal
    from typing import Never
    from typing import TypeAlias

    import numpy.typing as npt
    from typing_extensions import TypeIs

    from pyvista_validation._typing import VectorLikeFloat
    from pyvista_validation._typing import VectorLikeInt
    from pyvista_validation._typing import _AnyArrayLikeOrScalar
    from pyvista_validation._typing import _AnyDType
    from pyvista_validation._typing import _AnyNonArrayLikeOrScalar
    from pyvista_validation._typing import _AnyScalarT
    from pyvista_validation._typing import _Array0D
    from pyvista_validation._typing import _Array1D
    from pyvista_validation._typing import _Array2D
    from pyvista_validation._typing import _Array3D
    from pyvista_validation._typing import _ArrayLikeOrScalar
    from pyvista_validation._typing import _DTypeLike
    from pyvista_validation._typing import _Floating
    from pyvista_validation._typing import _Integer
    from pyvista_validation._typing import _NestedBool
    from pyvista_validation._typing import _NestedStr
    from pyvista_validation._typing import _Real
    from pyvista_validation._typing import _Scalar
    from pyvista_validation._typing import _Text

    # The sides of a comparison with a bound, and its result
    _Reals: TypeAlias = npt.NDArray[np.floating | np.integer | np.bool_]
    _Compared: TypeAlias = float | _Reals
    _Within: TypeAlias = bool | np.bool_ | npt.NDArray[np.bool_]


_Shape = tuple[()] | tuple[int, ...]
_ShapeLike = int | _Shape
# What isinstance() accepts, plus the union objects the type-based checks unpack.
_ClassInfo = type[object] | tuple[type[object], ...] | UnionType

# Every check returns its input unchanged; these carry the input's static type through.
_ArrayT = TypeVar('_ArrayT', bound='_ArrayLikeOrScalar', default='_ArrayLikeOrScalar')
# For the checks that do not depend on the values being numbers.
_AnyArrayT = TypeVar('_AnyArrayT', bound='_AnyArrayLikeOrScalar', default='_AnyArrayLikeOrScalar')
_NonArrayT = TypeVar(
    '_NonArrayT', bound='_AnyNonArrayLikeOrScalar', default='_AnyNonArrayLikeOrScalar'
)
_DTypeOrArrayT = TypeVar(
    '_DTypeOrArrayT',
    bound='_DTypeLike | _AnyArrayLikeOrScalar',
    default='_DTypeLike | _AnyArrayLikeOrScalar',
)
_SizedT = TypeVar('_SizedT', bound='float | _Scalar | Sized', default='float | _Scalar | Sized')
_NumberT = TypeVar('_NumberT', bound='float | _Scalar', default='float | _Scalar')
_StrT = TypeVar('_StrT', bound=str, default=str)
_SequenceT = TypeVar('_SequenceT', bound=Sequence[object], default=Sequence[object])
_IterableT = TypeVar('_IterableT', bound=Iterable[object], default=Iterable[object])
_ItemT = TypeVar('_ItemT', default=object)
_ObjectT = TypeVar('_ObjectT', default=object)
# What a class-based check narrows an input of unknown type to.
_T = TypeVar('_T', default=object)
_T1 = TypeVar('_T1', default=object)
_T2 = TypeVar('_T2', default=object)
_T3 = TypeVar('_T3', default=object)


def check_subdtype(
    input_obj: _DTypeOrArrayT,
    /,
    base_dtype: _DTypeLike | tuple[_DTypeLike, ...] | list[_DTypeLike],
    *,
    name: str = 'Input',
) -> _DTypeOrArrayT:
    """Check if an input's data-type is a subtype of another data-type or data-types.

    Parameters
    ----------
    input_obj : float | ArrayLikeFloat | DTypeLike
        ``dtype`` object (or object coercible to one) or an array-like object.
        If array-like, the ``dtype`` of the array is used.

    base_dtype : DTypeLike | Sequence[DTypeLike]
        ``dtype``-like object or a sequence of ``dtype``-like objects. The ``input_obj``
        must be a subtype of this value. If a sequence, ``input_obj`` must be a
        subtype of at least one of the specified ``dtypes``.

    name : str, default: "Input"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    object
        The input, unchanged.

    Raises
    ------
    TypeError
        If ``input_obj`` is not a subtype of ``base_dtype``, or if either is not a dtype.

    See Also
    --------
    check_real
    check_number

    Examples
    --------
    Check if ``float`` is a subtype of ``np.floating``.

    >>> import numpy as np
    >>> from pyvista_validation import check_subdtype
    >>> check_subdtype(float, np.floating)
    <class 'float'>

    Check from multiple allowable ``dtypes``.

    >>> check_subdtype(int, [np.integer, np.floating])
    <class 'int'>

    Check an array's ``dtype``.

    >>> array = np.array([1, 2, 3], dtype='uint8')
    >>> check_subdtype(array, np.integer)
    array([1, 2, 3], dtype=uint8)

    """
    if input_obj is None:
        msg = f'{name} must be a dtype or an array. Got None instead.'  # type: ignore[unreachable]
        raise TypeError(msg)
    input_dtype = _dtype_of(input_obj, name)
    if not isinstance(base_dtype, (tuple, list)):
        base_dtype = [base_dtype]
    try:
        # NumPy reads None as float64
        if not any(base is None for base in base_dtype) and any(
            _issubdtype(input_dtype, base) for base in base_dtype
        ):
            return input_obj
    except TypeError:
        pass
    raise _base_dtype_error(base_dtype, 'base_dtype') or _subdtype_error(
        input_dtype, base_dtype, name
    )


def _base_dtype_error(
    base_dtype: _DTypeLike | tuple[_DTypeLike, ...] | list[_DTypeLike], name: str, /
) -> TypeError | None:
    """Return the error for a base dtype that is not one, or None if all are."""
    bases: Iterable[_DTypeLike | None] = (
        base_dtype if isinstance(base_dtype, (tuple, list)) else [base_dtype]
    )
    for base in bases:
        try:
            if base is not None:
                _issubdtype(float, base)
                continue
        except TypeError:
            pass
        got = reprlib.repr(base)
        return TypeError(f'{name} must be a dtype or a sequence of dtypes. Got {got} instead.')
    return None


def _subdtype_error(
    input_dtype: np.dtype[np.generic[object]],
    base_dtype: tuple[_DTypeLike, ...] | list[_DTypeLike],
    name: str,
    /,
) -> TypeError:
    """Return the error for a dtype that is a subtype of none of the base dtypes."""
    allowed = _one_of(map(str, base_dtype))
    got = _dtype_text(input_dtype)
    return TypeError(
        f'{name} must have a dtype that is a subtype of {allowed}. Got dtype {got} instead.'
    )


def _iterator_error(obj: object, name: str, /) -> TypeError:
    """Return the error for an iterator given where a container that can be re-iterated is required."""
    return TypeError(
        f'{name} must be a re-iterable container, not an iterator. Got {type(obj)} instead.'
    )


# fmt: off
@overload
def check_real(array: npt.NDArray[_Text | np.bool_] | _Text | np.bool_ | str | bool | _NestedStr | _NestedBool, /, *, name: str = ...) -> Never: ...
@overload
def check_real(array: _AnyArrayT, /, *, name: str = ...) -> _AnyArrayT: ...
# fmt: on
def check_real(array: _AnyArrayT, /, *, name: str = 'Array') -> _AnyArrayT:
    """Check if an array has real numbers (float or integer type).

    Notes
    -----
    -   Boolean, text, ``datetime64`` and ``timedelta64`` data types are not considered
        real and will raise an error.
    -   Arrays with ``infinity`` or ``NaN`` values are considered real and
        will not raise an error. Use :func:`check_finite` to check for
        finite values.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    TypeError
        If the array does not have real numbers.

    See Also
    --------
    check_integer
        Similar function for integer arrays.
    check_number
        Similar function for scalar values.
    check_finite
        Check for finite values.

    Examples
    --------
    Check if an array has real numbers.

    >>> from pyvista_validation import check_real
    >>> check_real([1, 2, 3])
    [1, 2, 3]

    """
    array_ = array if isinstance(array, np.ndarray) else _cast_to_numpy(array, name=name)
    if array_.dtype.kind in 'iuf':
        return array
    msg = f'{name} must have real numbers. Got dtype {_dtype_text(array_.dtype)} instead.'
    raise TypeError(msg)


def check_sorted(
    array: _AnyArrayT,
    /,
    *,
    ascending: bool = True,
    strict: bool = False,
    axis: int | None = -1,
    name: str = 'Array',
) -> _AnyArrayT:
    """Check if an array's values are sorted.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    ascending : bool, default: True
        If ``True``, check if the array's elements are in ascending order.
        If ``False``, check if the array's elements are in descending order.

    strict : bool, default: False
        If ``True``, the array's elements must be strictly increasing (if
        ``ascending=True``) or strictly decreasing (if ``ascending=False``).
        Effectively, this means the array must be sorted *and* its values
        must be unique.

    axis : int | None, default: -1
        Axis along which to check sorting. If ``None``, the array is flattened
        before checking. The default is ``-1``, which checks sorting along the
        last axis.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If the array is not sorted in ascending order.

    TypeError
        If the array does not have values that can be ordered.

    See Also
    --------
    check_range

    Examples
    --------
    Check if an array's values are sorted,

    >>> from pyvista_validation import check_sorted
    >>> check_sorted([1, 2, 3])
    [1, 2, 3]

    """
    array_: npt.NDArray[_AnyDType] = (
        array if isinstance(array, np.ndarray) else _cast_to_numpy(array, name=name)
    )
    ndim = array_.ndim
    if ndim == 0:
        # Scalars are always sorted
        return array

    if axis is None:
        # Emulate np.sort(), which flattens array when axis is None
        array_ = array_.ravel(order='A')
        ndim = 1
        axis = 0
    elif axis != -1:
        check_number(axis, name='Axis')
        check_integer(axis, name='Axis')
        axis = int(axis)
        try:
            check_range(axis, rng=[-ndim, ndim - 1], name='Axis')
        except ValueError:
            msg = f'Axis {axis} is out of bounds for ndim {ndim}.'
            raise ValueError(msg) from None

    # Compare a view of the array along the axis with a view offset by one element. NumPy
    # orders text arrays too, but its stubs type the comparison per dtype family.
    last = type(axis) is int and (axis == -1 or array_.ndim == 1)
    moved = cast('npt.NDArray[_Scalar]', array_ if last else np.moveaxis(array_, axis, -1))
    first_item = moved[..., :-1]
    second_item = moved[..., 1:]

    try:
        if ascending:
            in_order = first_item < second_item if strict else first_item <= second_item
        else:
            in_order = first_item > second_item if strict else first_item >= second_item
    except TypeError as error:
        raise _unsupported_error(array_, 'values that can be ordered', name) from error

    if not np.all(in_order):
        # Show the array's elements in error msg if array is small
        msg_body = f'with {array_.size} elements'
        order = 'ascending' if ascending else 'descending'
        strict_ = 'strict ' if strict else ''
        index = _first_failure(np.asanyarray(in_order))
        pair = () if index is None else (_item_at(first_item, index), _item_at(second_item, index))
        # NaN equals nothing
        has_nan = array_.dtype.kind == 'f' and any(value != value for value in pair)  # noqa: PLR0124
        msg_body = 'must not contain NaN to' if has_nan else f'{msg_body} must'
        shown = reprlib.repr(array_)
        got = f':\n    {shown}'
        if pair and '...' in shown:
            got = f' {_value_text(pair[0])} before {_value_text(pair[1])}.'
        msg = f'{name} {msg_body} be sorted in {strict_}{order} order. Got{got}'
        raise ValueError(msg)
    return array


# The array size from which testing for strict order costs little next to sorting.
_MIN_SIZE_TO_TEST_ORDER = 4096


def check_unique(
    array: _AnyArrayT, /, *, equal_nan: bool = True, name: str = 'Array'
) -> _AnyArrayT:
    """Check if an array's values are all different.

    Values are compared for exact equality over the whole array, whatever its
    shape.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    equal_nan : bool, default: True
        If ``True``, ``NaN`` values are equal to each other, so an array with
        several ``NaN`` values has duplicates. If ``False``, a ``NaN`` value is
        never a duplicate.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If any value occurs more than once in the array.

    TypeError
        If the array does not have values that can be ordered.

    See Also
    --------
    check_sorted

    Examples
    --------
    Check if an array's values are unique.

    >>> from pyvista_validation import check_unique
    >>> check_unique([3, 1, 2])
    [3, 1, 2]

    """
    array_: npt.NDArray[_AnyDType] = (
        array if isinstance(array, np.ndarray) else _cast_to_numpy(array, name=name)
    )
    # Strictly increasing numbers are all different and hold no NaN
    if (
        array_.size >= _MIN_SIZE_TO_TEST_ORDER
        and type(array_) is np.ndarray
        and array_.dtype.kind in 'iuf'
    ):
        flat = cast('npt.NDArray[_Real]', array_.reshape(-1))
        if (flat[1:] > flat[:-1]).all():
            return array
    try:
        ordered = np.sort(array_, axis=None)
    except TypeError as error:
        raise _unsupported_error(array_, 'values that can be ordered', name) from error
    same = ordered[1:] == ordered[:-1]
    repeated: object = None
    if np.any(same):
        differs = np.asanyarray(same == np.False_)
        repeated = np.asarray(ordered).flat[_first_failure(differs) or 0]
    elif equal_nan and ordered.dtype.kind in 'fc':
        inexact = cast('npt.NDArray[np.inexact]', ordered)
        if int(np.count_nonzero(np.isnan(inexact))) > 1:
            repeated = math.nan
    if repeated is not None:
        msg = (
            f'{name} must not contain duplicate values. '
            f'Got {_value_text(repeated)} more than once.'
        )
        raise ValueError(msg)
    return array


def check_finite(array: _ArrayT, /, *, name: str = 'Array') -> _ArrayT:
    """Check if an array has finite values, that is, no NaN or Inf values.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If the array has any ``Inf`` or ``NaN`` values.

    TypeError
        If the array does not have numbers.

    See Also
    --------
    check_real

    Examples
    --------
    Check if an array's values are finite.

    >>> from pyvista_validation import check_finite
    >>> check_finite([1, 2, 3])
    [1, 2, 3]

    """
    array_ = array if isinstance(array, np.ndarray) else _cast_to_numpy(array, name=name)
    try:
        finite = np.isfinite(array_)
    except TypeError as error:
        raise _unsupported_error(array_, 'numbers', name) from error
    if not np.all(finite):
        msg = f'{name} must have finite values.{_got_first(array_, np.asanyarray(finite))}'
        raise ValueError(msg)
    return array


def check_integer(
    array: _ArrayT,
    /,
    *,
    strict: bool = False,
    name: str = 'Array',
) -> _ArrayT:
    """Check if an array has integer or integer-like float values.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    strict : bool, default: False
        If ``True``, the array's data must be a subtype of ``int`` or
        ``np.integer``. Otherwise, floats are allowed but must be
        whole numbers.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If any element's value differs from its floor.

    TypeError
        If the array does not have real numbers, or if ``strict=True`` and its ``dtype``
        is not integral.

    See Also
    --------
    check_nonnegative
    check_subdtype

    Examples
    --------
    Check if an array has integer-like values.

    >>> from pyvista_validation import check_integer
    >>> check_integer([1.0, 2.0])
    [1.0, 2.0]

    """
    array_ = array if isinstance(array, np.ndarray) else _cast_to_numpy(array, name=name)
    if strict:
        if array_.dtype.kind not in 'iu':
            raise _subdtype_error(array_.dtype, [np.integer], name)
    elif array_.dtype.kind in 'iu' and type(array_) is np.ndarray:
        # An integer array holds whole numbers
        pass
    else:
        try:
            floor = np.floor(array_)
        except TypeError as error:
            raise _unsupported_error(array_, 'real numbers', name) from error
        if not np.array_equal(array_, floor):
            msg = f'{name} must have integer-like values.{_got_first(array_, np.asanyarray(array_ == floor))}'
            raise ValueError(msg)
    return array


def check_nonnegative(array: _ArrayT, /, *, name: str = 'Array') -> _ArrayT:
    """Check if an array's elements are all nonnegative.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If the array has any negative values.

    TypeError
        If the array does not have real numbers.

    See Also
    --------
    check_greater_than
    check_less_than

    Examples
    --------
    Check if an array's values are non-negative.

    >>> from pyvista_validation import check_nonnegative
    >>> check_nonnegative([1, 2, 3])
    [1, 2, 3]

    """
    return check_greater_than(array, 0, strict=False, name=name)


def _validate_real_value(scalar: float | _Scalar, name: str = 'Value') -> npt.NDArray[_Scalar]:
    """Cast a real scalar to a 0-D array, raising if it is not a real number."""
    valid_scalar: npt.NDArray[_Scalar] = _cast_to_numpy(scalar, name=name)
    check_shape(valid_scalar, (), name=name)
    check_real(valid_scalar, name=name)
    return valid_scalar


# The integers from which float64 no longer holds every one.
_FLOAT64_EXACT = 2**53
# The comparison each bound makes, by whether it is an upper bound and whether it is strict.
_COMPARISONS: dict[tuple[bool, bool], Callable[[_Compared, _Compared], _Within]] = {
    (False, True): operator.gt,
    (False, False): operator.ge,
    (True, True): operator.lt,
    (True, False): operator.le,
}


def _nearest_float(number: int, /) -> float:
    """Return the float nearest an integer, infinite beyond the largest float."""
    try:
        return float(number)
    except OverflowError:
        return math.inf if number > 0 else -math.inf


def _outermost_failure(
    array: _ArrayLikeOrScalar, value: float | _Scalar, upper: bool, strict: bool, name: str, /
) -> object:
    """Return the value furthest beyond a real scalar bound, or None if all are within it."""
    array_: _Reals = array if isinstance(array, np.ndarray) else _cast_to_numpy(array, name=name)
    compare = _COMPARISONS[upper, strict]
    bound: float
    valid_value: _Reals | None
    if type(value) is float or type(value) is int:
        # A Python number is a real scalar, and no array holds an integer beyond 64 bits
        valid_value = None if _is_huge_int(value) else np.asanyarray(value)
        bound = value
    else:
        valid_value = _validate_real_value(value)
        bound = valid_value.item()
    within: _Within | None = None
    # NumPy compares exactly with a bound that float64 holds along with every integer below it
    if valid_value is None or (abs(bound) >= _FLOAT64_EXACT and valid_value.dtype.char != 'g'):
        if _is_huge_int(array):
            return None if compare(cast('int', array), bound) else array
        if abs(bound) < math.inf:
            within = _compare_exactly(array_, bound, upper=upper, strict=strict)
    if within is None:
        if valid_value is None:
            valid_value = _validate_real_value(value)
        try:
            within = compare(array_, valid_value)
        except TypeError as error:
            raise _unsupported_error(array_, 'real numbers', name) from error
    if np.all(within):
        return None
    if _is_huge_int(array):
        return array
    failed = array_
    if type(array_) is not np.ndarray or array_.dtype.kind == 'O':
        # Only a masked or an object array can hold an outermost value that did not fail
        passed = np.ma.filled(within, fill_value=True).astype(np.bool_)
        failed = np.asarray(array_)[~passed.reshape(array_.shape)]
        if not failed.size:
            return np.ma.masked
    return cast('object', np.max(failed) if upper else np.min(failed))


def _compare_exactly(
    array: _Reals, bound: float, /, *, upper: bool, strict: bool
) -> _Within | None:
    """Compare an array with a bound NumPy would round, or return None if it compares as is."""
    dtype = array.dtype
    if dtype.kind in 'iu':
        # The outermost integer allowed, moved into the dtype's own range
        info = np.iinfo(cast('np.dtype[np.int64]', dtype))
        if upper:
            limit = math.ceil(bound) - 1 if strict else math.floor(bound)
            if limit < info.min:
                return array < np.array([info.min], dtype=dtype)
            return array <= np.array([min(limit, info.max)], dtype=dtype)
        limit = math.floor(bound) + 1 if strict else math.ceil(bound)
        if limit > info.max:
            return array > np.array([info.max], dtype=dtype)
        return array >= np.array([max(limit, info.min)], dtype=dtype)
    if isinstance(bound, int) and dtype.char in '?efd':
        # No float lies between an integer and the float nearest it
        nearest = _nearest_float(bound)
        if nearest != bound:
            strict = (nearest > bound) is upper
        return _COMPARISONS[upper, strict](array, np.array([nearest]))
    return None


def _range_bounds(
    rng: VectorLikeFloat, /, *, name: str = 'Range'
) -> tuple[float | _Scalar, float | _Scalar]:
    """Return the two bounds of a range, raising if it is not an ordered pair of numbers."""
    rng_ = rng if isinstance(rng, np.ndarray) else _range_array(rng, name)
    check_shape(rng_, 2, name=name)
    try:
        check_sorted(rng_, name=name)
    except ValueError:
        if rng_.dtype.kind == 'f' and np.isnan(rng_).any():
            msg = f'{name} must not contain NaN. Got {reprlib.repr(rng)} instead.'
            raise ValueError(msg) from None
        raise
    given = rng_ is rng
    low, high = (rng_.item(0), rng_.item(1)) if given else _bounds_as_given(rng, rng_)
    for bound in (low, high):
        if type(bound) is not int and type(bound) is not float:
            _validate_real_value(bound, name)
    if not given and low > high:
        msg = (
            f'{name} with 2 elements must be sorted in ascending order. '
            f'Got:\n    {reprlib.repr(rng)}'
        )
        raise ValueError(msg)
    return low, high


def _range_array(rng: VectorLikeFloat, name: str, /) -> _Reals:
    """Cast a range to an array, with an integer beyond 64 bits as the float nearest it."""
    try:
        return _cast_to_numpy(rng, name=name)
    except TypeError:
        if not (isinstance(rng, (list, tuple)) and all(map(_is_real_number, rng))):
            raise
    floats = [_nearest_float(cast('int', v)) if _is_huge_int(v) else v for v in rng]
    return _cast_to_numpy(cast('VectorLikeFloat', floats))


def _is_real_number(obj: object, /) -> bool:
    """Return whether an object is an integer or float scalar, which excludes booleans."""
    return isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool)


def _bounds_as_given(
    rng: VectorLikeFloat, rng_: _Reals, /
) -> tuple[float | _Scalar, float | _Scalar]:
    """Return the first two bounds of a range, each integer as given where its array alters it."""
    low, high = rng_.item(0), rng_.item(1)
    # Only a float64 array made from a sequence holds integers as other numbers
    if rng_.dtype.char == 'd' and rng_.ndim == 1 and isinstance(rng, (list, tuple)):
        # No array holds a pair with an integer beyond 64 bits, so each integer stays as given
        as_given = _is_huge_int(rng[0]) or _is_huge_int(rng[1])
        return (
            _integer_as_given(rng[0], low, always=as_given),
            _integer_as_given(rng[1], high, always=as_given),
        )
    return low, high


def _integer_as_given(given: object, bound: float, /, *, always: bool) -> float:
    """Return a bound read from an array, or the integer it was given as if that differs."""
    if isinstance(given, (int, np.integer)):
        whole = int(given)
        return whole if always or whole != bound else bound
    return bound


def check_greater_than(
    array: _ArrayT,
    /,
    value: float | _Scalar,
    *,
    strict: bool = True,
    name: str = 'Array',
) -> _ArrayT:
    """Check if an array's elements are all greater than some value.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    value : float
        Value which the array's elements must be greater than. An integer of
        any size is compared exactly.

    strict : bool, default: True
        If ``True``, the array's value must be strictly greater than ``value``.
        Otherwise, values must be greater than or equal to ``value``.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If not all array elements are greater than (or equal to if
        ``strict=False``) the specified value.

    TypeError
        If the array does not have real numbers.

    See Also
    --------
    check_less_than
    check_range
    check_nonnegative

    Examples
    --------
    Check if an array's values are greater than 0.

    >>> from pyvista_validation import check_greater_than
    >>> check_greater_than([1, 2, 3], value=0)
    [1, 2, 3]

    """
    failure = _outermost_failure(array, value, False, strict, name)
    if failure is not None:
        qualifier = '' if strict else ' or equal to'
        got = _bound_text(failure, value)
        msg = f'{name} values must all be greater than{qualifier} {value}. Got {got} instead.'
        raise ValueError(msg)
    return array


def check_less_than(
    array: _ArrayT,
    /,
    value: float | _Scalar,
    *,
    strict: bool = True,
    name: str = 'Array',
) -> _ArrayT:
    """Check if an array's elements are all less than some value.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    value : float
        Value which the array's elements must be less than. An integer of
        any size is compared exactly.

    strict : bool, default: True
        If ``True``, the array's value must be strictly less than
        ``value``. Otherwise, values must be less than or equal to
        ``value``.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If not all array elements are less than (or equal to if
        ``strict=False``) the specified value.

    TypeError
        If the array does not have real numbers.

    See Also
    --------
    check_greater_than
    check_range
    check_nonnegative

    Examples
    --------
    Check if an array's values are less than 0.

    >>> from pyvista_validation import check_less_than
    >>> check_less_than([-1, -2, -3], value=0)
    [-1, -2, -3]

    """
    failure = _outermost_failure(array, value, True, strict, name)
    if failure is not None:
        qualifier = '' if strict else ' or equal to'
        got = _bound_text(failure, value)
        msg = f'{name} values must all be less than{qualifier} {value}. Got {got} instead.'
        raise ValueError(msg)
    return array


def check_range(
    array: _ArrayT,
    /,
    rng: VectorLikeFloat,
    *,
    strict_lower: bool = False,
    strict_upper: bool = False,
    name: str = 'Array',
) -> _ArrayT:
    """Check if an array's values are all within a specific range.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    rng : VectorLikeFloat, optional
        Vector with two elements ``[min, max]`` specifying the minimum
        and maximum data values allowed, respectively. By default, the
        range endpoints are inclusive, that is, values must be >= min
        and <= max. Use ``strict_lower`` and/or ``strict_upper``
        to further restrict the allowable range. Use ``np.inf`` or
        ``-np.inf`` to specify open intervals, e.g. ``[0, np.inf]``. An
        integer bound of any size is compared exactly.

    strict_lower : bool, default: False
        Enforce a strict lower bound for the range, that is, array values
        must be strictly greater than the minimum.

    strict_upper : bool, default: False
        Enforce a strict upper bound for the range, that is, array values
        must be strictly less than the maximum.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If any array value is outside the specified range.

    TypeError
        If the array does not have real numbers.

    See Also
    --------
    check_less_than
    check_greater_than

    Examples
    --------
    Check if `an array's values are in the range ``[0, 1]``.

    >>> from pyvista_validation import check_range
    >>> check_range([0, 0.5, 1], rng=[0, 1])
    [0, 0.5, 1]

    """
    low, high = _range_bounds(rng)
    as_given = isinstance(array, np.ndarray) or (type(array) is int and _is_huge_int(array))
    array_ = array if as_given else _cast_to_numpy(array, name=name)
    check_greater_than(array_, low, strict=strict_lower, name=name)
    check_less_than(array_, high, strict=strict_upper, name=name)
    return array


def check_shape(
    array: _AnyArrayT,
    /,
    shape: _ShapeLike | list[_ShapeLike],
    *,
    name: str = 'Array',
) -> _AnyArrayT:
    """Check if an array has the specified shape.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    shape : ShapeLike | list[ShapeLike]
        A single shape or a list of any allowable shapes. If an integer,
        ``i``, the shape is interpreted as ``(i,)``. Use a value of
        -1 for any dimension where its size is allowed to vary, e.g.
        ``(-1,3)`` if any Nx3 array is allowed. Use ``()`` for the
        shape of scalar values (that is, 0-dimensional). If a list, the
        array must have at least one of the specified shapes.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If the array does not have any of the specified shapes.

    See Also
    --------
    check_length
    check_ndim

    Examples
    --------
    Check if an array is one-dimensional.

    >>> import numpy as np
    >>> from pyvista_validation import check_shape
    >>> check_shape([1, 2, 3], shape=(-1))
    [1, 2, 3]

    Check if an array is one-dimensional or a scalar.

    >>> check_shape(1, shape=[(), (-1)])
    1

    Check if an array is 3x3 or 4x4.

    >>> check_shape(np.eye(3), shape=[(3, 3), (4, 4)])
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])

    """
    if not isinstance(shape, list):
        shape = [shape]

    array_shape = _shape_of(array, name)
    allowed: list[_Shape] = []
    for input_shape in shape:
        valid_shape = _validate_shape_value(input_shape)
        if _shape_is_allowed(array_shape, valid_shape):
            return array
        allowed.append(valid_shape)

    shapes = _one_of(map(_shape_text, allowed))
    msg = f'{name} must have shape {shapes}. Got shape {array_shape} instead.'
    raise ValueError(msg)


# fmt: off
@overload
def check_ndim(array: np.ndarray[tuple[int, ...], np.dtype[_AnyScalarT]], /, ndim: Literal[0], *, name: str = ...) -> _Array0D[_AnyScalarT]: ...
@overload
def check_ndim(array: np.ndarray[tuple[int, ...], np.dtype[_AnyScalarT]], /, ndim: Literal[1], *, name: str = ...) -> _Array1D[_AnyScalarT]: ...
@overload
def check_ndim(array: np.ndarray[tuple[int, ...], np.dtype[_AnyScalarT]], /, ndim: Literal[2], *, name: str = ...) -> _Array2D[_AnyScalarT]: ...
@overload
def check_ndim(array: np.ndarray[tuple[int, ...], np.dtype[_AnyScalarT]], /, ndim: Literal[3], *, name: str = ...) -> _Array3D[_AnyScalarT]: ...
@overload
def check_ndim(array: np.ndarray[tuple[int, ...], np.dtype[_AnyScalarT]], /, ndim: int | VectorLikeInt, *, name: str = ...) -> npt.NDArray[_AnyScalarT]: ...
@overload
def check_ndim(array: _NonArrayT, /, ndim: int | VectorLikeInt, *, name: str = ...) -> _NonArrayT: ...
# fmt: on
def check_ndim(
    array: npt.NDArray[_AnyDType] | _AnyNonArrayLikeOrScalar,
    /,
    ndim: int | VectorLikeInt,
    *,
    name: str = 'Array',
) -> npt.NDArray[_AnyDType] | _AnyNonArrayLikeOrScalar:
    """Check if an array has the specified number of dimensions.

    .. note::
        Scalar values have a dimension of ``0``.

    Parameters
    ----------
    array : float | ArrayLikeFloat
        Number or array to check.

    ndim : int | Sequence[int], optional
        A single dimension or a sequence of allowable dimensions. If an
        integer, the array must have this number of dimensions. If a
        sequence, the array must have at least one of the specified number
        of dimensions.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    array_like
        The input, unchanged.

    Raises
    ------
    ValueError
        If the array does not have the required number of dimensions.
    TypeError
        If ``ndim`` is not an integer or a sequence of integers.

    See Also
    --------
    check_length
    check_shape

    Examples
    --------
    Check if an array is one-dimensional

    >>> import numpy as np
    >>> from pyvista_validation import check_ndim
    >>> check_ndim([1, 2, 3], ndim=1)
    [1, 2, 3]

    Check if an array is two-dimensional or a scalar.

    >>> check_ndim(1, ndim=(0, 2))
    1

    """
    allowed = ndim if type(ndim) is int else _sizes(ndim, 'ndim')
    array_ndim = _cast_to_numpy(array, name=name).ndim
    if array_ndim != allowed if isinstance(allowed, int) else array_ndim not in allowed:
        ndims = (allowed,) if isinstance(allowed, int) else allowed
        msg = f'{name} must have {_count_text(ndims, "dimension")}. Got {array_ndim} instead.'
        if not _is_one_size(ndims):
            msg = _conflict_message(_Options(ndim=ndims), {'ndim': 'ndim'}) or msg
        raise ValueError(msg)
    return array


# fmt: off
@overload
def check_number(num: _NumberT, /, *, name: str = ...) -> _NumberT: ...  # type: ignore[overload-overlap]
@overload
def check_number(num: object, /, *, name: str = ...) -> numbers.Number: ...
# fmt: on
def check_number(num: object, /, *, name: str = 'Object') -> object:
    """Check if an object is an instance of ``Number``.

    A number is any instance of ``numbers.Number``, for example,  ``int``,
    ``float``, and ``complex``.

    Notes
    -----
    A NumPy ``ndarray`` is not an instance of ``Number``.

    Parameters
    ----------
    num : numbers.Number
        Number to check.

    name : str, default: "Object"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    Number
        The input, unchanged. Type checkers see it as a number.

    Raises
    ------
    TypeError
        If input is not an instance of ``Number``.

    Examples
    --------
    Check if a complex number is an instance of ``Number``.

    >>> from pyvista_validation import check_number
    >>> check_number(1 + 2j)
    (1+2j)

    """
    check_instance(num, numbers.Number, allow_subclass=True, name=name)
    return num


# fmt: off
@overload
def check_string(obj: _StrT, /, *, allow_subclass: bool = ..., name: str = ...) -> _StrT: ...
@overload
def check_string(obj: object, /, *, allow_subclass: bool = ..., name: str = ...) -> str: ...
# fmt: on
def check_string(obj: object, /, *, allow_subclass: bool = True, name: str = 'Object') -> str:
    """Check if an object is an instance of ``str``.

    Parameters
    ----------
    obj : str
        Object to check.

    allow_subclass : bool, default: True
        If ``True``, the object's type must be ``str`` or a subclass of
        ``str``. Otherwise, subclasses are not allowed.

    name : str, default: "Object"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    str
        The input, unchanged. Type checkers see it as a string.

    Raises
    ------
    TypeError
        If input is not an instance of ``str``.

    See Also
    --------
    check_contains
    check_iterable_items
    check_sequence
    check_instance

    Examples
    --------
    Check if an object is a string.

    >>> from pyvista_validation import check_string
    >>> check_string('eggs')
    'eggs'

    """
    return check_instance(obj, str, allow_subclass=allow_subclass, name=name)


# fmt: off
@overload
def check_sequence(obj: _SequenceT, /, *, name: str = ...) -> _SequenceT: ...
@overload
def check_sequence(obj: object, /, *, name: str = ...) -> Sequence[object]: ...
# fmt: on
def check_sequence(obj: object, /, *, name: str = 'Object') -> Sequence[object]:
    """Check if an object is an instance of ``Sequence``.

    Parameters
    ----------
    obj : Sequence
        Object to check.

    name : str, default: "Object"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    Sequence
        The input, unchanged. Type checkers see it as a sequence.

    Raises
    ------
    TypeError
        If input is not an instance of ``Sequence``.

    See Also
    --------
    check_iterable
    check_instance

    Examples
    --------
    Check if an object is a sequence.

    >>> import numpy as np
    >>> from pyvista_validation import check_sequence
    >>> check_sequence([1, 2, 3])
    [1, 2, 3]
    >>> check_sequence('A')
    'A'

    """
    check_instance(obj, Sequence, allow_subclass=True, name=name)
    return cast('Sequence[object]', obj)


# fmt: off
@overload
def check_iterable(obj: _IterableT, /, *, name: str = ...) -> _IterableT: ...
@overload
def check_iterable(obj: object, /, *, name: str = ...) -> Iterable[object]: ...
# fmt: on
def check_iterable(obj: object, /, *, name: str = 'Object') -> Iterable[object]:
    """Check if an object is an instance of ``Iterable``.

    Parameters
    ----------
    obj : Iterable
        Iterable object to check.

    name : str, default: "Object"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    Iterable
        The input, unchanged. Type checkers see it as an iterable.

    Raises
    ------
    TypeError
        If input is not an instance of ``Iterable``.

    See Also
    --------
    check_sequence
    check_instance
    check_iterable_items

    Examples
    --------
    Check if an object is iterable.

    >>> import numpy as np
    >>> from pyvista_validation import check_iterable
    >>> check_iterable([1, 2, 3])
    [1, 2, 3]
    >>> check_iterable(np.array((4, 5, 6)))
    array([4, 5, 6])

    """
    check_instance(obj, Iterable, allow_subclass=True, name=name)
    return cast('Iterable[object]', obj)


# fmt: off
@overload
def check_instance(obj: object, /, classinfo: type[_T], *, allow_subclass: bool = ..., name: str = ...) -> _T: ...
@overload
def check_instance(obj: object, /, classinfo: tuple[type[_T1], type[_T2]], *, allow_subclass: bool = ..., name: str = ...) -> _T1 | _T2: ...
@overload
def check_instance(obj: object, /, classinfo: tuple[type[_T1], type[_T2], type[_T3]], *, allow_subclass: bool = ..., name: str = ...) -> _T1 | _T2 | _T3: ...
@overload
def check_instance(obj: _ObjectT, /, classinfo: _ClassInfo, *, allow_subclass: bool = ..., name: str = ...) -> _ObjectT: ...
# fmt: on
def check_instance(
    obj: object,
    /,
    classinfo: _ClassInfo,
    *,
    allow_subclass: bool = True,
    name: str = 'Object',
) -> object:
    """Check if an object is an instance of the given type or types.

    Parameters
    ----------
    obj : Any
        Object to check.

    classinfo : type | tuple[type, ...]
        ``type`` or tuple of types. Object must be an instance of one of
        the types.

    allow_subclass : bool, default: True
        If ``True``, the object's type must be specified by ``classinfo``
         or any of its subclasses. Otherwise, subclasses are not allowed.

    name : str, default: "Object"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    object
        The input, unchanged. Type checkers see it as an instance of ``classinfo``.

    Raises
    ------
    TypeError
        If object is not an instance of any of the given types.

    See Also
    --------
    check_type
    check_number
    check_string
    check_iterable
    check_sequence

    Examples
    --------
    Check if an object is an instance of ``complex``.

    >>> from pyvista_validation import check_instance
    >>> check_instance(1 + 2j, complex)
    (1+2j)

    Check if an object is an instance of one of several types.

    >>> check_instance('eggs', (int, str))
    'eggs'

    """
    if not isinstance(name, str):
        msg = f'Name must be a string. Got {type(name)} instead.'  # type: ignore[unreachable]
        raise TypeError(msg)
    if isinstance(classinfo, UnionType) or get_origin(classinfo) is Union:
        classinfo = _union_members(classinfo)
    try:
        is_instance = isinstance(obj, classinfo)
    except TypeError as error:
        given: tuple[object, ...] = classinfo if isinstance(classinfo, tuple) else (classinfo,)
        if all(isinstance(item, type) and get_origin(item) is None for item in given):
            raise
        msg = (
            f'The required type must be a type or a tuple of types. '
            f'Got {reprlib.repr(classinfo)} instead.'
        )
        raise TypeError(msg) from error
    classes = classinfo if isinstance(classinfo, tuple) else (classinfo,)
    if is_instance if allow_subclass else type(obj) in classes:
        return obj
    required = 'be an instance of' if allow_subclass else 'have type'
    msg = f'{name} must {required} {_one_of(map(str, classes))}. Got {type(obj)} instead.'
    raise TypeError(msg)


# fmt: off
@overload
def check_type(obj: object, /, classinfo: type[_T], *, name: str = ...) -> _T: ...
@overload
def check_type(obj: object, /, classinfo: tuple[type[_T1], type[_T2]], *, name: str = ...) -> _T1 | _T2: ...
@overload
def check_type(obj: object, /, classinfo: tuple[type[_T1], type[_T2], type[_T3]], *, name: str = ...) -> _T1 | _T2 | _T3: ...
@overload
def check_type(obj: _ObjectT, /, classinfo: _ClassInfo, *, name: str = ...) -> _ObjectT: ...
# fmt: on
def check_type(obj: object, /, classinfo: _ClassInfo, *, name: str = 'Object') -> object:
    """Check if an object is one of the given type or types.

    Notes
    -----
    The use of :func:`check_instance` is generally preferred as it
    allows subclasses. Use :func:`check_type` only for cases where
    exact types are necessary.

    Parameters
    ----------
    obj : Any
        Object to check.

    classinfo : type | tuple[type, ...]
        ``type`` or tuple of types. Object must be one of the types.

    name : str, default: "Object"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    object
        The input, unchanged. Type checkers see it as an instance of ``classinfo``.

    Raises
    ------
    TypeError
        If object is not any of the given types.

    See Also
    --------
    check_instance

    Examples
    --------
    Check if an object is type ``dict`` or ``set``.

    >>> from pyvista_validation import check_type
    >>> check_type({'spam': 'eggs'}, (dict, set))
    {'spam': 'eggs'}

    """
    return check_instance(obj, classinfo, allow_subclass=False, name=name)


# fmt: off
@overload
def check_iterable_items(iterable_obj: _IterableT, /, item_type: _ClassInfo, *, allow_subclass: bool = ..., name: str = ...) -> _IterableT: ...
@overload
def check_iterable_items(iterable_obj: object, /, item_type: type[_T], *, allow_subclass: bool = ..., name: str = ...) -> Iterable[_T]: ...
@overload
def check_iterable_items(iterable_obj: object, /, item_type: _ClassInfo, *, allow_subclass: bool = ..., name: str = ...) -> Iterable[object]: ...
# fmt: on
def check_iterable_items(
    iterable_obj: object,
    /,
    item_type: _ClassInfo,
    *,
    allow_subclass: bool = True,
    name: str = 'Iterable',
) -> Iterable[object]:
    """Check if an iterable's items all have a specified type.

    Parameters
    ----------
    iterable_obj : Iterable
        Iterable to check.

    item_type : type | tuple[type, ...]
        Class types to check for. Each element of the sequence must
        have the type or one of the types specified.

    allow_subclass : bool, default: True
        If ``True``, the type of the iterable items must be any of the
        given types or a subclass thereof. Otherwise, subclasses are not
        allowed.

    name : str, default: "Iterable"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    Iterable
        The input, unchanged. Type checkers see its items as instances of ``item_type``.

    Raises
    ------
    TypeError
        If any of the items in the iterable have an incorrect type, or if the
        iterable is an iterator, which checking would consume.

    See Also
    --------
    check_instance
    check_iterable
    check_iterable_items

    Examples
    --------
    Check if a ``tuple`` only has ``int`` or ``float`` elements.

    >>> from pyvista_validation import check_iterable_items
    >>> check_iterable_items((1, 2, 3.0), (int, float))
    (1, 2, 3.0)

    Check if a ``list`` only has ``list`` elements.

    >>> import pyvista_validation
    >>> check_iterable_items([[1], [2], [3]], list)
    [[1], [2], [3]]

    """
    items = check_iterable(iterable_obj, name=name)
    if type(items) is not list and type(items) is not tuple and isinstance(items, Iterator):
        raise _iterator_error(items, name)
    if isinstance(items, np.ndarray) and items.ndim == 0:
        msg = f'{name} must be an iterable. Got an array with 0 dimensions instead.'
        raise TypeError(msg)
    for item in items:
        check_instance(item, item_type, allow_subclass=allow_subclass, name=f'All items of {name}')
    return items


def check_contains(
    container: Container[object], /, must_contain: _ItemT, *, name: str = 'Input'
) -> _ItemT:
    """Check if an item is in a container.

    Parameters
    ----------
    container : Any
        Container to check.

    must_contain : Any
        Item which must be in the container.

    name : str, default: "Input"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    object
        ``must_contain``, unchanged.

    Raises
    ------
    ValueError
        If the item is not in the container.
    TypeError
        If the container does not support ``in`` or is an iterator, which checking would
        consume, or if the item cannot be looked up in it.

    See Also
    --------
    check_iterable
    check_iterable_items

    Examples
    --------
    Check if ``"A"`` is in a list of strings.

    >>> from pyvista_validation import check_contains
    >>> check_contains(['A', 'B', 'C'], must_contain='A')
    'A'

    """
    if (
        type(container) is not list
        and type(container) is not tuple
        and isinstance(container, Iterator)
    ):
        raise _iterator_error(container, 'Container')
    try:
        if must_contain in container:
            return must_contain
    except (TypeError, ValueError) as error:
        given: object = container
        if not isinstance(given, (Container, Iterable)) and not hasattr(
            type(given), '__getitem__'
        ):
            msg = (
                f'Container must be a list, a set or another container. Got {type(given)} instead.'
            )
            raise TypeError(msg) from None
        shown = reprlib.repr(container)
        msg = f'{name} cannot be looked up in {shown}. Got {reprlib.repr(must_contain)} instead.'
        raise (TypeError if isinstance(error, TypeError) else ValueError)(msg) from error
    allowed = (
        _one_of(map(_value_text, container))
        if isinstance(container, (list, tuple))
        else f'in {_value_text(container) if isinstance(container, str) else container}'
    )
    msg = f'{name} must be {allowed}. Got {_value_text(must_contain)} instead.'
    raise ValueError(msg)


def check_length(
    sized_input: _SizedT,
    /,
    exact_length: int | VectorLikeInt | None = None,
    *,
    min_length: int | None = None,
    max_length: int | None = None,
    must_be_1d: bool = False,
    allow_scalar: bool = False,
    name: str = 'Array',
) -> _SizedT:
    """Check if the length of an array meets specific requirements.

    Notes
    -----
    By default, this function operates on multidimensional arrays,
    where ``len(arr)`` may differ from the number of elements in the
    array. For one-dimensional cases (where ``len(arr) == arr.size``),
    set ``must_be_1d=True``.

    Parameters
    ----------
    sized_input : float | Sized
        Number or array to check.

    exact_length : int | VectorLikeInt, optional
        Check if the array has the given length. If multiple
        numbers are given, the array's length must match one of the
        numbers.

    min_length : int, optional
        Check if the array has this length or greater.

    max_length : int, optional
        Check if the array has this length or less.

    must_be_1d : bool, default: False
        If ``True``, check if the shape of the array is one-dimensional,
        that is, that the array's shape is ``(N,)``.

    allow_scalar : bool, default: False
        If ``True``, a scalar input will be reshaped to have a length
        of 1. Otherwise, the check will fail since a scalar does not
        have a length.

    name : str, default: "Array"
        Variable name to use in the error messages if any are raised.

    Returns
    -------
    Sized
        The input, unchanged.

    Raises
    ------
    ValueError
        If the array's length is outside the specified range.
    TypeError
        If the input has no length, or if a length is not an integer.

    See Also
    --------
    check_shape
    check_ndim

    Examples
    --------
    Check if an array has a length of 2 or 3.

    >>> from pyvista_validation import check_length
    >>> check_length([1, 2], exact_length=[2, 3])
    [1, 2]

    Check if an array has a minimum length of 3.

    >>> check_length((1, 2, 3), min_length=3)
    (1, 2, 3)

    Check if a multidimensional array has a maximum length of 2.

    >>> check_length([[1, 2, 3], [4, 5, 6]], max_length=2)
    [[1, 2, 3], [4, 5, 6]]

    """
    sized: float | _Scalar | Sized = sized_input
    got = None
    if allow_scalar:
        # Reshape to 1D
        if isinstance(sized, (float, int, np.number, np.bool_)):
            sized = [sized]
            got = 'a single number'
        elif isinstance(sized, np.ndarray):
            array = cast('npt.NDArray[_Scalar]', sized)
            if array.ndim == 0:
                sized = array.reshape(1)
                got = 'a single number' if array.dtype.kind in 'iuf' else 'a single value'
    if must_be_1d:
        check_shape(cast('_ArrayLikeOrScalar', sized), shape=(-1), name=name)
    try:
        array_len = len(cast('Sized', sized))
    except TypeError:
        # An error from the input's own ``__len__`` is its own to report
        if hasattr(type(sized), '__len__') and not isinstance(sized, np.ndarray):
            raise
        msg = f'{name} must have a length. Got {type(sized)} instead.'
        raise TypeError(msg) from None
    exact: int | tuple[int, ...] | None = None
    if exact_length is not None:
        exact = exact_length if type(exact_length) is int else _sizes(exact_length, 'exact_length')
    if min_length is not None and type(min_length) is not int:
        min_length = _size(min_length, 'min_length')
    if max_length is not None and type(max_length) is not int:
        max_length = _size(max_length, 'max_length')
    if exact is not None and (
        array_len != exact if isinstance(exact, int) else array_len not in exact
    ):
        lengths = (exact,) if isinstance(exact, int) else exact
        required = f'a length equal to {_one_of(map(str, lengths))}'
    elif min_length is not None and array_len < min_length:
        required = f'a minimum length of {min_length}'
    elif max_length is not None and array_len > max_length:
        required = f'a maximum length of {max_length}'
    else:
        return sized_input
    msg = f'{name} must have {required}. Got {got or f"length {array_len}"} instead.'
    if not _is_one_size((exact, min_length, max_length)):
        options = _Options(
            length=(exact,) if isinstance(exact, int) else exact,
            min_length=min_length,
            max_length=max_length,
        )
        names = {'length': 'exact_length', 'min_length': 'min_length', 'max_length': 'max_length'}
        msg = _conflict_message(options, names) or msg
    raise ValueError(msg)


def _shape_is_allowed(a: _Shape, b: _Shape) -> bool:
    """Return whether an array's shape matches an allowed shape, where -1 is any size."""
    return len(a) == len(b) and all(map(lambda x, y: True if x == y else y == -1, a, b))


def _validate_shape_value(shape: _ShapeLike | None, /, name: str = 'Shape') -> _Shape:
    """Validate shape-like input and return its tuple representation."""
    if shape is None:
        # `None` is used to mean `any shape is allowed` by the array
        #  validation methods, so raise an error here.
        #  Also, setting `None` as a shape is deprecated by NumPy.
        msg = '`None` is not a valid shape. Use `()` instead.'
        raise TypeError(msg)
    if type(shape) is tuple and not shape:
        return shape
    given: object = shape
    try:
        # A list is several shapes, not one
        dims = None if isinstance(given, list) else _dims(given, name)
    except TypeError:
        dims = None
    if dims is None:
        msg = (
            f'{name} must be an integer or a tuple of integers. Got {reprlib.repr(shape)} instead.'
        )
        raise TypeError(msg)
    return (dims,) if isinstance(dims, int) else dims


def _whole(value: object, /) -> int | None:
    """Return a Python or NumPy integer as an ``int``, or None for anything else."""
    if type(value) is int:
        return value
    # A timedelta64 is a NumPy integer by class only
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, (int, np.integer)):
        return None
    return int(value)


def _size(value: object, parameter: str, /) -> int:
    """Return an option that is one integer as an ``int``, or raise a ``TypeError``."""
    whole = _whole(value)
    if (
        whole is None
        and isinstance(value, np.ndarray)
        and value.dtype.kind in 'iu'
        and not value.ndim
    ):
        whole = cast('int', value.item())
    if whole is None:
        msg = f'{parameter} must be an integer. Got {reprlib.repr(value)} instead.'
        raise TypeError(msg)
    return whole


def _sizes(value: object, parameter: str, /) -> int | tuple[int, ...]:
    """Return an option of one or more integers as an ``int`` or a tuple of them, or raise."""
    whole = _whole(value)
    if whole is not None:
        return whole
    if isinstance(value, np.ndarray):
        if value.dtype.kind in 'iu' and value.ndim <= 1:
            listed = cast('int | list[int | None] | None', value.tolist())
            if isinstance(listed, int):
                return listed
            if listed is not None:
                # A masked item allows no size
                return tuple(item for item in listed if item is not None)
    elif isinstance(value, (tuple, list, range)):
        items = tuple(_whole(item) for item in value)
        if None not in items:
            return cast('tuple[int, ...]', items)
    raise _sizes_error(value, parameter)


def _sizes_error(value: object, parameter: str, /) -> TypeError:
    """Return the error for an option that is not one or more integers."""
    return TypeError(
        f'{parameter} must be an integer or a sequence of integers. '
        f'Got {reprlib.repr(value)} instead.'
    )


def _dims(value: object, parameter: str, /) -> int | tuple[int, ...]:
    """Return a shape option as an ``int`` or a tuple of them, each -1 or more, or raise."""
    if type(value) is tuple:
        for dim in value:
            if type(dim) is not int or dim < -1:
                break
        else:
            return cast('tuple[int, ...]', value)
    elif type(value) is int and value >= -1:
        return value
    if isinstance(value, np.ma.MaskedArray) and np.ma.is_masked(value):
        raise _sizes_error(value, parameter)
    dims = _sizes(value, parameter)
    lowest = dims if isinstance(dims, int) else min(dims, default=0)
    if lowest < -1:
        msg = f'{parameter} values must all be greater than or equal to -1. Got {lowest} instead.'
        raise ValueError(msg)
    return dims


def _union_members(classinfo: _ClassInfo, /) -> tuple[type[object], ...]:
    """Return the classes of a union type, which ``typing`` reports as ``Any``."""
    return cast('tuple[type[object], ...]', get_args(classinfo))


def _dtype_of(
    obj: _DTypeLike | _AnyArrayLikeOrScalar, name: str | None = None, /
) -> np.dtype[np.generic[object]]:
    """Return the dtype of a dtype-like object, or of the array an array-like casts to."""
    try:
        return np.dtype(cast('_DTypeLike', obj))
    except TypeError:
        pass
    try:
        return np.asanyarray(obj).dtype
    except ValueError:
        return _cast_to_numpy(cast('_AnyArrayLikeOrScalar', obj), name=name).dtype


def _unsupported_error(
    array: npt.NDArray[np.generic[object]], required: str, name: str, /
) -> TypeError:
    """Return an error that names the dtype a check cannot use, or raise the one from a subclass."""
    if array.dtype.kind in 'biuf':
        raise  # noqa: PLE0704
    return TypeError(f'{name} must have {required}. Got dtype {_dtype_text(array.dtype)} instead.')


def _issubdtype(dtype: _DTypeLike, base: _DTypeLike, /) -> bool:
    """Wrap ``np.issubdtype``, whose parameters are typed as ``Any``."""
    return np.issubdtype(dtype, base)


def _is_floating(array: npt.NDArray[np.generic[object]], /) -> TypeIs[npt.NDArray[_Floating]]:
    """Return whether an array has a float64, float32 or float16 dtype."""
    return array.dtype.type in (np.float64, np.float32, np.float16)


def _is_integer(array: npt.NDArray[np.generic[object]], /) -> TypeIs[npt.NDArray[_Integer]]:
    """Return whether an array has a signed or unsigned integer dtype."""
    return array.dtype.kind in 'iu'


def _is_real(array: npt.NDArray[np.generic[object]], /) -> TypeIs[npt.NDArray[_Real]]:
    """Return whether an array has an integer, float64, float32 or float16 dtype."""
    return _is_integer(array) or _is_floating(array)


# fmt: off
@overload
def _is_ndim(array: np.ndarray[tuple[int, ...], np.dtype[_AnyScalarT]], ndim: Literal[0], /) -> TypeIs[_Array0D[_AnyScalarT]]: ...
@overload
def _is_ndim(array: np.ndarray[tuple[int, ...], np.dtype[_AnyScalarT]], ndim: Literal[1], /) -> TypeIs[_Array1D[_AnyScalarT]]: ...
@overload
def _is_ndim(array: np.ndarray[tuple[int, ...], np.dtype[_AnyScalarT]], ndim: Literal[2], /) -> TypeIs[_Array2D[_AnyScalarT]]: ...
@overload
def _is_ndim(array: np.ndarray[tuple[int, ...], np.dtype[_AnyScalarT]], ndim: Literal[3], /) -> TypeIs[_Array3D[_AnyScalarT]]: ...
@overload
def _is_ndim(array: npt.NDArray[_AnyScalarT], ndim: int, /) -> bool: ...
# fmt: on
def _is_ndim(array: npt.NDArray[_AnyScalarT], ndim: int, /) -> bool:
    """Return whether an array has the given number of dimensions."""
    return array.ndim == ndim


def _shape_of(array: _AnyArrayLikeOrScalar, name: str = 'Array', /) -> tuple[int, ...]:
    """Return the shape the input would have as an array, without copying it."""
    try:
        shape = np.shape(cast('npt.ArrayLike', array))
    except ValueError:
        return _cast_to_numpy(array, name=name).shape
    # Only a number or text is a scalar; anything else that NumPy reads as one is an object
    if not shape and not isinstance(array, (np.ndarray, np.generic, float, int, complex, str)):
        return _cast_to_numpy(array, name=name).shape
    return shape


if not TYPE_CHECKING:
    accelerate(
        globals(),
        [
            'check_subdtype',
            'check_real',
            'check_sorted',
            'check_unique',
            'check_finite',
            'check_integer',
            'check_nonnegative',
            'check_greater_than',
            'check_less_than',
            'check_range',
            'check_shape',
            'check_ndim',
            'check_number',
            'check_string',
            'check_sequence',
            'check_iterable',
            'check_instance',
            'check_type',
            'check_iterable_items',
            'check_contains',
            'check_length',
        ],
    )
