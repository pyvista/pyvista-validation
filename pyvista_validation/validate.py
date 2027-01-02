"""Functions that validate input and return a standard representation.

A ``validate`` function typically:

* Uses :py:mod:`~pyvista_validation.check` functions to
  check the type and/or value of input arguments.
* Applies (optional) constraints -- for example input or output must have a
  specific length, shape, type, data-type, etc.
* Accepts many different input types or values and standardizes the
  output as a single representation with known properties.

"""

from __future__ import annotations

from collections.abc import Mapping
import itertools
import math
import reprlib
import sys
from typing import TYPE_CHECKING
from typing import Literal
from typing import TypedDict
from typing import cast
from typing import overload
import warnings

import numpy as np

from pyvista_validation import _lazy_import
from pyvista_validation._accelerate import accelerate
from pyvista_validation._cast_array import _cast_to_numpy
from pyvista_validation._cast_array import _cast_to_tuple
from pyvista_validation._cast_array import _is_huge_int
from pyvista_validation._cast_array import _object_array_error
from pyvista_validation._cast_array import _to_tuple
from pyvista_validation._cast_array import _tolist
from pyvista_validation._conflicts import _can_broadcast
from pyvista_validation._conflicts import _conflict_message
from pyvista_validation._conflicts import _is_one_size
from pyvista_validation._conflicts import _Options
from pyvista_validation._messages import _got_first
from pyvista_validation._messages import _one_of
from pyvista_validation._messages import _shape_text
from pyvista_validation._messages import _value_text
from pyvista_validation.check import _FLOAT64_EXACT
from pyvista_validation.check import _base_dtype_error
from pyvista_validation.check import _dims
from pyvista_validation.check import _dtype_of
from pyvista_validation.check import _issubdtype
from pyvista_validation.check import _range_bounds
from pyvista_validation.check import _size
from pyvista_validation.check import _sizes
from pyvista_validation.check import _validate_shape_value
from pyvista_validation.check import check_contains
from pyvista_validation.check import check_finite
from pyvista_validation.check import check_greater_than
from pyvista_validation.check import check_integer
from pyvista_validation.check import check_length
from pyvista_validation.check import check_ndim
from pyvista_validation.check import check_nonnegative
from pyvista_validation.check import check_range
from pyvista_validation.check import check_real
from pyvista_validation.check import check_shape
from pyvista_validation.check import check_sorted
from pyvista_validation.check import check_string
from pyvista_validation.check import check_subdtype
from pyvista_validation.check import check_unique

if sys.version_info >= (3, 13):
    from typing import TypeVar
else:
    # Type variable defaults (PEP 696) reached the standard library in 3.13.
    from typing_extensions import TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from typing import Any
    from typing import Never
    from typing import TypeAlias

    import numpy.typing as npt
    from typing_extensions import Unpack

    from pyvista_validation._cast_array import _AnyScalarInT
    from pyvista_validation._cast_array import _ScalarT
    from pyvista_validation._typing import ArrayLikeInt
    from pyvista_validation._typing import MatrixLikeFloat
    from pyvista_validation._typing import RotationLike
    from pyvista_validation._typing import TransformLike
    from pyvista_validation._typing import VectorLikeFloat
    from pyvista_validation._typing import VectorLikeInt
    from pyvista_validation._typing import _AnyArrayLikeOrScalar
    from pyvista_validation._typing import _AnyDType
    from pyvista_validation._typing import _AnyNumeric
    from pyvista_validation._typing import _AnyScalar
    from pyvista_validation._typing import _Array1D
    from pyvista_validation._typing import _Array2D
    from pyvista_validation._typing import _ArrayLikeOf
    from pyvista_validation._typing import _ArrayLikeOrScalar
    from pyvista_validation._typing import _DTypeLike
    from pyvista_validation._typing import _EmptyList
    from pyvista_validation._typing import _Floating
    from pyvista_validation._typing import _Integer
    from pyvista_validation._typing import _NestedBool
    from pyvista_validation._typing import _NestedFloat
    from pyvista_validation._typing import _NestedInt
    from pyvista_validation._typing import _NestedStr
    from pyvista_validation._typing import _Real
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

    from .check import _ShapeLike

    # The smallest and largest value of an integer dtype, then the nearest floats outside them
    _Limits: TypeAlias = tuple[int, int]

    # Everything a validate function can return, by function, for calls whose output mode
    # is not known statically.
    _ArrayOut: TypeAlias = npt.NDArray[_Scalar] | _ToList | _ToTuple
    _NumberOut: TypeAlias = bool | int | float | npt.NDArray[_Scalar]
    _DataRangeOut: TypeAlias = (
        _Array1D[_Scalar]
        | list[bool]
        | list[int]
        | list[float]
        | tuple[bool, bool]
        | tuple[int, int]
        | tuple[float, float]
    )
    _ArrayNx3Out: TypeAlias = (
        _Array2D[_Scalar]
        | list[list[bool]]
        | list[list[int]]
        | list[list[float]]
        | tuple[tuple[bool, bool, bool], ...]
        | tuple[tuple[int, int, int], ...]
        | tuple[tuple[float, float, float], ...]
    )
    _ArrayNOut: TypeAlias = (
        _Array1D[_Scalar]
        | list[bool]
        | list[int]
        | list[float]
        | tuple[bool, ...]
        | tuple[int, ...]
        | tuple[float, ...]
    )
    _ArrayNUnsignedOut: TypeAlias = _Array1D[_Integer] | list[int] | tuple[int, ...]
    _Array3Out: TypeAlias = (
        _Array1D[_Scalar]
        | list[bool]
        | list[int]
        | list[float]
        | tuple[bool, bool, bool]
        | tuple[int, int, int]
        | tuple[float, float, float]
    )
    _DimensionalityOut: TypeAlias = bool | int | float | npt.NDArray[_Scalar]
    # The same, once text is admitted with must_be_real=False.
    _AnyArrayOut: TypeAlias = npt.NDArray[_AnyDType] | _ToAnyList | _ToAnyTuple
    _DataRangeAnyOut: TypeAlias = (
        _Array1D[_AnyDType]
        | list[bool]
        | list[int]
        | list[float]
        | list[str]
        | tuple[bool, bool]
        | tuple[int, int]
        | tuple[float, float]
        | tuple[str, str]
    )
    _ArrayNx3AnyOut: TypeAlias = (
        _Array2D[_AnyDType]
        | list[list[bool]]
        | list[list[int]]
        | list[list[float]]
        | list[list[str]]
        | tuple[tuple[bool, bool, bool], ...]
        | tuple[tuple[int, int, int], ...]
        | tuple[tuple[float, float, float], ...]
        | tuple[tuple[str, str, str], ...]
    )
    _ArrayNAnyOut: TypeAlias = (
        _Array1D[_AnyDType]
        | list[bool]
        | list[int]
        | list[float]
        | list[str]
        | tuple[bool, ...]
        | tuple[int, ...]
        | tuple[float, ...]
        | tuple[str, ...]
    )
    _Array3AnyOut: TypeAlias = (
        _Array1D[_AnyDType]
        | list[bool]
        | list[int]
        | list[float]
        | list[str]
        | tuple[bool, bool, bool]
        | tuple[int, int, int]
        | tuple[float, float, float]
        | tuple[str, str, str]
    )
    # A 2-D float array, which is what NumPy's typed linear algebra operates on.
    _Matrix: TypeAlias = np.ndarray[tuple[int, int], np.dtype[np.float64]]

# For validate_arrayN_unsigned, whose dtype_out must be an integer type.
_IntegerT = TypeVar('_IntegerT', bound='_Integer', default='_Integer')
# For validate_transform4x4, which keeps a floating dtype.
_FloatingT = TypeVar('_FloatingT', bound='np.floating')
# For the overloads that keep the input's dtype; a boolean array raises unless must_be_real=False.
_NumericT = TypeVar('_NumericT', bound='_AnyNumeric', default='_Real')


class _SortedKwargs(TypedDict, total=False):
    """Keyword arguments for ``check_sorted``, passed through ``must_be_sorted``."""

    ascending: bool
    strict: bool
    axis: int | None


# The keyword arguments of validate_array, grouped so each validate function can declare the
# subset it accepts; the ones it sets itself are left out and rejected statically.
class _CheckKwargs(TypedDict, total=False):
    """Checks every validate function accepts."""

    must_have_dtype: _DTypeLike | None
    must_have_length: int | VectorLikeInt | None
    must_have_min_length: int | None
    must_have_max_length: int | None
    must_be_finite: bool
    must_be_unique: bool
    must_be_in_range: VectorLikeFloat | None
    strict_lower_bound: bool
    strict_upper_bound: bool
    as_any: bool
    copy: bool
    name: str


class _NonnegativeKwargs(TypedDict, total=False):
    """The ``must_be_nonnegative`` check."""

    must_be_nonnegative: bool


class _IntegerKwargs(TypedDict, total=False):
    """The ``must_be_integer`` check."""

    must_be_integer: bool


class _SortedCheckKwargs(TypedDict, total=False):
    """The ``must_be_sorted`` check."""

    must_be_sorted: bool | _SortedKwargs


class _NdimKwargs(TypedDict, total=False):
    """The ``must_have_ndim`` check."""

    must_have_ndim: int | VectorLikeInt | None


class _ShapeKwargs(TypedDict, total=False):
    """The ``must_have_shape`` check."""

    must_have_shape: _ShapeLike | list[_ShapeLike] | None


class _ReshapeKwargs(TypedDict, total=False):
    """The ``reshape_to`` option."""

    reshape_to: int | tuple[int, ...] | None


class _BroadcastKwargs(TypedDict, total=False):
    """The ``broadcast_to`` option."""

    broadcast_to: int | tuple[int, ...] | None


class _OutputKwargs(TypedDict, total=False):
    """The options that select the output type."""

    dtype_out: _DTypeLike | None
    to_list: bool
    to_tuple: bool


class _RealKwargs(TypedDict, total=False):
    """The option that decides whether booleans and text are accepted."""

    must_be_real: bool


class _ArrayKwargs(
    _CheckKwargs,
    _NonnegativeKwargs,
    _IntegerKwargs,
    _SortedCheckKwargs,
    _NdimKwargs,
    _ShapeKwargs,
    _ReshapeKwargs,
    _BroadcastKwargs,
    total=False,
):
    """Keyword arguments of ``validate_array`` other than the output options."""


class _FlatKwargs(
    _CheckKwargs,
    _NonnegativeKwargs,
    _IntegerKwargs,
    _SortedCheckKwargs,
    _ShapeKwargs,
    _ReshapeKwargs,
    _BroadcastKwargs,
    total=False,
):
    """Every check except ``must_have_ndim``, which the one-dimensional overloads name."""


class _FixedKwargs(
    _CheckKwargs,
    _NonnegativeKwargs,
    _IntegerKwargs,
    _SortedCheckKwargs,
    _NdimKwargs,
    total=False,
):
    """Every check that leaves the shape as the length overloads name it."""


class _AllKwargs(_ArrayKwargs, _OutputKwargs, _RealKwargs, total=False):
    """Every keyword argument of ``validate_array``."""


class _NumberKwargs(
    _CheckKwargs,
    _NonnegativeKwargs,
    _IntegerKwargs,
    _SortedCheckKwargs,
    _NdimKwargs,
    total=False,
):
    """Keyword arguments ``validate_number`` forwards."""


class _DataRangeKwargs(
    _CheckKwargs,
    _NonnegativeKwargs,
    _IntegerKwargs,
    _NdimKwargs,
    total=False,
):
    """Keyword arguments ``validate_data_range`` forwards."""


class _ArrayNKwargs(
    _CheckKwargs,
    _NonnegativeKwargs,
    _IntegerKwargs,
    _SortedCheckKwargs,
    _NdimKwargs,
    total=False,
):
    """Keyword arguments ``validate_arrayN`` forwards."""


class _ArrayNx3Kwargs(
    _CheckKwargs,
    _NonnegativeKwargs,
    _IntegerKwargs,
    _SortedCheckKwargs,
    _NdimKwargs,
    total=False,
):
    """Keyword arguments ``validate_arrayNx3`` forwards."""


class _ArrayNKwargsAll(_ArrayNKwargs, _OutputKwargs, _RealKwargs, total=False):
    """Every keyword argument of ``validate_arrayN``."""


class _ArrayNUnsignedKwargs(
    _CheckKwargs,
    _SortedCheckKwargs,
    _NdimKwargs,
    total=False,
):
    """Keyword arguments ``validate_arrayN_unsigned`` forwards."""


class _Array3Kwargs(
    _CheckKwargs,
    _NonnegativeKwargs,
    _IntegerKwargs,
    _SortedCheckKwargs,
    _NdimKwargs,
    total=False,
):
    """Keyword arguments ``validate_array3`` forwards."""


class _DimensionalityKwargs(
    _CheckKwargs,
    _NonnegativeKwargs,
    _IntegerKwargs,
    _SortedCheckKwargs,
    _NdimKwargs,
    total=False,
):
    """Keyword arguments ``validate_dimensionality`` forwards."""


# fmt: off
@overload  # type: ignore[performance-limit]
def validate_array(arr: npt.NDArray[_NumericT] | _NumericT, /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _EmptyList, /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.float64]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: bool | _NestedBool, /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: int | _NestedInt, /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.int64]: ...
@overload
def validate_array(arr: float | _NestedFloat, /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.float64]: ...
@overload
def validate_array(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr, /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.str_]: ...
@overload
def validate_array(arr: npt.NDArray[_NumericT] | Sequence[_NumericT] | Sequence[Sequence[_NumericT]] | Sequence[npt.NDArray[_NumericT]] | Sequence[Sequence[npt.NDArray[_NumericT]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: int | np.integer | _ArrayLikeOf[int, np.integer], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.integer]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: int | np.integer | np.bool_ | ArrayLikeInt, /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.integer | np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[_ScalarT], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[_ScalarT]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[bool], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[int], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.int64]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[float], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[np.float64]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[_Scalar]: ...
@overload
def validate_array(arr: _AnyArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> npt.NDArray[_AnyScalar]: ...
@overload
def validate_array(arr: _EmptyList, /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToListFloat: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> list[bool]: ...
@overload
def validate_array(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> list[bool]: ...
@overload
def validate_array(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToListBool: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> list[int]: ...
@overload
def validate_array(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> list[int]: ...
@overload
def validate_array(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToListInt: ...
@overload
def validate_array(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> list[float]: ...
@overload
def validate_array(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> list[float]: ...
@overload
def validate_array(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToListFloat: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> list[str]: ...
@overload
def validate_array(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> list[str]: ...
@overload
def validate_array(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToListStr: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> list[bool]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> list[bool]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToListBool: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> list[int]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> list[int]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToListInt: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> list[float]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> list[float]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToListFloat: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> list[bool] | list[int] | list[float]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> list[bool] | list[int] | list[float]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToList: ...
@overload
def validate_array(arr: _AnyArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayKwargs]) -> _ToAnyList: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _EmptyList, /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToTupleFloat: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[2], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[bool, bool]: ...
@overload
def validate_array(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[3], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[bool, bool, bool]: ...
@overload
def validate_array(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[bool, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> tuple[bool, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[np.bool_] | np.bool_ | bool | _NestedBool | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToTupleBool: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[2], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[int, int]: ...
@overload
def validate_array(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[3], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[int, int, int]: ...
@overload
def validate_array(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[int, ...]: ...
@overload
def validate_array(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> tuple[int, ...]: ...
@overload
def validate_array(arr: npt.NDArray[_Integer] | _Integer | int | _NestedInt | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToTupleInt: ...
@overload
def validate_array(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[2], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[float, float]: ...
@overload
def validate_array(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[3], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[float, float, float]: ...
@overload
def validate_array(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[float, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> tuple[float, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[_Floating] | _Floating | float | _NestedFloat | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToTupleFloat: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[2], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[str, str]: ...
@overload
def validate_array(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[3], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[str, str, str]: ...
@overload
def validate_array(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[str, ...]: ...
@overload
def validate_array(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> tuple[str, ...]: ...
@overload
def validate_array(arr: npt.NDArray[np.str_] | np.str_ | str | _NestedStr | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToTupleStr: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[2], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[bool, bool]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[3], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[bool, bool, bool]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[bool, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> tuple[bool, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToTupleBool: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[2], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[int, int]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[3], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[int, int, int]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[int, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> tuple[int, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToTupleInt: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[2], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[float, float]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[3], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[float, float, float]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[float, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> tuple[float, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToTupleFloat: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[2], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[bool, bool] | tuple[int, int] | tuple[float, float]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: Literal[3], reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[bool, bool, bool] | tuple[int, int, int] | tuple[float, float, float]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_shape: int, reshape_to: None = None, broadcast_to: None = None, **kwargs: Unpack[_FixedKwargs]) -> tuple[bool, ...] | tuple[int, ...] | tuple[float, ...]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], must_have_ndim: Literal[1], **kwargs: Unpack[_FlatKwargs]) -> tuple[bool, ...] | tuple[int, ...] | tuple[float, ...]: ...
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToTuple: ...
@overload
def validate_array(arr: _AnyArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayKwargs]) -> _ToAnyTuple: ...  # type: ignore[overload-overlap]
@overload
def validate_array(arr: _ArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_ArrayKwargs]) -> _ArrayOut: ...
@overload
def validate_array(arr: _AnyArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_ArrayKwargs]) -> _AnyArrayOut: ...
# fmt: on
def validate_array(
    arr: _AnyArrayLikeOrScalar,
    /,
    *,
    must_have_shape: _ShapeLike | list[_ShapeLike] | None = None,
    must_have_ndim: int | VectorLikeInt | None = None,
    must_have_dtype: _DTypeLike | None = None,
    must_have_length: int | VectorLikeInt | None = None,
    must_have_min_length: int | None = None,
    must_have_max_length: int | None = None,
    must_be_nonnegative: bool = False,
    must_be_finite: bool = False,
    must_be_real: bool = True,
    must_be_integer: bool = False,
    must_be_sorted: bool | _SortedKwargs = False,
    must_be_unique: bool = False,
    must_be_in_range: VectorLikeFloat | None = None,
    strict_lower_bound: bool = False,
    strict_upper_bound: bool = False,
    reshape_to: int | tuple[int, ...] | None = None,
    broadcast_to: int | tuple[int, ...] | None = None,
    dtype_out: _DTypeLike | None = None,
    as_any: bool = True,
    copy: bool = False,
    to_list: bool = False,
    to_tuple: bool = False,
    name: str = 'Array',
) -> _AnyArrayOut:
    """Check and validate a numeric array meets specific requirements.

    Validate an array to ensure it is numeric, has a specific shape,
    data-type, and/or has values that meet specific
    requirements such as being sorted, integer-like, or finite.

    The array's output can also be reshaped or broadcast, cast as a
    nested tuple or list array, or cast to a specific data type.

    See Also
    --------
    validate_number
        Specialized function for single numbers.

    validate_array3
        Specialized function for 3-element arrays.

    validate_arrayN
        Specialized function for one-dimensional arrays.

    validate_arrayNx3
        Specialized function for Nx3 dimensional arrays.

    validate_data_range
        Specialized function for data ranges.

    Parameters
    ----------
    arr : array_like
        Array to be validated, in any form that can be converted to
        a :class:`np.ndarray`. This includes lists, lists of tuples, tuples,
        tuples of tuples, tuples of lists and ``ndarrays``.

    must_have_shape : int | tuple[int, ...] | list[int, tuple[int, ...]], optional
        :func:`Check <pyvista_validation.check.check_shape>`
        if the array has a specific shape. Specify a single shape
        or a ``list`` of any allowable shapes. If an integer, the array must
        be 1-dimensional with that length. Use a value of ``-1`` for any
        dimension where its size is allowed to vary. Use ``()`` to allow
        scalar values (that is, 0-dimensional). Set to ``None`` if the array
        can have any shape (default).

    must_have_ndim : int | VectorLikeInt, optional
        :func:`Check <pyvista_validation.check.check_ndim>` if
        the array has the specified number of dimensions. Specify a
        single dimension or a sequence of allowable dimensions. If a
        sequence, the array must have at least one of the specified
        number of dimensions.

    must_have_dtype : DTypeLike | list[DTypeLike, ...], optional
        :func:`Check <pyvista_validation.check.check_subdtype>`
        if the array's data-type has the given ``dtype``. Specify a
        :class:`np.dtype` object or dtype-like base class which the
        array's data must be a subtype of. If a ``list``, the array's data
        must be a subtype of at least one of the specified ``dtypes``.

    must_have_length : int | VectorLikeInt, optional
        :func:`Check <pyvista_validation.check.check_length>`
        if the array has the given length. If multiple values are given,
        the array's length must match one of the values.

        .. note ::

            The length is that of the array after it is reshaped with
            ``reshape_to`` and broadcast with ``broadcast_to``. A scalar
            counts as length 1.

    must_have_min_length : int, optional
        :func:`Check <pyvista_validation.check.check_length>`
        if the array's length is this value or greater.

    must_have_max_length : int, optional
        :func:`Check <pyvista_validation.check.check_length>`
        if the array' length is this value or less.

    must_be_nonnegative : bool, default: False
        :func:`Check <pyvista_validation.check.check_nonnegative>`
        if all elements of the array are nonnegative.

    must_be_finite : bool, default: False
        :func:`Check <pyvista_validation.check.check_finite>`
        if all elements of the array are finite, that is, not ``infinity``
        and not Not a Number (``NaN``).

    must_be_real : bool, default: True
        :func:`Check <pyvista_validation.check.check_real>`
        if the array has real numbers, that is, its data type is integer or
        floating. Boolean, text and complex arrays are rejected; pass ``False``
        to accept them. To reject only booleans, use ``must_have_dtype=np.number``.

    must_be_integer : bool, default: False
        :func:`Check <pyvista_validation.check.check_integer>`
        if the array's values are integer-like (that is, that
        ``np.all(arr, np.floor(arr))``).

    must_be_sorted : bool | dict, default: False
        :func:`Check <pyvista_validation.check.check_sorted>`
        if the array's values are sorted. If ``True``, the check is
        performed with default parameters:

        * ``ascending=True``: the array must be sorted in ascending order
        * ``strict=False``: sequential elements with the same value are allowed
        * ``axis=-1``: the sorting is checked along the array's last axis

        To check for descending order, enforce strict ordering, or to check
        along a different axis, use a ``dict`` with keyword arguments that
        will be passed to ``check_sorted``. An empty ``dict`` is the same as
        ``True``.

    must_be_unique : bool, default: False
        :func:`Check <pyvista_validation.check.check_unique>`
        if the array's values are all different. ``NaN`` values are equal
        to each other.

    must_be_in_range : VectorLikeFloat, optional
        :func:`Check <pyvista_validation.check.check_range>`
        if the array's values are all within a specific range. Range
        must be array-like with two elements specifying the minimum and
        maximum data values allowed, respectively. By default, the range
        endpoints are inclusive, that is, values must be >= minimum and <=
        maximum. Use ``strict_lower_bound`` and/or ``strict_upper_bound``
        to further restrict the allowable range.

        ..note ::

            Use ``np.inf`` to check for open intervals, e.g.:

            * ``[-np.inf, upper_bound]`` to check if values are less
              than (or equal to)  ``upper_bound``
            * ``[lower_bound, np.inf]`` to check if values are greater
              than (or equal to) ``lower_bound``

    strict_lower_bound : bool, default: False
        Enforce a strict lower bound for the range specified by
        ``must_be_in_range``, that is, array values must be strictly greater
        than the specified minimum.

    strict_upper_bound : bool, default: False
        Enforce a strict upper bound for the range specified by
        ``must_be_in_range``, that is, array values must be strictly less
        than the specified maximum.

    reshape_to : int | tuple[int, ...], optional
        Reshape the output array to a new shape with :func:`np.reshape`.
        The shape should be compatible with the original shape. If an
        integer, then the result will be a 1-D array of that length. One
        shape dimension can be -1. A ``ValueError`` is raised for an array
        subclass that cannot have the shape, such as ``np.matrix``.

    broadcast_to : int | tuple[int, ...], optional
        Broadcast the array with :func:`np.broadcast_to` to a
        read-only view with the specified shape. Broadcasting is done
        after reshaping (if ``reshape_to`` is not ``None``).

    dtype_out : DTypeLike, optional
        Set the data-type of the returned array. By default, the
        ``dtype`` is inferred from the input data. Real values that an
        integer type cannot hold, including NaN and fractional values,
        raise a ``ValueError``. With ``to_list`` or ``to_tuple`` and either
        no ``dtype_out`` or the builtin ``int``, a single integer beyond 64
        bits and a sequence of integers that no one integer type holds are
        returned unchanged. Value checks on such a sequence compare the
        ``float64`` values NumPy reads.

    as_any : bool, default: True
        Allow subclasses of ``np.ndarray`` to pass through. Otherwise, a
        subclass is returned as a base ``np.ndarray`` view of the same data.

    copy : bool, default: False
        If ``True``, the returned array shares no memory with the input. A new
        array is always made from a sequence, and one may also be made to satisfy
        ``dtype_out``.

    to_list : bool, default: False
        Return the validated array as a ``list`` or nested ``list``. Scalar
        values are always returned as a ``Number``  (that is, ``int`` or ``float``).
        Has no effect if ``to_tuple=True``.

    to_tuple : bool, default: False
        Return the validated array as a ``tuple`` or nested ``tuple``. Scalar
        values are always returned as a ``Number``  (that is, ``int`` or ``float``).

    name : str, default: "Array"
        Variable name to use in the error messages if any of the
        validation checks fail.

    Returns
    -------
    array_like
        Validated array. Returned object is:

        * an instance of ``np.ndarray`` (default), or
        * a nested ``list`` (if ``to_list=True``), or
        * a nested ``tuple`` (if ``to_tuple=True``), or
        * a ``Number`` (that is, ``int`` or ``float``) if the input is a scalar.

    Examples
    --------
    Validate a one-dimensional array has at least length two, is
    monotonically increasing (that is, has strict ascending order), and
    is within some range.

    >>> from pyvista_validation import validate_array
    >>> array_in = (1, 2, 3, 5, 8, 13)
    >>> rng = (0, 20)
    >>> validate_array(
    ...     array_in,
    ...     must_have_shape=(-1),
    ...     must_have_min_length=2,
    ...     must_be_sorted=dict(strict=True),
    ...     must_be_in_range=rng,
    ... )
    array([ 1,  2,  3,  5,  8, 13])

    """
    arr_out = _cast_to_numpy(arr, as_any=as_any, copy=copy, name=name)

    # Check the dtype that is asked for first, which says more than that it is real
    if must_have_dtype is not None:
        try:
            check_subdtype(arr_out, must_have_dtype, name=name)
        except TypeError as failed:
            if str(failed).startswith('base_dtype'):
                raise _base_dtype_error(must_have_dtype, 'must_have_dtype') or failed from None
            raise
    if must_be_real:
        try:
            check_real(arr_out, name=name)
        except TypeError as failed:
            raise _real_dtype_error(must_have_dtype) or failed from None

    try:
        # Check the shape
        if must_have_ndim is not None:
            if type(must_have_ndim) is not int:
                _sizes(must_have_ndim, 'must_have_ndim')
            check_ndim(arr_out, ndim=must_have_ndim, name=name)
        if must_have_shape is not None:
            if type(must_have_shape) not in (int, tuple, list):
                _dims(must_have_shape, 'must_have_shape')
            check_shape(arr_out, must_have_shape, name=name)

        # Do reshape _after_ checking shape to prevent unexpected reshaping
        if reshape_to is not None:
            reshape_to = _dims(reshape_to, 'reshape_to')
            if arr_out.shape != reshape_to and _changes_shape(arr_out.shape, reshape_to):
                arr_out = _reshape(arr_out, reshape_to, name)
        if broadcast_to is not None:
            broadcast_to = _dims(broadcast_to, 'broadcast_to')
            if arr_out.shape != broadcast_to:
                arr_out = _broadcast(arr_out, broadcast_to, name)

        # Check length _after_ reshaping otherwise length may be wrong
        if (
            must_have_length is not None
            or must_have_min_length is not None
            or must_have_max_length is not None
        ):
            if must_have_length is not None and type(must_have_length) is not int:
                _sizes(must_have_length, 'must_have_length')
            if must_have_min_length is not None and type(must_have_min_length) is not int:
                _size(must_have_min_length, 'must_have_min_length')
            if must_have_max_length is not None and type(must_have_max_length) is not int:
                _size(must_have_max_length, 'must_have_max_length')
            check_length(
                arr_out,
                exact_length=must_have_length,
                min_length=must_have_min_length,
                max_length=must_have_max_length,
                allow_scalar=True,
                name=name,
            )
    except (TypeError, ValueError):
        # Options that are invalid, or that no array can meet, are not the fault of this one
        caller = sys._getframe().f_back
        error = _shape_option_error(
            shape_is_fixed=caller is not None and caller.f_code.co_filename == __file__,
            must_have_ndim=must_have_ndim,
            must_have_shape=must_have_shape,
            reshape_to=reshape_to,
            broadcast_to=broadcast_to,
            must_have_length=must_have_length,
            must_have_min_length=must_have_min_length,
            must_have_max_length=must_have_max_length,
        )
        if error is not None:
            raise error from None
        raise

    # Check data values. These checks are for numbers, which the cast states; NumPy raises for
    # anything else.
    numeric = cast('npt.NDArray[_Scalar]', arr_out)
    # Check finite first so NaN and Inf are reported as such, and before setting dtype since
    # dtype change can fail with inf
    if must_be_finite:
        check_finite(numeric, name=name)
    if must_be_nonnegative:
        check_nonnegative(numeric, name=name)
    whole = None
    if must_be_integer:
        # A float array that casts unchanged to an integer dtype_out holds whole numbers
        if (
            type(arr_out) is np.ndarray
            and numeric.dtype.kind == 'f'
            and dtype_out is not None
            and dtype_out is not float
            and (dtype_out is int or _integer_limits(dtype_out) is not None)
        ):
            whole = _astype_same_value(arr_out, dtype_out)
        if whole is None:
            check_integer(numeric, strict=False, name=name)
    if must_be_in_range is not None:
        try:
            check_range(
                cast('int', arr) if _is_huge_int(arr) else numeric,
                must_be_in_range,
                strict_lower=strict_lower_bound,
                strict_upper=strict_upper_bound,
                name=name,
            )
        except (TypeError, ValueError) as failed:
            # The range is valid once the values are compared with it
            if not str(failed).startswith(f'{name} values must'):
                raise _range_error(must_be_in_range) or failed from None
            raise
    if must_be_sorted is not None and must_be_sorted is not False:  # type: ignore[redundant-expr]
        if isinstance(must_be_sorted, Mapping):
            unknown = [key for key in must_be_sorted if key not in _SORTED_OPTIONS]
            if unknown:
                msg = (
                    "must_be_sorted can only have the keys 'ascending', 'strict' and 'axis'. "
                    f'Got {reprlib.repr(unknown[0])} instead.'
                )
                raise TypeError(msg)
            check_sorted(arr_out, **must_be_sorted, name=name)
        elif not isinstance(must_be_sorted, (bool, np.bool_)):
            msg = (  # type: ignore[unreachable]
                'must_be_sorted must be a bool or a dict of keyword arguments for check_sorted. '
                f'Got {type(must_be_sorted)} instead.'
            )
            raise TypeError(msg)
        elif must_be_sorted:
            check_sorted(arr_out, name=name)
    if must_be_unique:
        check_unique(arr_out, name=name)

    # Process output
    invalid = _dtype_out_error(dtype_out) if _is_huge_int(arr) else None
    if invalid is not None:
        raise invalid
    if _is_huge_int(arr) and (dtype_out is None or not _issubdtype(dtype_out, np.floating)):
        # No integer array holds the value: only a list or tuple returns it unchanged
        if not (dtype_out is None or dtype_out is int) or not (to_tuple or to_list):
            raise _object_array_error(arr, name)
        listed: object = np.full(arr_out.shape, arr, dtype=object).tolist()
        return cast('_AnyArrayOut', _to_tuple(listed) if to_tuple else listed)
    integers = None
    # NumPy reads integers as floats beside a float or a negative number
    if isinstance(arr, (list, tuple)) and arr and arr_out.dtype.char == 'd':
        if (to_tuple or to_list) and (dtype_out is None or dtype_out is int):
            exact = None if type(arr[0]) is float else _exact_integers(arr, arr_out, reshape_to)
            if exact is not None:
                return cast('_AnyArrayOut', _to_tuple(exact) if to_tuple else exact)
        limits = None if dtype_out is None else _integer_limits(dtype_out)
        if limits is not None:
            integers = _reread_integers(arr, arr_out, limits, dtype_out, reshape_to)
    if integers is not None:
        arr_out = integers
    # A list or tuple of an unsigned array already holds Python ints
    elif dtype_out is not None and not (
        dtype_out is int and arr_out.dtype.kind == 'u' and (to_tuple or to_list)
    ):
        if whole is not None:
            arr_out = whole
        elif (
            dtype_out is not float
            and arr_out.dtype.kind in 'fiu'
            and (dtype_out is int or _integer_limits(dtype_out) is not None)
        ):
            arr_out = _astype_integer(arr_out, dtype_out, name, arr)
        else:
            # Copy was done earlier, so don't do it again here
            try:
                arr_out = _astype(arr_out, dtype_out)
            except TypeError as failed:
                raise _dtype_out_error(dtype_out) or failed from None
    if to_tuple:
        return _cast_to_tuple(arr_out)
    if to_list:
        return _tolist(arr_out)
    return arr_out


# fmt: off
@overload
def validate_axes(*axes: VectorLikeFloat | MatrixLikeFloat, normalize: Literal[True] = ..., must_be_orthogonal: bool = ..., must_have_orientation: Literal['right', 'left'] | None = ..., name: str = ...) -> _Array2D[np.float64]: ...
@overload
def validate_axes(*axes: VectorLikeFloat | MatrixLikeFloat, normalize: Literal[False], must_be_orthogonal: bool = ..., must_have_orientation: Literal['right', 'left'] | None = ..., name: str = ...) -> _Array2D[_Scalar]: ...
@overload
def validate_axes(*axes: VectorLikeFloat | MatrixLikeFloat, normalize: bool = ..., must_be_orthogonal: bool = ..., must_have_orientation: Literal['right', 'left'] | None = ..., name: str = ...) -> _Array2D[_Scalar]: ...
# fmt: on
def validate_axes(
    *axes: VectorLikeFloat | MatrixLikeFloat,
    normalize: bool = True,
    must_be_orthogonal: bool = True,
    must_have_orientation: Literal['right', 'left'] | None = 'right',
    name: str = 'Axes',
) -> _Array2D[_Scalar]:
    """Validate 3D axes vectors.

    By default, the axes are normalized and checked to ensure they are orthogonal and
    have a right-handed orientation.

    Parameters
    ----------
    *axes : VectorLikeFloat | MatrixLikeFloat
        Axes to be validated. Axes may be specified as a single argument of a 3x3
        array of row vectors or as separate arguments for each 3-element axis vector.
        If only two vectors are given and ``must_have_orientation`` is not ``None``,
        the third vector is automatically calculated as the cross-product of the
        two vectors such that the axes have the correct orientation.

    normalize : bool, default: True
        If ``True``, the axes vectors are individually normalized to each have a norm
        of 1.

    must_be_orthogonal : bool, default: True
        Check if the axes are orthogonal. If ``True``, the cross product between any
        two axes vectors must be parallel to the third.

    must_have_orientation : str, default: 'right'
        Check if the axes have a specific orientation. If ``right``, the
        cross-product of the first axis vector with the second must have a positive
        direction. If ``left``, the direction must be negative. If ``None``, the
        orientation is not checked.

    name : str, default: "Axes"
        Variable name to use in the error messages if any of the
        validation checks fail.

    Returns
    -------
    np.ndarray
        Validated 3x3 axes array of row vectors.

    Examples
    --------
    Validate an axes array.

    >>> import numpy as np
    >>> from pyvista_validation import validate_axes
    >>> validate_axes(np.eye(3))
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])

    Validate individual axes vectors as a 3x3 array.

    >>> validate_axes([1, 0, 0], [0, 1, 0], [0, 0, 1])
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])

    Create a validated left-handed axes array from two vectors.

    >>> validate_axes([1, 0, 0], [0, 1, 0], must_have_orientation='left')
    array([[ 1.,  0.,  0.],
           [ 0.,  1.,  0.],
           [ 0.,  0., -1.]])

    """
    check_length(axes, exact_length=[1, 2, 3], name=f'{name} arguments')
    if must_have_orientation is not None:
        check_contains(
            ['right', 'left'],
            must_contain=must_have_orientation,
            name=f'{name} orientation',
        )
    elif len(axes) == 2:
        msg = f'{name} orientation must be specified when only two vectors are given.'
        raise ValueError(msg)

    # Validate axes array
    axes_array: npt.NDArray[_Scalar]
    if len(axes) == 1:
        axes_array = validate_array(axes[0], must_have_shape=(3, 3), name=name)
    else:
        vectors = np.zeros((3, 3))
        for i, axis in enumerate(axes):
            vectors[i] = validate_array3(axis, must_be_finite=True, name=f'{name} Vector[{i}]')
        if len(axes) == 2:
            rows = vectors[:2] if must_have_orientation == 'right' else vectors[1::-1]
            first, second = _scale_rows(rows)
            third = np.cross(first, second)
            # Two parallel vectors have no third axis; zero vectors are reported below
            if not third.any() and first.any() and second.any():
                msg = f'{name} cannot be parallel.'
                raise ValueError(msg)
            if not normalize:
                # A product beyond float64 is reported by the finite check below
                with np.errstate(over='ignore', invalid='ignore'):
                    third = np.cross(rows[0], rows[1])
            vectors[2] = third
        axes_array = vectors
    check_finite(axes_array, name=name)

    # The checks below are done in floating point; the input dtype is kept for the output
    matrix = axes_array.astype(np.float64, copy=False).reshape((3, 3))
    scaled = _scale_rows(matrix)
    if (scaled == 0).all(axis=1).any():
        msg = f'{name} cannot be zeros.'
        raise ValueError(msg)

    # Normalize axes for dot and cross product calcs
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    axes_norm: _Matrix = scaled / norms
    norm0, norm1, norm2 = axes_norm
    # Parallel and antiparallel unit vectors have a dot product of magnitude one
    pairs = ((norm0, norm1), (norm0, norm2), (norm1, norm2))
    if any(np.isclose(abs(first @ second), 1) for first, second in pairs):
        msg = f'{name} cannot be parallel.'
        raise ValueError(msg)
    cross_0_1 = np.cross(norm0, norm1)
    cross_1_2 = np.cross(norm1, norm2)

    if must_be_orthogonal and not (
        (np.allclose(cross_0_1, norm2) or np.allclose(cross_0_1, -norm2))
        and (np.allclose(cross_1_2, norm0) or np.allclose(cross_1_2, -norm0))
    ):
        msg = f'{name} are not orthogonal.'
        raise ValueError(msg)

    # Check orientation
    # Note: this check is skipped for two vectors since the third axis is
    # computed from the first two, and this check is only relevant for the
    # non-orthogonal case
    if must_have_orientation:
        dot = cross_0_1 @ norm2
        if must_have_orientation == 'right' and dot < 0:
            msg = f'{name} do not have a right-handed orientation.'
            raise ValueError(msg)
        if must_have_orientation == 'left' and dot > 0:
            msg = f'{name} do not have a left-handed orientation.'
            raise ValueError(msg)

    if normalize:
        return axes_norm
    return axes_array


def _scale_rows(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Scale each row by a power of two so its largest magnitude is in [0.5, 1)."""
    largest = np.abs(np.asarray(matrix)).max(axis=1, keepdims=True)
    return np.ldexp(matrix, -np.frexp(largest)[1])


# fmt: off
@overload
def validate_rotation(rotation: npt.NDArray[_AnyScalarInT], must_have_handedness: Literal['right', 'left'] | None = ..., *, tolerance: float = ..., name: str = ...) -> _Array2D[_AnyScalarInT]: ...
@overload
def validate_rotation(rotation: Sequence[Sequence[int]], must_have_handedness: Literal['right', 'left'] | None = ..., *, tolerance: float = ..., name: str = ...) -> _Array2D[np.int64]: ...
@overload
def validate_rotation(rotation: Sequence[Sequence[float]], must_have_handedness: Literal['right', 'left'] | None = ..., *, tolerance: float = ..., name: str = ...) -> _Array2D[np.float64]: ...
@overload
def validate_rotation(rotation: _lazy_import.vtkMatrix3x3 | _lazy_import.Rotation[tuple[()]], must_have_handedness: Literal['right', 'left'] | None = ..., *, tolerance: float = ..., name: str = ...) -> _Array2D[np.float64]: ...
@overload
def validate_rotation(rotation: Sequence[Sequence[np.floating | np.integer | np.bool_] | _Array1D[np.floating | np.integer | np.bool_]], must_have_handedness: Literal['right', 'left'] | None = ..., *, tolerance: float = ..., name: str = ...) -> _Array2D[_Real]: ...
# fmt: on
def validate_rotation(
    rotation: RotationLike,
    must_have_handedness: Literal['right', 'left'] | None = None,
    *,
    tolerance: float = 1e-6,
    name: str = 'Rotation',
) -> _Array2D[_AnyDType]:
    """Validate a rotation as a 3x3 matrix.

    The rotation is valid if it is orthogonal and has a determinant
    of ``1`` (right-handed or "proper" rotation) or ``-1`` (left-handed or "improper"
    rotation). By default, right- and left-handed rotations are allowed.
    Use ``must_have_handedness`` to restrict the handedness.

    Parameters
    ----------
    rotation : RotationLike
        3x3 rotation matrix or a SciPy ``Rotation`` object.

    must_have_handedness : 'right' | 'left' | None, default: None
        Check if the rotation has a specific handedness. If ``right``, the
        determinant must be ``1``. If ``left``, the determinant must be ``-1``.
        By default, either handedness is allowed.

    tolerance : float, default: 1e-6
        Tolerance used for checking orthogonality.

    name : str, default: "Rotation"
        Variable name to use in the error messages if any of the
        validation checks fail.

    Returns
    -------
    np.ndarray
        Validated 3x3 rotation matrix.

    Examples
    --------
    Validate a rotation matrix. The identity matrix is used as a toy example.

    >>> import numpy as np
    >>> from pyvista_validation import validate_rotation
    >>> rotation = np.eye(3)
    >>> validate_rotation(rotation)
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])

    By default, left-handed rotations (which include reflections) are allowed.

    >>> rotation *= -1  # Add reflections
    >>> validate_rotation(rotation)
    array([[-1., -0., -0.],
           [-0., -1., -0.],
           [-0., -0., -1.]])

    """
    check_contains(
        ['right', 'left', None], must_contain=must_have_handedness, name='must_have_handedness'
    )
    rotation_matrix = validate_transform3x3(rotation, name=name)
    # The checks below are done in floating point; the input dtype is kept for the output
    matrix = rotation_matrix.astype(np.float64, copy=False).reshape((3, 3))
    norm_diff = np.linalg.norm(matrix @ matrix.T - np.eye(3), ord='fro')
    try:
        is_orthogonal = bool(norm_diff < tolerance)
    except TypeError:
        is_orthogonal = False
    if not is_orthogonal:
        check_greater_than(tolerance, 0, name='tolerance')
        msg = f'{name} is not valid. Rotation must be orthogonal.'
        raise ValueError(msg)

    if must_have_handedness is not None:
        det = np.linalg.det(matrix)
        if must_have_handedness == 'right' and not det > 0:
            msg = (
                f'{name} has incorrect handedness. Expected a right-handed rotation, but got a '
                f'left-handed rotation instead.'
            )
            raise ValueError(msg)
        if must_have_handedness == 'left' and not det < 0:
            msg = (
                f'{name} has incorrect handedness. Expected a left-handed rotation, but got a '
                f'right-handed rotation instead.'
            )
            raise ValueError(msg)
    return rotation_matrix


# fmt: off
@overload
def validate_transform4x4(transform: npt.NDArray[_FloatingT], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[_FloatingT]: ...
@overload
def validate_transform4x4(transform: npt.NDArray[_Integer], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[np.float64]: ...
@overload
def validate_transform4x4(transform: npt.NDArray[np.floating | np.integer | np.bool_], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[np.floating]: ...
@overload
def validate_transform4x4(transform: Sequence[Sequence[int]], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[np.float64]: ...
@overload
def validate_transform4x4(transform: Sequence[Sequence[float]], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[np.float64]: ...
@overload
def validate_transform4x4(transform: _lazy_import.vtkMatrix3x3 | _lazy_import.vtkMatrix4x4 | _lazy_import.vtkTransform | _lazy_import.Rotation[tuple[()]], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[np.float64]: ...
@overload
def validate_transform4x4(transform: TransformLike, /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[np.floating]: ...
# fmt: on
def validate_transform4x4(
    transform: TransformLike, /, *, must_be_finite: bool = True, name: str = 'Transform'
) -> _Array2D[_AnyDType]:
    """Validate transform-like input as a 4x4 ``ndarray``.

    Parameters
    ----------
    transform : TransformLike
        Transformation matrix as a 3x3 or 4x4 array, ``vtkMatrix3x3`` or
        ``vtkMatrix4x4``, ``vtkTransform``, or a SciPy ``Rotation`` instance.
        If the input is 3x3, the array is padded using a 4x4 identity matrix.

    must_be_finite : bool, default: True
        :func:`Check <pyvista_validation.check.check_finite>`
        if all elements of the array are finite, that is, not ``infinity``
        and not Not a Number (``NaN``).

    name : str, default: "Transform"
        Variable name to use in the error messages if any of the
        validation checks fail.

    Returns
    -------
    np.ndarray
        Validated 4x4 transformation matrix. A floating-point array keeps its
        dtype; any other input is returned as ``float64``.

    See Also
    --------
    validate_transform3x3
        Similar function for 3x3 transforms.

    validate_array
        Generic array validation function.

    """
    check_string(name, name='Name')
    kind = type(transform)
    matrix3x3: _lazy_import.vtkMatrix3x3 | npt.NDArray[np.float64] | None = None
    if not (kind is np.ndarray or kind is list or kind is tuple):
        if kind is _imported('vtkMatrix4x4'):
            matrix4x4 = cast('_lazy_import.vtkMatrix4x4', transform)
            return _validate_vtkmatrix(matrix4x4, (4, 4), must_be_finite, name)
        if kind is _imported('vtkTransform'):
            matrix = cast('_lazy_import.vtkTransform', transform).GetMatrix()
            return _validate_vtkmatrix(matrix, (4, 4), must_be_finite, name)
        if kind is _imported('vtkMatrix3x3'):
            matrix3x3 = cast('_lazy_import.vtkMatrix3x3', transform)
        else:
            matrix3x3 = _single_rotation_matrix(transform)
    try:
        if matrix3x3 is None:
            # Other VTK and SciPy objects raise TypeError here and are handled below
            arr = validate_array(
                cast('MatrixLikeFloat', transform),
                must_have_shape=[(3, 3), (4, 4)],
                must_be_finite=must_be_finite,
                name=name,
            )
        else:
            arr = validate_transform3x3(matrix3x3, must_be_finite=must_be_finite, name=name)
    except TypeError:
        # Not a real array; only now touch the lazy VTK and SciPy imports
        if isinstance(transform, _lazy_import.vtkMatrix4x4):
            return _validate_vtkmatrix(transform, (4, 4), must_be_finite, name)
        if isinstance(transform, _lazy_import.vtkTransform):
            return _validate_vtkmatrix(transform.GetMatrix(), (4, 4), must_be_finite, name)
        # SciPy is only imported for what is not a VTK matrix
        is_vtkmatrix3x3 = isinstance(transform, _lazy_import.vtkMatrix3x3)
        if is_vtkmatrix3x3 or isinstance(transform, _lazy_import.Rotation):
            other = cast('_lazy_import.vtkMatrix3x3 | _lazy_import.Rotation[tuple[()]]', transform)
            arr = validate_transform3x3(other, must_be_finite=must_be_finite, name=name)
        elif _is_array_like(transform):
            raise
        else:
            msg = (
                'Input transform must be one of:\n'
                '\tvtkMatrix4x4\n'
                '\tvtkMatrix3x3\n'
                '\tvtkTransform\n'
                '\t4x4 np.ndarray\n'
                '\t3x3 np.ndarray\n'
                '\tscipy.spatial.transform.Rotation\n'
                f'Got {reprlib.repr(transform)} with type {type(transform)} instead.'
            )
            raise TypeError(msg) from None

    if not _issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    if arr.shape == (3, 3):
        arr4 = np.eye(4, dtype=arr.dtype)
        arr4[:3, :3] = arr
        return arr4
    return arr


# fmt: off
@overload
def validate_transform3x3(transform: npt.NDArray[_AnyScalarInT], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[_AnyScalarInT]: ...
@overload
def validate_transform3x3(transform: Sequence[Sequence[int]], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[np.int64]: ...
@overload
def validate_transform3x3(transform: Sequence[Sequence[float]], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[np.float64]: ...
@overload
def validate_transform3x3(transform: _lazy_import.vtkMatrix3x3 | _lazy_import.Rotation[tuple[()]], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[np.float64]: ...
@overload
def validate_transform3x3(transform: Sequence[Sequence[np.floating | np.integer | np.bool_] | _Array1D[np.floating | np.integer | np.bool_]], /, *, must_be_finite: bool = ..., name: str = ...) -> _Array2D[_Real]: ...
# fmt: on
def validate_transform3x3(
    transform: RotationLike, /, *, must_be_finite: bool = True, name: str = 'Transform'
) -> _Array2D[_AnyDType]:
    """Validate transform-like input as a 3x3 ``ndarray``.

    Parameters
    ----------
    transform : RotationLike
        Transformation matrix as a 3x3 array, vtk matrix, or a SciPy ``Rotation``
        instance.

        .. note::

           Although ``RotationLike`` inputs are accepted, no checks are done
           to verify that the transformation is actually a rotation.
           Therefore, any 3x3 transformation is acceptable.

    must_be_finite : bool, default: True
        :func:`Check <pyvista_validation.check.check_finite>`
        if all elements of the array are finite, that is, not ``infinity``
        and not Not a Number (``NaN``).

    name : str, default: "Transform"
        Variable name to use in the error messages if any of the
        validation checks fail.

    Returns
    -------
    np.ndarray
        Validated 3x3 transformation matrix.

    See Also
    --------
    validate_transform4x4
        Similar function for 4x4 transforms.

    validate_array
        Generic array validation function.

    """
    check_string(name, name='Name')
    kind = type(transform)
    if not (kind is np.ndarray or kind is list or kind is tuple):
        if kind is _imported('vtkMatrix3x3'):
            matrix3x3 = cast('_lazy_import.vtkMatrix3x3', transform)
            return _validate_vtkmatrix(matrix3x3, (3, 3), must_be_finite, name)
        matrix = _single_rotation_matrix(transform)
        if matrix is not None:
            return validate_transform3x3(matrix, must_be_finite=must_be_finite, name=name)
    try:
        # Other VTK and SciPy objects raise TypeError here and are handled below
        return validate_array(
            cast('MatrixLikeFloat', transform),
            must_have_shape=(3, 3),
            must_be_finite=must_be_finite,
            name=name,
        )
    except TypeError:
        # Not a real array; only now touch the lazy VTK and SciPy imports
        if isinstance(transform, _lazy_import.vtkMatrix3x3):
            return _validate_vtkmatrix(transform, (3, 3), must_be_finite, name)
        if isinstance(transform, _lazy_import.Rotation):
            return validate_transform3x3(
                transform.as_matrix(), must_be_finite=must_be_finite, name=name
            )
        if _is_array_like(transform):
            raise

    error_message = (
        f'Input transform must be one of:\n'
        '\tvtkMatrix3x3\n'
        '\t3x3 np.ndarray\n'
        '\tscipy.spatial.transform.Rotation\n'
        f'Got {reprlib.repr(transform)} with type {type(transform)} instead.'
    )
    raise TypeError(error_message)


def _imported(name: str, /) -> type[object] | None:
    """Return an optional VTK or SciPy class if it is already imported, else None."""
    return cast('type[object] | None', vars(_lazy_import).get(name))


def _single_rotation_matrix(obj: object, /) -> npt.NDArray[np.float64] | None:
    """Return the matrix of one rotation of the SciPy class, if that is already imported."""
    if type(obj) is not _imported('Rotation'):
        return None
    matrix = cast('_lazy_import.Rotation[tuple[()]]', obj).as_matrix()
    return matrix if matrix.shape == (3, 3) else None


def _is_array_like(obj: object) -> bool:
    """Return whether an object is an array or NumPy reads it as one with dimensions."""
    if isinstance(obj, np.ndarray):
        return True
    try:
        return np.ndim(cast('npt.ArrayLike', obj)) > 0
    except (TypeError, ValueError):
        return False


def _validate_vtkmatrix(
    matrix: _lazy_import.vtkMatrix3x3 | _lazy_import.vtkMatrix4x4,
    shape: tuple[Literal[3], Literal[3]] | tuple[Literal[4], Literal[4]],
    must_be_finite: bool,
    name: str,
) -> npt.NDArray[np.float64]:
    """Convert a vtk matrix to an array, checking for finite values if required."""
    array = _array_from_vtkmatrix(matrix, shape)
    if must_be_finite:
        check_finite(array, name=name)
    return array


def _array_from_vtkmatrix(
    matrix: _lazy_import.vtkMatrix3x3 | _lazy_import.vtkMatrix4x4,
    shape: tuple[Literal[3], Literal[3]] | tuple[Literal[4], Literal[4]],
) -> npt.NDArray[np.float64]:
    """Convert a vtk matrix to an array."""
    array = np.zeros(shape)
    data = matrix.GetData()
    if type(cast('object', data)) is tuple and len(data) == array.size:
        array.flat = data
    else:
        for i, j in itertools.product(range(shape[0]), range(shape[1])):
            array[i, j] = matrix.GetElement(i, j)
    return array


# fmt: off
@overload
def validate_number(num: np.bool_ | bool, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_NumberKwargs]) -> bool: ...
@overload
def validate_number(num: np.integer[Any] | int, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_NumberKwargs]) -> int: ...
@overload
def validate_number(num: np.floating[Any] | float, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_NumberKwargs]) -> float: ...
@overload
def validate_number(num: float | _AnyNumeric, /, *, reshape: bool = ..., dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_NumberKwargs]) -> bool: ...
@overload
def validate_number(num: float | _AnyNumeric, /, *, reshape: bool = ..., dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_NumberKwargs]) -> int: ...
@overload
def validate_number(num: float | _AnyNumeric, /, *, reshape: bool = ..., dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_NumberKwargs]) -> float: ...
@overload
def validate_number(num: float | _Scalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_NumberKwargs]) -> bool | int | float: ...
@overload
def validate_number(num: _NumericT, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_NumberKwargs]) -> npt.NDArray[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_number(num: bool, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_NumberKwargs]) -> npt.NDArray[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_number(num: int, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_NumberKwargs]) -> npt.NDArray[np.int64]: ...
@overload
def validate_number(num: float, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_NumberKwargs]) -> npt.NDArray[np.float64]: ...
@overload
def validate_number(num: float | _AnyNumeric, /, *, reshape: bool = ..., dtype_out: type[_ScalarT], must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_NumberKwargs]) -> npt.NDArray[_ScalarT]: ...  # type: ignore[overload-overlap]
@overload
def validate_number(num: float | _AnyNumeric, /, *, reshape: bool = ..., dtype_out: type[bool], must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_NumberKwargs]) -> npt.NDArray[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_number(num: float | _AnyNumeric, /, *, reshape: bool = ..., dtype_out: type[int], must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_NumberKwargs]) -> npt.NDArray[np.int64]: ...
@overload
def validate_number(num: float | _AnyNumeric, /, *, reshape: bool = ..., dtype_out: type[float], must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_NumberKwargs]) -> npt.NDArray[np.float64]: ...
@overload
def validate_number(num: float | _Scalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_NumberKwargs]) -> npt.NDArray[_Scalar]: ...
@overload
def validate_number(num: float | _Scalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_NumberKwargs]) -> _NumberOut: ...
# fmt: on
def validate_number(
    num: float | np.floating | np.integer | np.bool_,
    /,
    *,
    reshape: bool = True,
    **kwargs: Unpack[_AllKwargs],
) -> _NumberOut | npt.NDArray[_AnyDType]:
    """Validate a real, finite number.

    By default, the number is checked to ensure it:

    * is scalar or is an array which can be reshaped as a scalar
    * is a real number
    * is finite

    Parameters
    ----------
    num : float
        Number to validate.

    reshape : bool, default: True
        If ``True``, 1D arrays with 1 element are considered valid input
        and are reshaped to be 0-dimensional.

    **kwargs : dict, optional
        Additional keyword arguments passed to :func:`~validate_array`.
        ``reshape_to`` and ``broadcast_to`` cannot be set, since this function
        fixes the shape of its result.

    Returns
    -------
    output : int | float
        Validated number.

    See Also
    --------
    validate_array
        Generic array validation function.

    Examples
    --------
    Validate a number.

    >>> from pyvista_validation import validate_number
    >>> validate_number(1)
    1

    1D arrays are automatically reshaped.

    >>> validate_number([42.0])
    42.0

    Additional checks can be added as needed.

    >>> validate_number(10, must_be_in_range=[0, 10], must_be_integer=True)
    10

    """
    kwargs.setdefault('name', 'Number')
    kwargs.setdefault('to_list', True)
    kwargs.setdefault('must_be_finite', True)
    fixed = cast('dict[str, object]', kwargs)
    if reshape:
        _fix_shape(fixed, [(), (1,)], reshape_to=())
    else:
        _fix_shape(fixed, ())
    return cast('_NumberOut', validate_array(num, **kwargs))


# fmt: off
@overload
def validate_data_range(rng: npt.NDArray[np.bool_] | Sequence[bool] | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[True] = True, **kwargs: Unpack[_DataRangeKwargs]) -> tuple[bool, bool]: ...
@overload
def validate_data_range(rng: npt.NDArray[_Integer] | Sequence[int] | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[True] = True, **kwargs: Unpack[_DataRangeKwargs]) -> tuple[int, int]: ...
@overload
def validate_data_range(rng: npt.NDArray[_Floating] | Sequence[float] | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[True] = True, **kwargs: Unpack[_DataRangeKwargs]) -> tuple[float, float]: ...
@overload
def validate_data_range(rng: npt.NDArray[np.str_] | Sequence[str] | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[True] = True, **kwargs: Unpack[_DataRangeKwargs]) -> tuple[str, str]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[True] = True, **kwargs: Unpack[_DataRangeKwargs]) -> tuple[bool, bool]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[True] = True, **kwargs: Unpack[_DataRangeKwargs]) -> tuple[int, int]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[True] = True, **kwargs: Unpack[_DataRangeKwargs]) -> tuple[float, float]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[True] = True, **kwargs: Unpack[_DataRangeKwargs]) -> tuple[bool, bool] | tuple[int, int] | tuple[float, float]: ...
@overload
def validate_data_range(rng: _AnyArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[True] = True, **kwargs: Unpack[_DataRangeKwargs]) -> tuple[bool, bool] | tuple[int, int] | tuple[float, float] | tuple[str, str]: ...  # type: ignore[overload-overlap]
@overload
def validate_data_range(rng: npt.NDArray[_NumericT], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_data_range(rng: Sequence[bool], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_data_range(rng: Sequence[int], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[np.int64]: ...
@overload
def validate_data_range(rng: Sequence[float], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[np.float64]: ...
@overload
def validate_data_range(rng: npt.NDArray[np.str_] | Sequence[str], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[np.str_]: ...
@overload
def validate_data_range(rng: npt.NDArray[_NumericT] | Sequence[_NumericT] | Sequence[Sequence[_NumericT]] | Sequence[npt.NDArray[_NumericT]] | Sequence[Sequence[npt.NDArray[_NumericT]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[_ScalarT], must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[_ScalarT]: ...  # type: ignore[overload-overlap]
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[bool], must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[int], must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[np.int64]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[float], must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[np.float64]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[_Scalar]: ...
@overload
def validate_data_range(rng: _AnyArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[False], to_tuple: Literal[False], **kwargs: Unpack[_DataRangeKwargs]) -> _Array1D[_AnyScalar]: ...  # type: ignore[overload-overlap]
@overload
def validate_data_range(rng: npt.NDArray[np.bool_] | Sequence[bool] | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_DataRangeKwargs]) -> list[bool]: ...
@overload
def validate_data_range(rng: npt.NDArray[_Integer] | Sequence[int] | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_DataRangeKwargs]) -> list[int]: ...
@overload
def validate_data_range(rng: npt.NDArray[_Floating] | Sequence[float] | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_DataRangeKwargs]) -> list[float]: ...
@overload
def validate_data_range(rng: npt.NDArray[np.str_] | Sequence[str] | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_DataRangeKwargs]) -> list[str]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_DataRangeKwargs]) -> list[bool]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_DataRangeKwargs]) -> list[int]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_DataRangeKwargs]) -> list[float]: ...
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_DataRangeKwargs]) -> list[bool] | list[int] | list[float]: ...
@overload
def validate_data_range(rng: _AnyArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_DataRangeKwargs]) -> list[bool] | list[int] | list[float] | list[str]: ...  # type: ignore[overload-overlap]
@overload
def validate_data_range(rng: VectorLikeFloat, /, *, dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_DataRangeKwargs]) -> _DataRangeOut: ...
@overload
def validate_data_range(rng: _AnyArrayLikeOrScalar, /, *, dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_DataRangeKwargs]) -> _DataRangeAnyOut: ...
# fmt: on
def validate_data_range(
    rng: _AnyArrayLikeOrScalar, /, **kwargs: Unpack[_AllKwargs]
) -> _DataRangeAnyOut:
    """Validate a data range.

    By default, the data range is checked to ensure:

    * it has two values
    * it has real numbers
    * the lower bound is not more than the upper bound

    Parameters
    ----------
    rng : VectorLikeFloat
        Range to validate in the form ``(lower_bound, upper_bound)``.

    **kwargs : dict, optional
        Additional keyword arguments passed to :func:`~validate_array`.
        ``reshape_to`` and ``broadcast_to`` cannot be set, since this function
        fixes the shape of its result.

    Returns
    -------
    tuple
        Validated range as ``(lower_bound, upper_bound)``.

    See Also
    --------
    validate_array
        Generic array validation function.

    Examples
    --------
    Validate a data range.

    >>> from pyvista_validation import validate_data_range
    >>> validate_data_range([-5, 5])
    (-5, 5)

    Add additional constraints if needed.

    >>> validate_data_range([0, 1.0], must_be_nonnegative=True)
    (0.0, 1.0)

    """
    kwargs.setdefault('name', 'Data Range')
    fixed = cast('dict[str, object]', kwargs)
    _fix_shape(fixed, 2)
    _set_default_kwarg_mandatory(fixed, 'must_be_sorted', True)
    if not kwargs.get('to_list'):
        kwargs.setdefault('to_tuple', True)
    return cast('_DataRangeAnyOut', _validate_any(rng, **kwargs))


# fmt: off
@overload
def validate_arrayNx3(arr: npt.NDArray[_NumericT], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayNx3(arr: Sequence[bool] | Sequence[Sequence[bool]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayNx3(arr: Sequence[int] | Sequence[Sequence[int]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[np.int64]: ...
@overload
def validate_arrayNx3(arr: Sequence[float] | Sequence[Sequence[float]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[np.float64]: ...
@overload
def validate_arrayNx3(arr: npt.NDArray[np.str_] | Sequence[str] | Sequence[Sequence[str]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[np.str_]: ...
@overload
def validate_arrayNx3(arr: npt.NDArray[_NumericT] | Sequence[_NumericT] | Sequence[Sequence[_NumericT]] | Sequence[npt.NDArray[_NumericT]] | Sequence[Sequence[npt.NDArray[_NumericT]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[_ScalarT], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[_ScalarT]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[bool], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[int], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[np.int64]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[float], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[np.float64]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[_Scalar]: ...
@overload
def validate_arrayNx3(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _Array2D[_AnyScalar]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayNx3(arr: npt.NDArray[np.bool_] | Sequence[bool] | Sequence[Sequence[bool]] | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> list[list[bool]]: ...
@overload
def validate_arrayNx3(arr: npt.NDArray[_Integer] | Sequence[int] | Sequence[Sequence[int]] | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> list[list[int]]: ...
@overload
def validate_arrayNx3(arr: npt.NDArray[_Floating] | Sequence[float] | Sequence[Sequence[float]] | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> list[list[float]]: ...
@overload
def validate_arrayNx3(arr: npt.NDArray[np.str_] | Sequence[str] | Sequence[Sequence[str]] | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> list[list[str]]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> list[list[bool]]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> list[list[int]]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> list[list[float]]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> list[list[bool]] | list[list[int]] | list[list[float]]: ...
@overload
def validate_arrayNx3(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> list[list[bool]] | list[list[int]] | list[list[float]] | list[list[str]]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayNx3(arr: npt.NDArray[np.bool_] | Sequence[bool] | Sequence[Sequence[bool]] | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNx3Kwargs]) -> tuple[tuple[bool, bool, bool], ...]: ...
@overload
def validate_arrayNx3(arr: npt.NDArray[_Integer] | Sequence[int] | Sequence[Sequence[int]] | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNx3Kwargs]) -> tuple[tuple[int, int, int], ...]: ...
@overload
def validate_arrayNx3(arr: npt.NDArray[_Floating] | Sequence[float] | Sequence[Sequence[float]] | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNx3Kwargs]) -> tuple[tuple[float, float, float], ...]: ...
@overload
def validate_arrayNx3(arr: npt.NDArray[np.str_] | Sequence[str] | Sequence[Sequence[str]] | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNx3Kwargs]) -> tuple[tuple[str, str, str], ...]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNx3Kwargs]) -> tuple[tuple[bool, bool, bool], ...]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNx3Kwargs]) -> tuple[tuple[int, int, int], ...]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNx3Kwargs]) -> tuple[tuple[float, float, float], ...]: ...
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNx3Kwargs]) -> tuple[tuple[bool, bool, bool], ...] | tuple[tuple[int, int, int], ...] | tuple[tuple[float, float, float], ...]: ...
@overload
def validate_arrayNx3(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNx3Kwargs]) -> tuple[tuple[bool, bool, bool], ...] | tuple[tuple[int, int, int], ...] | tuple[tuple[float, float, float], ...] | tuple[tuple[str, str, str], ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayNx3(arr: VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _ArrayNx3Out: ...
@overload
def validate_arrayNx3(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_ArrayNx3Kwargs]) -> _ArrayNx3AnyOut: ...
# fmt: on
def validate_arrayNx3(  # noqa: N802
    arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = True, **kwargs: Unpack[_AllKwargs]
) -> _ArrayNx3AnyOut:
    """Validate an array is numeric and has shape Nx3.

    The array is checked to ensure its input values:

    * have shape ``(N, 3)`` or can be reshaped to ``(N, 3)``
    * are numeric

    The returned array is formatted so that its values:

    * have shape ``(N, 3)``.

    Parameters
    ----------
    arr : VectorLikeFloat | MatrixLikeFloat
        Array to validate.

    reshape : bool, default: True
        If ``True``, 1D arrays with 3 elements are considered valid
        input and are reshaped to ``(1, 3)`` to ensure the output is
        two-dimensional.

    **kwargs : dict, optional
        Additional keyword arguments passed to :func:`~validate_array`.
        ``reshape_to`` and ``broadcast_to`` cannot be set, since this function
        fixes the shape of its result.

    Returns
    -------
    np.ndarray
        Validated array with shape ``(N, 3)``.

    See Also
    --------
    validate_arrayN
        Similar function for one-dimensional arrays.

    validate_array
        Generic array validation function.

    Examples
    --------
    Validate an Nx3 array.

    >>> from pyvista_validation import validate_arrayNx3
    >>> validate_arrayNx3(((1, 2, 3), (4, 5, 6)))
    array([[1, 2, 3],
           [4, 5, 6]])

    One-dimensional 3-element arrays are automatically reshaped to 2D.

    >>> validate_arrayNx3([1, 2, 3])
    array([[1, 2, 3]])

    Add additional constraints.

    >>> validate_arrayNx3(((1, 2, 3), (4, 5, 6)), must_be_in_range=[0, 10])
    array([[1, 2, 3],
           [4, 5, 6]])

    """
    fixed = cast('dict[str, object]', kwargs)
    if reshape:
        _fix_shape(fixed, [3, (-1, 3)], reshape_to=(-1, 3))
    else:
        _fix_shape(fixed, (-1, 3))

    return cast('_ArrayNx3AnyOut', _validate_any(arr, **kwargs))


# fmt: off
@overload
def validate_arrayN(arr: npt.NDArray[_NumericT] | _NumericT, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: list[Never] | list[list[Never]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[np.float64]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: bool | Sequence[bool] | Sequence[Sequence[bool]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: int | Sequence[int] | Sequence[Sequence[int]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[np.int64]: ...
@overload
def validate_arrayN(arr: float | Sequence[float] | Sequence[Sequence[float]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[np.float64]: ...
@overload
def validate_arrayN(arr: npt.NDArray[np.str_] | np.str_ | str | Sequence[str] | Sequence[Sequence[str]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[np.str_]: ...
@overload
def validate_arrayN(arr: npt.NDArray[_NumericT] | Sequence[_NumericT] | Sequence[Sequence[_NumericT]] | Sequence[npt.NDArray[_NumericT]] | Sequence[Sequence[npt.NDArray[_NumericT]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[_ScalarT], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[_ScalarT]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[bool], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[int], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[np.int64]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[float], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[np.float64]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[_Scalar]: ...
@overload
def validate_arrayN(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> _Array1D[_AnyScalar]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: list[Never] | list[list[Never]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[float]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: npt.NDArray[np.bool_] | np.bool_ | bool | Sequence[bool] | Sequence[Sequence[bool]] | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[bool]: ...
@overload
def validate_arrayN(arr: npt.NDArray[_Integer] | _Integer | int | Sequence[int] | Sequence[Sequence[int]] | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[int]: ...
@overload
def validate_arrayN(arr: npt.NDArray[_Floating] | _Floating | float | Sequence[float] | Sequence[Sequence[float]] | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[float]: ...
@overload
def validate_arrayN(arr: npt.NDArray[np.str_] | np.str_ | str | Sequence[str] | Sequence[Sequence[str]] | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[str]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[bool]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[int]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[float]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[bool] | list[int] | list[float]: ...
@overload
def validate_arrayN(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNKwargs]) -> list[bool] | list[int] | list[float] | list[str]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: list[Never] | list[list[Never]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[float, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: npt.NDArray[np.bool_] | np.bool_ | bool | Sequence[bool] | Sequence[Sequence[bool]] | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[bool, ...]: ...
@overload
def validate_arrayN(arr: npt.NDArray[_Integer] | _Integer | int | Sequence[int] | Sequence[Sequence[int]] | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[int, ...]: ...
@overload
def validate_arrayN(arr: npt.NDArray[_Floating] | _Floating | float | Sequence[float] | Sequence[Sequence[float]] | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[float, ...]: ...
@overload
def validate_arrayN(arr: npt.NDArray[np.str_] | np.str_ | str | Sequence[str] | Sequence[Sequence[str]] | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[str, ...]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[bool, ...]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[int, ...]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[float, ...]: ...
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[bool, ...] | tuple[int, ...] | tuple[float, ...]: ...
@overload
def validate_arrayN(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNKwargs]) -> tuple[bool, ...] | tuple[int, ...] | tuple[float, ...] | tuple[str, ...]: ...  # type: ignore[overload-overlap]
@overload
def validate_arrayN(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_ArrayNKwargs]) -> _ArrayNOut: ...
@overload
def validate_arrayN(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_ArrayNKwargs]) -> _ArrayNAnyOut: ...
# fmt: on
def validate_arrayN(  # noqa: N802
    arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = True, **kwargs: Unpack[_AllKwargs]
) -> _ArrayNAnyOut:
    """Validate a numeric 1D array.

    The array is checked to ensure its input values:

    * have shape ``(N,)`` or can be reshaped to ``(N,)``
    * are numeric

    The returned array is formatted so that its values:

    * have shape ``(N,)``

    Parameters
    ----------
    arr : VectorLikeFloat
        Array to validate.

    reshape : bool, default: True
        If ``True``, 0-dimensional scalars are reshaped to ``(1,)`` and 2D
        vectors with shape ``(1, N)`` are reshaped to ``(N,)`` to ensure the
        output is consistently one-dimensional. Otherwise, all scalar and
        2D inputs are not considered valid.

    **kwargs : dict, optional
        Additional keyword arguments passed to :func:`~validate_array`.
        ``reshape_to`` and ``broadcast_to`` cannot be set, since this function
        fixes the shape of its result.

    Returns
    -------
    np.ndarray
        Validated 1D array.

    See Also
    --------
    validate_arrayN_unsigned
        Similar function for non-negative integer arrays.

    validate_array
        Generic array validation function.

    Examples
    --------
    Validate a 1D array with four elements.

    >>> from pyvista_validation import validate_arrayN
    >>> validate_arrayN((1, 2, 3, 4))
    array([1, 2, 3, 4])

    Scalar 0-dimensional values are automatically reshaped to be 1D.

    >>> validate_arrayN(42.0)
    array([42.])

    2D arrays where the first dimension is unity are automatically
    reshaped to be 1D.

    >>> validate_arrayN([[1, 2]])
    array([1, 2])

    Add additional constraints if needed.

    >>> validate_arrayN((1, 2, 3), must_have_length=3)
    array([1, 2, 3])

    """
    fixed = cast('dict[str, object]', kwargs)
    if reshape:
        _fix_shape(fixed, _ARRAY_N_SHAPES, reshape_to=-1)
    else:
        _fix_shape(fixed, -1)
    return cast('_ArrayNAnyOut', _validate_any(arr, **kwargs))


# fmt: off
@overload
def validate_arrayN_unsigned(arr: VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: type[int] = ..., must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNUnsignedKwargs]) -> _Array1D[np.int64]: ...
@overload
def validate_arrayN_unsigned(arr: VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: type[_IntegerT], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNUnsignedKwargs]) -> _Array1D[_IntegerT]: ...
@overload
def validate_arrayN_unsigned(arr: VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike = ..., must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNUnsignedKwargs]) -> _Array1D[_Integer]: ...
@overload
def validate_arrayN_unsigned(arr: VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike = ..., must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_ArrayNUnsignedKwargs]) -> list[int]: ...
@overload
def validate_arrayN_unsigned(arr: VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike = ..., must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_ArrayNUnsignedKwargs]) -> tuple[int, ...]: ...
@overload
def validate_arrayN_unsigned(arr: VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike = ..., must_be_real: bool = ..., to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_ArrayNUnsignedKwargs]) -> _ArrayNUnsignedOut: ...
# fmt: on
def validate_arrayN_unsigned(  # noqa: N802
    arr: VectorLikeFloat, /, *, reshape: bool = True, **kwargs: Unpack[_ArrayNKwargsAll]
) -> _ArrayNUnsignedOut:
    """Validate a numeric 1D array of non-negative (unsigned) integers.

    The array is checked to ensure its input values:

    * have shape ``(N,)`` or can be reshaped to ``(N,)``
    * are integer-like
    * are non-negative
    * can be represented by the output data type, whatever ``must_be_in_range`` allows

    The returned array is formatted so that its values:

    * have shape ``(N,)``
    * have an integer data type

    Parameters
    ----------
    arr : VectorLikeFloat
        Array to validate.

    reshape : bool, default: True
        If ``True``, 0-dimensional scalars are reshaped to ``(1,)`` and 2D
        vectors with shape ``(1, N)`` are reshaped to ``(N,)`` to ensure the
        output is consistently one-dimensional. Otherwise, all scalar and
        2D inputs are not considered valid.

    **kwargs : dict, optional
        Additional keyword arguments passed to :func:`~validate_array`.
        ``reshape_to`` and ``broadcast_to`` cannot be set, since this function
        fixes the shape of its result.

    Returns
    -------
    np.ndarray
        Validated 1D array with non-negative integers.

    See Also
    --------
    validate_arrayN
        Similar function for numeric one-dimensional arrays.

    validate_array
        Generic array validation function.

    Examples
    --------
    Validate a 1D array with four non-negative integer-like elements.

    >>> import numpy as np
    >>> from pyvista_validation import validate_arrayN_unsigned
    >>> arr = validate_arrayN_unsigned((1.0, 2.0, 3.0, 4.0))
    >>> arr
    array([1, 2, 3, 4])

    Verify that the output data type is integral.

    >>> np.issubdtype(arr.dtype, int)
    True

    Scalar 0-dimensional values are automatically reshaped to be 1D.

    >>> validate_arrayN_unsigned(42)
    array([42])

    2D arrays where the first dimension is unity are automatically
    reshaped to be 1D.

    >>> validate_arrayN_unsigned([[1, 2]])
    array([1, 2])

    Add additional constraints if needed.

    >>> validate_arrayN_unsigned((1, 2, 3), must_be_in_range=[1, 3])
    array([1, 2, 3])

    """
    # Set default dtype out but allow overriding as long as the dtype
    # is also integral
    dtype_out = kwargs.setdefault('dtype_out', int)
    limits = None if dtype_out is None else _integer_limits(dtype_out)
    if dtype_out is None or limits is None:
        msg = f'dtype_out must be an integer dtype. Got {reprlib.repr(dtype_out)} instead.'
        raise TypeError(msg)
    fixed = cast('dict[str, object]', kwargs)
    _set_default_kwarg_mandatory(fixed, 'must_be_integer', True)
    _set_default_kwarg_mandatory(fixed, 'must_be_nonnegative', True)
    if reshape:
        _fix_shape(fixed, _ARRAY_N_SHAPES, reshape_to=-1)
    else:
        _fix_shape(fixed, -1)
    name = kwargs.get('name', 'Array')
    if _is_huge_int(arr) and cast('int', arr) > 0:
        _check_within(0, cast('int', arr), limits, dtype_out, name)
    out = cast('_ArrayNUnsignedOut', _validate_any(arr, **kwargs))
    # A list or tuple of the builtin int is not cast, so it can hold more than the dtype does
    if dtype_out is int and not isinstance(out, np.ndarray) and out:
        _check_within(0, max(out), limits, dtype_out, name)
    return out


# fmt: off
@overload
def validate_array3(arr: npt.NDArray[_NumericT] | _NumericT, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_array3(arr: bool | Sequence[bool] | Sequence[Sequence[bool]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_array3(arr: int | Sequence[int] | Sequence[Sequence[int]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[np.int64]: ...
@overload
def validate_array3(arr: float | Sequence[float] | Sequence[Sequence[float]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[np.float64]: ...
@overload
def validate_array3(arr: npt.NDArray[np.str_] | np.str_ | str | Sequence[str] | Sequence[Sequence[str]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[np.str_]: ...
@overload
def validate_array3(arr: npt.NDArray[_NumericT] | Sequence[_NumericT] | Sequence[Sequence[_NumericT]] | Sequence[npt.NDArray[_NumericT]] | Sequence[Sequence[npt.NDArray[_NumericT]]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[_NumericT]: ...  # type: ignore[overload-overlap]
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[_ScalarT], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[_ScalarT]: ...  # type: ignore[overload-overlap]
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[bool], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[np.bool_]: ...  # type: ignore[overload-overlap]
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[int], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[np.int64]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[float], must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[np.float64]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[_Scalar]: ...
@overload
def validate_array3(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[False] = False, to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array1D[_AnyScalar]: ...  # type: ignore[overload-overlap]
@overload
def validate_array3(arr: npt.NDArray[np.bool_] | np.bool_ | bool | Sequence[bool] | Sequence[Sequence[bool]] | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> list[bool]: ...
@overload
def validate_array3(arr: npt.NDArray[_Integer] | _Integer | int | Sequence[int] | Sequence[Sequence[int]] | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> list[int]: ...
@overload
def validate_array3(arr: npt.NDArray[_Floating] | _Floating | float | Sequence[float] | Sequence[Sequence[float]] | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> list[float]: ...
@overload
def validate_array3(arr: npt.NDArray[np.str_] | np.str_ | str | Sequence[str] | Sequence[Sequence[str]] | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> list[str]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> list[bool]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> list[int]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> list[float]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> list[bool] | list[int] | list[float]: ...
@overload
def validate_array3(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: Literal[True], to_tuple: Literal[False] = False, **kwargs: Unpack[_Array3Kwargs]) -> list[bool] | list[int] | list[float] | list[str]: ...  # type: ignore[overload-overlap]
@overload
def validate_array3(arr: npt.NDArray[np.bool_] | np.bool_ | bool | Sequence[bool] | Sequence[Sequence[bool]] | Sequence[npt.NDArray[np.bool_]] | Sequence[Sequence[npt.NDArray[np.bool_]]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_Array3Kwargs]) -> tuple[bool, bool, bool]: ...
@overload
def validate_array3(arr: npt.NDArray[_Integer] | _Integer | int | Sequence[int] | Sequence[Sequence[int]] | Sequence[npt.NDArray[_Integer]] | Sequence[Sequence[npt.NDArray[_Integer]]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_Array3Kwargs]) -> tuple[int, int, int]: ...
@overload
def validate_array3(arr: npt.NDArray[_Floating] | _Floating | float | Sequence[float] | Sequence[Sequence[float]] | Sequence[npt.NDArray[_Floating]] | Sequence[Sequence[npt.NDArray[_Floating]]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_Array3Kwargs]) -> tuple[float, float, float]: ...
@overload
def validate_array3(arr: npt.NDArray[np.str_] | np.str_ | str | Sequence[str] | Sequence[Sequence[str]] | Sequence[npt.NDArray[np.str_]] | Sequence[Sequence[npt.NDArray[np.str_]]], /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_Array3Kwargs]) -> tuple[str, str, str]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_Array3Kwargs]) -> tuple[bool, bool, bool]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_Array3Kwargs]) -> tuple[int, int, int]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_Array3Kwargs]) -> tuple[float, float, float]: ...
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_Array3Kwargs]) -> tuple[bool, bool, bool] | tuple[int, int, int] | tuple[float, float, float]: ...
@overload
def validate_array3(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: Literal[True], **kwargs: Unpack[_Array3Kwargs]) -> tuple[bool, bool, bool] | tuple[int, int, int] | tuple[float, float, float] | tuple[str, str, str]: ...  # type: ignore[overload-overlap]
@overload
def validate_array3(arr: float | _Scalar | VectorLikeFloat | MatrixLikeFloat, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array3Out: ...
@overload
def validate_array3(arr: _AnyArrayLikeOrScalar, /, *, reshape: bool = ..., broadcast: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: Literal[False], to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_Array3Kwargs]) -> _Array3AnyOut: ...
# fmt: on
def validate_array3(
    arr: _AnyArrayLikeOrScalar,
    /,
    *,
    reshape: bool = True,
    broadcast: bool = False,
    **kwargs: Unpack[_AllKwargs],
) -> _Array3AnyOut:
    """Validate a numeric 1D array with 3 elements.

    The array is checked to ensure its input values:

    * have shape ``(3,)`` or can be reshaped to ``(3,)``
    * are numeric and real

    The returned array is formatted so that it has shape ``(3,)``.

    Parameters
    ----------
    arr : float | VectorLikeFloat | MatrixLikeFloat
        Array to validate.

    reshape : bool, default: True
        If ``True``, 2D vectors with shape ``(1, 3)`` are considered valid
        input, and are reshaped to ``(3,)`` to ensure the output is
        consistently one-dimensional.

    broadcast : bool, default: False
        If ``True``, scalar values or 1D arrays with a single element
        are considered valid input and the single value is broadcast to
        a length 3 array.

    **kwargs : dict, optional
        Additional keyword arguments passed to :func:`~validate_array`.
        ``reshape_to`` and ``broadcast_to`` cannot be set, since this function
        fixes the shape of its result.

    Returns
    -------
    np.ndarray
        Validated 1D array with 3 elements.

    See Also
    --------
    validate_number
        Similar function for a single number.

    validate_arrayN
        Similar function for one-dimensional arrays.

    validate_array
        Generic array validation function.

    Examples
    --------
    Validate a 1D array with three elements.

    >>> from pyvista_validation import validate_array3
    >>> validate_array3((1, 2, 3))
    array([1, 2, 3])

    2D 3-element arrays are automatically reshaped to be 1D.

    >>> validate_array3([[1, 2, 3]])
    array([1, 2, 3])

    Scalar 0-dimensional values can be automatically broadcast as
    a 3-element 1D array.

    >>> validate_array3(42.0, broadcast=True)
    array([42., 42., 42.])

    Add additional constraints if needed.

    >>> validate_array3((1, 2, 3), must_be_nonnegative=True)
    array([1, 2, 3])

    """
    shape: list[_ShapeLike] = [(3,)]
    if reshape:
        shape.append((1, 3))
        shape.append((3, 1))
    if broadcast:
        shape.append(())  # allow 0D scalars
        shape.append((1,))  # 1D 1-element vectors
    _fix_shape(
        cast('dict[str, object]', kwargs),
        shape,
        reshape_to=-1 if reshape else None,
        broadcast_to=(3,) if broadcast else None,
    )

    return cast('_Array3AnyOut', _validate_any(arr, **kwargs))


# The shapes ``validate_arrayN`` reshapes to one dimension.
_ARRAY_N_SHAPES: list[_ShapeLike] = [(), -1, (1, -1)]


def _fix_shape(
    kwargs: dict[str, object],
    must_have_shape: _ShapeLike | list[_ShapeLike],
    /,
    *,
    reshape_to: int | tuple[int, ...] | None = None,
    broadcast_to: int | tuple[int, ...] | None = None,
) -> None:
    """Set the kwargs that decide the shape of a result, or raise if one has another value."""
    if 'reshape_to' in kwargs:
        _set_default_kwarg_mandatory(kwargs, 'reshape_to', reshape_to, depth=2)
    elif reshape_to is not None:
        kwargs['reshape_to'] = reshape_to
    if 'broadcast_to' in kwargs:
        _set_default_kwarg_mandatory(kwargs, 'broadcast_to', broadcast_to, depth=2)
    elif broadcast_to is not None:
        kwargs['broadcast_to'] = broadcast_to
    if 'must_have_shape' in kwargs:
        _set_default_kwarg_mandatory(kwargs, 'must_have_shape', must_have_shape, depth=2)
    else:
        kwargs['must_have_shape'] = must_have_shape


def _set_default_kwarg_mandatory(
    kwargs: dict[str, object], key: str, default: object, /, *, depth: int = 1
) -> None:
    """Set a kwarg and raise ValueError, naming the caller, if not set to its default value."""
    val = kwargs.pop(key, default)
    if val is not default and not _same_option(val, default):
        calling_fname = sys._getframe(depth).f_code.co_name
        msg = (
            f"Parameter '{key}' cannot be set for function `{calling_fname}`.\n"
            f'Its value is automatically set to `{default}`.'
        )
        raise ValueError(msg)
    kwargs[key] = default


def _same_option(value: object, fixed: object, /) -> bool:
    """Return whether an option of any type has the value fixed for it."""
    if isinstance(value, (np.ndarray, np.generic)):
        items = fixed if isinstance(fixed, tuple) else (fixed,)
        return cast('list[object]', value.ravel().tolist()) == list(items)
    try:
        return bool(value == fixed)
    except ValueError:
        # A container of arrays has no single answer
        return False


# The number each dimensionality alias stands for.
_DIMENSIONALITY_ALIASES = {'0D': 0, '1D': 1, '2D': 2, '3D': 3}


# fmt: off
@overload
def validate_dimensionality(dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_DimensionalityKwargs]) -> int: ...
@overload
def validate_dimensionality(dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: type[bool | np.bool_], must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_DimensionalityKwargs]) -> bool: ...
@overload
def validate_dimensionality(dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: type[int | _Integer], must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_DimensionalityKwargs]) -> int: ...
@overload
def validate_dimensionality(dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: type[float | _Floating], must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_DimensionalityKwargs]) -> float: ...
@overload
def validate_dimensionality(dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[True] = True, to_tuple: bool = False, **kwargs: Unpack[_DimensionalityKwargs]) -> bool | int | float: ...
@overload
def validate_dimensionality(dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_DimensionalityKwargs]) -> npt.NDArray[np.int64]: ...
@overload
def validate_dimensionality(dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: type[_ScalarT], must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_DimensionalityKwargs]) -> npt.NDArray[_ScalarT]: ...
@overload
def validate_dimensionality(dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: Literal[False], to_tuple: Literal[False] = False, **kwargs: Unpack[_DimensionalityKwargs]) -> npt.NDArray[_Scalar]: ...
@overload
def validate_dimensionality(dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat, /, *, reshape: bool = ..., dtype_out: _DTypeLike | None = None, must_be_real: bool = ..., to_list: bool = False, to_tuple: bool = False, **kwargs: Unpack[_DimensionalityKwargs]) -> _DimensionalityOut: ...
# fmt: on
def validate_dimensionality(
    dimensionality: Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | VectorLikeFloat,
    /,
    *,
    reshape: bool = True,
    **kwargs: Unpack[_AllKwargs],
) -> _DimensionalityOut:
    """Validate a dimensionality.

    By default, the dimensionality is checked to ensure it:

    * is scalar or is an array which can be reshaped as a scalar
    * is an integer in the inclusive range ``[0, 3]``
    * or is a valid alias among ``'0D'``, ``'1D'``, ``'2D'``, or ``'3D'``

    Parameters
    ----------
    dimensionality : Literal[0, 1, 2, 3, '0D', '1D', '2D', '3D'] | ArrayLikeFloat
        Number to validate.

    reshape : bool, default: True
        If ``True``, 1D arrays with 1 element are considered valid input
        and are reshaped to be 0-dimensional.

    **kwargs : dict, optional
        Additional keyword arguments passed to :func:`~validate_array`.
        ``reshape_to`` and ``broadcast_to`` cannot be set, since this function
        fixes the shape of its result.

    Returns
    -------
    int
        Validated dimensionality.

    Examples
    --------
    Validate a dimensionality.

    >>> from pyvista_validation import validate_dimensionality
    >>> validate_dimensionality('1D')
    1

    1D arrays are automatically reshaped.

    >>> validate_dimensionality([3])
    3

    """
    kwargs.setdefault('name', 'Dimensionality')
    kwargs.setdefault('to_list', True)
    kwargs.setdefault('must_be_finite', True)
    default_range = 'must_be_in_range' not in kwargs
    kwargs.setdefault('must_be_in_range', [0, 3])
    kwargs.setdefault('dtype_out', int)
    fixed = cast('dict[str, object]', kwargs)
    _set_default_kwarg_mandatory(fixed, 'must_be_integer', True)

    try:
        as_array = _asarray_any(dimensionality)
    except ValueError:
        as_array = _cast_to_numpy(dimensionality, name=kwargs['name'])
    if as_array.dtype.kind == 'U':
        try:
            aliases = cast('list[str]', as_array.ravel().tolist())
            numbers = [_DIMENSIONALITY_ALIASES[alias] for alias in aliases]
        except KeyError:
            raise _dimensionality_error(as_array, kwargs['name']) from None
        as_array = np.empty(as_array.shape, np.int64)
        as_array.flat = numbers
    if reshape:
        _fix_shape(fixed, [(), (1,)], reshape_to=())
    else:
        _fix_shape(fixed, ())

    # A huge integer is validated as the number it is, not as the object array it becomes
    value = dimensionality if _is_huge_int(dimensionality) else as_array
    try:
        out = validate_array(cast('npt.NDArray[_Scalar]', value), **kwargs)
    except ValueError:
        # An invalid option is reported before a number that is no dimensionality
        if (
            default_range
            and as_array.shape in ((), (1,))
            and as_array.item() not in _DIMENSIONALITY_ALIASES.values()
            and _shape_option_error(shape_is_fixed=True, **kwargs) is None
        ):
            raise _dimensionality_error(as_array, kwargs['name']) from None
        raise
    return cast('_DimensionalityOut', out)


# The allowed dimensionalities, as error messages list them.
_DIMENSIONALITIES = _one_of(
    map(repr, [*_DIMENSIONALITY_ALIASES.values(), *_DIMENSIONALITY_ALIASES])
)


def _dimensionality_error(array: npt.NDArray[np.generic[object]], name: str, /) -> ValueError:
    """Return the error for an array that holds something other than a dimensionality."""
    given = cast('object', array.tolist())
    return ValueError(f'{name} must be {_DIMENSIONALITIES}. Got {given!r} instead.')


def _range_error(rng: VectorLikeFloat, /) -> TypeError | ValueError | None:
    """Return the error for a ``must_be_in_range`` that is not a range, or None if it is one."""
    name = 'must_be_in_range'
    try:
        _range_bounds(rng, name=name)
    except (TypeError, ValueError) as error:
        text = str(error)
        msg = text if name in text else f'{name} is not a valid range. {text}'
        return TypeError(msg) if isinstance(error, TypeError) else ValueError(msg)
    return None


# The option of ``validate_array`` that each field of ``_Options`` holds.
_OPTION_NAMES = {
    'ndim': 'must_have_ndim',
    'shape': 'must_have_shape',
    'reshape_to': 'reshape_to',
    'broadcast_to': 'broadcast_to',
    'length': 'must_have_length',
    'min_length': 'must_have_min_length',
    'max_length': 'must_have_max_length',
}


# The options that a function which fixes the shape leaves to its caller.
_SIZE_OPTIONS = (
    'must_have_ndim',
    'must_have_length',
    'must_have_min_length',
    'must_have_max_length',
)
_NO_SIZES: list[object] = [None, None, None, None]


def _shape_option_error(
    *, shape_is_fixed: bool = False, **given: object
) -> TypeError | ValueError | None:
    """Return the error for shape options that are invalid or that no array can meet, or None."""
    if shape_is_fixed:
        sizes = [given.get(name) for name in _SIZE_OPTIONS]
        if sizes == _NO_SIZES:
            return None
        shape = given['must_have_shape']
        is_any_length = shape is _ARRAY_N_SHAPES or shape == -1
        if is_any_length and sizes[0] is None and _is_one_size(sizes):
            return None
    elif _is_one_size(given.values(), 0 if given.get('must_have_shape') is None else -1):
        return None
    values = {field: given.get(name) for field, name in _OPTION_NAMES.items()}
    shape = values['shape']
    shapes = cast('list[object]', shape) if isinstance(shape, list) else [shape]

    def parse(
        field: str, convert: Callable[[object, str], int | tuple[int, ...]]
    ) -> tuple[int, ...] | None:
        """Return an option as a tuple of integers, or None if it is not given."""
        value = values[field]
        return None if value is None else _as_dims(convert(value, _OPTION_NAMES[field]))

    try:
        low, high = parse('min_length', _size), parse('max_length', _size)
        options = _Options(
            ndim=parse('ndim', _sizes),
            shape=None
            if shape is None
            else tuple(
                _validate_shape_value(cast('_ShapeLike', item), _OPTION_NAMES['shape'])
                for item in shapes
            ),
            reshape_to=parse('reshape_to', _dims),
            broadcast_to=parse('broadcast_to', _dims),
            length=parse('length', _sizes),
            min_length=None if low is None else low[0],
            max_length=None if high is None else high[0],
        )
    except (TypeError, ValueError) as error:
        return error
    # An option the caller cannot set is never named
    fixed = ('shape', 'reshape_to', 'broadcast_to') if shape_is_fixed else ()
    names = {field: name for field, name in _OPTION_NAMES.items() if field not in fixed}
    message = _conflict_message(options, names)
    return None if message is None else ValueError(message)


def _as_dims(value: int | tuple[int, ...], /) -> tuple[int, ...]:
    """Return one or more integers as a tuple."""
    return (value,) if isinstance(value, int) else value


def _has_shape(array: npt.NDArray[np.generic[object]], shape: int | tuple[int, ...], /) -> bool:
    """Return whether an array has a shape, with -1 standing for any size."""
    dims = (shape,) if isinstance(shape, int) else shape
    return array.ndim == len(dims) and all(
        dim in (-1, size) for dim, size in zip(dims, array.shape, strict=True)
    )


def _reshape(
    array: npt.NDArray[_AnyScalar], shape: int | tuple[int, ...], name: str, /
) -> npt.NDArray[_AnyScalar]:
    """Reshape an array, raising if it does not fit the shape or a subclass cannot have it."""
    try:
        out = array.reshape(shape)
    except ValueError as error:
        msg = f'{name} with shape {array.shape} cannot be reshaped to {_shape_text(_as_dims(shape))}.'
        raise ValueError(msg) from error
    if type(out) is not np.ndarray and not _has_shape(out, shape):
        msg = f'{name} of type {type(out)} cannot be reshaped to {_shape_text(_as_dims(shape))}.'
        raise ValueError(msg)
    return out


def _broadcast(
    array: npt.NDArray[_AnyScalar], shape: int | tuple[int, ...], name: str, /
) -> npt.NDArray[_AnyScalar]:
    """Broadcast an array, raising if it does not fit the shape or a subclass cannot have it."""
    subclass = type(array) is not np.ndarray
    try:
        out = np.broadcast_to(array, shape, subok=subclass)
    except ValueError as error:
        given = f'with shape {array.shape}'
        if subclass and _can_broadcast(array.shape, _as_dims(shape)):
            given = f'of type {type(array)}'
        msg = f'{name} {given} cannot be broadcast to {_as_dims(shape)}.'
        raise ValueError(msg) from error
    if subclass and not _has_shape(out, shape):
        msg = f'{name} of type {type(array)} cannot be broadcast to {_as_dims(shape)}.'
        raise ValueError(msg)
    return out


def _changes_shape(shape: tuple[int, ...], reshape_to: object, /) -> bool:
    """Return whether reshaping an array of this shape gives it another shape."""
    if not isinstance(reshape_to, tuple):
        return len(shape) != 1 or (reshape_to != -1 and shape[0] != reshape_to)
    if len(reshape_to) != len(shape) or -1 not in reshape_to:
        return True
    i = reshape_to.index(-1)
    same = shape[:i] == reshape_to[:i] and shape[i + 1 :] == reshape_to[i + 1 :]
    return not same or 0 in reshape_to


# The first integer that ``int64`` cannot hold, as the float NumPy reads it as.
_FIRST_BEYOND_INT64 = 2.0**63


def _asarray_any(
    obj: object, dtype: _DTypeLike | type[object] | None = None, /
) -> npt.NDArray[np.generic[object]]:
    """Convert any object to an array, typing what NumPy leaves as ``Any``."""
    return cast('npt.NDArray[np.generic[object]]', np.asarray(obj, dtype=dtype))


# The most elements whose extremes are quicker to find in Python than with NumPy.
_FEW = 32


_INTEGER_LIMITS: dict[object, _Limits | None] = {}


def _integer_limits(dtype: _DTypeLike, /) -> _Limits | None:
    """Return the limits of an integer dtype, or None for any other dtype."""
    kind = type(dtype)
    # Only a type, a string and a dtype equal nothing that names another dtype
    if not (kind is type or kind is str or isinstance(dtype, np.dtype)):
        return _uncached_integer_limits(dtype)
    try:
        return _INTEGER_LIMITS[dtype]
    except KeyError:
        limits = _INTEGER_LIMITS[dtype] = _uncached_integer_limits(dtype)
        return limits
    except TypeError:
        return _uncached_integer_limits(dtype)


def _dtype(dtype: _DTypeLike, /) -> np.dtype[np.generic[object]]:
    """Return a dtype-like object as a dtype, typing what NumPy leaves as ``Any``."""
    return np.dtype(dtype)


def _uncached_integer_limits(dtype: _DTypeLike, /) -> _Limits | None:
    """Return the limits of an integer dtype, or None for any other dtype."""
    try:
        resolved = _dtype(dtype)
    except TypeError:
        return None
    if resolved.kind not in 'iu':
        return None
    bits = 8 * resolved.itemsize
    highest = (1 << bits) - 1 if resolved.kind == 'u' else (1 << (bits - 1)) - 1
    lowest = 0 if resolved.kind == 'u' else -highest - 1
    return lowest, highest


def _check_integer_fits(
    array: npt.NDArray[np.generic[object]],
    limits: _Limits,
    dtype: _DTypeLike,
    name: str,
    given: object,
    /,
) -> None:
    """Raise if a real array holds NaN or a value beyond the limits of an integer ``dtype``."""
    low, high = _span(array)
    if math.isnan(low):
        msg = f'{name} values must not be NaN to have dtype {_dtype_of(dtype).name}.'
        raise ValueError(msg)
    if isinstance(given, (list, tuple)):
        # The items of a sequence may have been rounded when it became an array
        items = cast('list[float]', _tolist(_asarray_any(given, object).reshape(-1)))
        _check_within(min(items), max(items), limits, dtype, name)
        floats = cast('npt.NDArray[np.float64]', array)
        if np.ma.filled(floats != np.floor(floats), fill_value=False).any():
            return
    _check_within(low, high, limits, dtype, name)


def _check_within(
    low: float, high: float, limits: _Limits, dtype: _DTypeLike, name: str, /
) -> None:
    """Raise if the smallest or largest value is beyond the limits of an integer ``dtype``."""
    lowest, highest = limits
    # Anything strictly inside the next integers truncates to one within range
    if lowest - 1 < low <= high < highest + 1:
        return
    limit = (
        f'greater than or equal to {lowest}'
        if low <= lowest - 1
        else f'less than or equal to {highest}'
    )
    # An item of a sequence can be a 0-D array
    got = _value_text(_asarray_any(low if low <= lowest - 1 else high)[()])
    dtype_name = _dtype_of(dtype).name
    msg = f'{name} values must all be {limit} to have dtype {dtype_name}. Got {got} instead.'
    raise ValueError(msg)


def _reread_integers(
    arr: object,
    array: npt.NDArray[np.generic[object]],
    limits: _Limits,
    dtype: _DTypeLike | None,
    reshape_to: int | tuple[int, ...] | None,
    /,
) -> npt.NDArray[_AnyScalar] | None:
    """Return a sequence read as integers if its float array may round any, or None."""
    if not array.size:
        return None
    low, high = _span(array)
    if -_FLOAT64_EXACT < low <= high < _FLOAT64_EXACT:
        return None
    lowest, highest = limits
    # The largest 64-bit integer reads as the float one above it
    if not lowest <= low <= high <= highest + 1:
        return None
    try:
        with np.errstate(invalid='raise'):
            integers = cast('npt.NDArray[np.int64]', _asarray_any(arr, dtype))
    except (ArithmeticError, TypeError, ValueError):
        return None
    if reshape_to is not None:
        integers = integers.reshape(reshape_to)
    if integers.shape != array.shape:
        integers = np.broadcast_to(integers, array.shape).copy()
    # An integer that wrapped or lost a fraction reads as another float
    changed = not np.array_equal(integers.astype(np.float64), array)
    if not changed and high > highest:
        # NumPy 1.23 casts a float one above the largest integer to that integer
        items = cast('list[int]', _tolist(_asarray_any(arr, object).ravel()))
        changed = any(int(item) > highest for item in items)
    if changed:
        return None
    return cast('npt.NDArray[_AnyScalar]', integers)


def _flat(
    array: npt.NDArray[np.generic[object]], /
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Return a real array as one dimension, typed as floats."""
    flat = array if array.ndim == 1 else array.ravel()
    return cast('np.ndarray[tuple[int], np.dtype[np.float64]]', flat)


def _span(array: npt.NDArray[np.generic[object]], /) -> tuple[float, float]:
    """Return the smallest and largest element of a real array, NaN for both if it holds one."""
    numbers = cast('npt.NDArray[np.float64]', array)
    if array.size <= _FEW and type(array) is np.ndarray:
        values = _flat(array).tolist()
        if math.isnan(sum(values)) and any(math.isnan(value) for value in values):
            return math.nan, math.nan
        return min(values), max(values)
    return np.min(numbers).item(), np.max(numbers).item()


def _exact_integers(
    arr: object,
    array: npt.NDArray[np.generic[object]],
    reshape_to: int | tuple[int, ...] | None,
    /,
) -> object:
    """Return nested lists of the integers of a sequence that NumPy read as floats, or None."""
    if not array.size:
        return None
    low, high = _span(array)
    if -_FIRST_BEYOND_INT64 < low <= high < _FIRST_BEYOND_INT64 or math.isnan(low):
        return None
    items = cast('npt.NDArray[_AnyScalar]', _asarray_any(arr, object))
    flat = cast('list[object]', _tolist(items.ravel()))
    if not all(isinstance(item, (int, np.integer)) for item in flat):
        return None
    integers = cast('npt.NDArray[_AnyScalar]', np.empty(items.size, dtype=object))
    integers[:] = [int(cast('int', item)) for item in flat]
    shaped = integers.reshape(items.shape)
    if reshape_to is not None:
        shaped = shaped.reshape(reshape_to)
    return _tolist(np.broadcast_to(shaped, array.shape))


# The options of ``check_sorted`` that ``must_be_sorted`` can hold.
_SORTED_OPTIONS = frozenset({'ascending', 'strict', 'axis'})


def _real_dtype_error(
    must_have_dtype: _DTypeLike | tuple[_DTypeLike, ...] | list[_DTypeLike] | None, /
) -> TypeError | None:
    """Return the error for a ``must_have_dtype`` with no real numbers, or None if it has some."""
    if must_have_dtype is None:
        return None
    given = must_have_dtype if isinstance(must_have_dtype, (tuple, list)) else [must_have_dtype]
    if any(_issubdtype(real, base) for real in 'bhilqBHILQefdg' for base in given):
        return None
    return TypeError(
        f'must_have_dtype={reprlib.repr(must_have_dtype)} and must_be_real=True cannot both be met.'
    )


def _dtype_out_error(dtype_out: _DTypeLike | None, /) -> TypeError | None:
    """Return the error for a ``dtype_out`` that no array can have, or None if one can."""
    try:
        if dtype_out is not None:
            _dtype(dtype_out)
    except TypeError:
        got = reprlib.repr(dtype_out)
        return TypeError(f'dtype_out must be a dtype that an array can have. Got {got} instead.')
    return None


def _astype(array: npt.NDArray[_AnyScalar], dtype: _DTypeLike, /) -> npt.NDArray[_AnyScalar]:
    """Cast an array to a dtype without copying, typing what NumPy leaves as ``Any``."""
    return cast('npt.NDArray[_AnyScalar]', array.astype(dtype, copy=False))


def _supports_same_value() -> bool:
    """Return whether NumPy casts with ``casting='same_value'`` and rejects without a warning."""
    try:
        np.empty(0).astype(int, casting='same_value')
    except (TypeError, ValueError):
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            np.array([2.0**63]).astype(np.int64, casting='same_value')
    except ValueError:
        return True
    except RuntimeWarning:
        return False
    return False


_SAME_VALUE = _supports_same_value()


def _astype_same_value(
    array: npt.NDArray[_AnyScalar], dtype: _DTypeLike, /
) -> npt.NDArray[_AnyScalar] | None:
    """Cast a real array to an integer dtype without copying, or return None if a value changes."""
    source = array.dtype
    # NumPy checks only native byte order, and rejects whole float16 values
    if (
        _SAME_VALUE
        and type(array) is np.ndarray
        and source.isnative
        and (source.kind in 'iu' or source.char in 'fd')
        and (isinstance(dtype, type) or _dtype(dtype).isnative)
    ):
        try:
            integer = cast('np.dtype[np.int64]', dtype)
            out = array.astype(integer, casting='same_value', copy=False)
        except ValueError:
            return None
        return cast('npt.NDArray[_AnyScalar]', out)
    if not _is_unchanged_as_integer(array, cast('_Limits', _integer_limits(dtype))):
        return None
    with np.errstate(invalid='ignore'):
        return _astype(array, dtype)


def _is_unchanged_as_integer(array: npt.NDArray[np.generic[object]], limits: _Limits, /) -> bool:
    """Return whether every value of a real array is a whole number within integer limits."""
    if not array.size or (isinstance(array, np.ma.MaskedArray) and not array.count()):
        return True
    lowest, highest = limits
    low, high = _span(array)
    if not lowest - 1 < low <= high < highest + 1:
        return False
    if array.dtype.kind != 'f':
        return True
    floats = cast('npt.NDArray[np.float64]', array)
    return bool(np.all(np.ma.filled(floats == np.trunc(floats), fill_value=True)))


def _astype_integer(
    array: npt.NDArray[_AnyScalar], dtype: _DTypeLike, name: str, given: object, /
) -> npt.NDArray[_AnyScalar]:
    """Cast a real array to an integer dtype without copying, raising if any value would change."""
    out = _astype_same_value(array, dtype)
    if out is not None:
        return out
    _check_integer_fits(array, cast('_Limits', _integer_limits(dtype)), dtype, name, given)
    floor = np.floor(cast('npt.NDArray[np.float64]', array))
    got = _got_first(array, np.asanyarray(array == floor))
    msg = f'{name} values must all be integers to have dtype {_dtype_of(dtype).name}.{got}'
    raise ValueError(msg)


def _validate_any(arr: _AnyArrayLikeOrScalar, /, **kwargs: Unpack[_AllKwargs]) -> _AnyArrayOut:
    """Forward to ``validate_array``; a ``must_be_real`` typed ``bool`` selects no overload."""
    return validate_array(cast('_ArrayLikeOrScalar', arr), **kwargs)


if not TYPE_CHECKING:
    accelerate(
        globals(),
        [
            'validate_array',
            'validate_axes',
            'validate_rotation',
            'validate_transform4x4',
            'validate_transform3x3',
            'validate_number',
            'validate_data_range',
            'validate_arrayNx3',
            'validate_arrayN',
            'validate_arrayN_unsigned',
            'validate_array3',
            'validate_dimensionality',
        ],
    )
