"""Typing cases for validate_array."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import numpy.typing as npt
from type_assert import assert_types
from type_assert import expect

if TYPE_CHECKING:
    from collections.abc import Sequence

from pyvista_validation import validate_array
from pyvista_validation._typing import VectorLikeBool
from pyvista_validation._typing import VectorLikeInt
from pyvista_validation._typing import _AnyDType
from pyvista_validation._typing import _AnyScalar
from pyvista_validation._typing import _ArrayLikeOrScalar
from pyvista_validation._typing import _Floating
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

_ArrayOut = npt.NDArray[_Scalar] | _ToList | _ToTuple
_AnyArrayOut = npt.NDArray[_AnyDType] | _ToAnyList | _ToAnyTuple


def flag() -> bool:
    """Return a bool no type checker can narrow to a literal."""
    return False


assert_types(validate_array(np.array([1.5], dtype=np.float32)), npt.NDArray[np.float32])
assert_types(validate_array([]), npt.NDArray[np.float64])
assert_types(validate_array(np.ones(2) > 0, must_be_real=False), npt.NDArray[np.bool_])
assert_types(validate_array([True, False], must_be_real=False), npt.NDArray[np.bool_])
assert_types(validate_array([1, 2]), npt.NDArray[np.int64])
assert_types(validate_array([1.5, 2.5]), npt.NDArray[np.float64])
assert_types(validate_array(['a', 'b'], must_be_real=False), npt.NDArray[np.str_])
assert_types(validate_array([1, 2], dtype_out=np.float32), npt.NDArray[np.float32])
assert_types(validate_array([1, 2], dtype_out=bool), npt.NDArray[np.bool_])
assert_types(validate_array([1, 2], dtype_out=int), npt.NDArray[np.int64])
assert_types(validate_array([1, 2], dtype_out=float), npt.NDArray[np.float64])
assert_types(validate_array([1, 2], dtype_out='float32'), npt.NDArray[_Scalar])
assert_types(
    validate_array(['a', 'b'], must_be_real=False, dtype_out='U1'),
    npt.NDArray[_AnyScalar],
)
assert_types(validate_array([], to_list=True), _ToListFloat)
assert_types(validate_array([True, False], must_be_real=False, to_list=True), _ToListBool)
assert_types(validate_array([1, 2], to_list=True), _ToListInt)
assert_types(validate_array([1.5, 2.5], to_list=True), _ToListFloat)
assert_types(validate_array(['a', 'b'], must_be_real=False, to_list=True), _ToListStr)
assert_types(validate_array([1, 2], dtype_out=bool, to_list=True), _ToListBool)
assert_types(validate_array([1, 2], dtype_out=int, to_list=True), _ToListInt)
assert_types(validate_array([1, 2], dtype_out=float, to_list=True), _ToListFloat)
assert_types(validate_array([1, 2], dtype_out='float32', to_list=True), _ToList)
assert_types(
    validate_array(['a', 'b'], must_be_real=False, dtype_out='U1', to_list=True),
    _ToAnyList,
)
assert_types(validate_array([], to_tuple=True), _ToTupleFloat)
assert_types(validate_array([True, False], must_be_real=False, to_tuple=True), _ToTupleBool)
assert_types(validate_array([1, 2], to_tuple=True), _ToTupleInt)
assert_types(validate_array([1.5, 2.5], to_tuple=True), _ToTupleFloat)
assert_types(validate_array(['a', 'b'], must_be_real=False, to_tuple=True), _ToTupleStr)
assert_types(validate_array([1, 2], dtype_out=bool, to_tuple=True), _ToTupleBool)
assert_types(validate_array([1, 2], dtype_out=int, to_tuple=True), _ToTupleInt)
assert_types(validate_array([1, 2], dtype_out=float, to_tuple=True), _ToTupleFloat)
assert_types(validate_array([1, 2], dtype_out='float32', to_tuple=True), _ToTuple)
assert_types(
    validate_array(['a', 'b'], must_be_real=False, dtype_out='U1', to_tuple=True),
    _ToAnyTuple,
)
assert_types(validate_array([1, 2], to_list=flag()), _ArrayOut)
assert_types(validate_array(['a', 'b'], must_be_real=False, to_list=flag()), _AnyArrayOut)


# An argument whose type spans an array and sequences of the same scalar keeps that scalar.
def float32_matrix() -> npt.NDArray[np.float32] | Sequence[Sequence[np.float32]]:
    """Return a value typed as either an array or a nested sequence."""
    return np.ones((2, 2), dtype=np.float32)


def floating_matrix() -> npt.NDArray[_Floating] | Sequence[Sequence[float]]:
    """Return a value typed as either a floating array or a nested sequence of floats."""
    return np.ones((2, 2))


assert_types(validate_array(float32_matrix()), npt.NDArray[np.float32])
assert_types(validate_array(floating_matrix(), to_list=True), _ToListFloat)


def index_like() -> int | VectorLikeInt | VectorLikeBool:
    """Return a value typed as an index or a mask."""
    return [1, 2]


# A union of integer array-likes that admits booleans adds only bool to the integer dtype.
assert_types(validate_array(index_like(), must_be_real=False), npt.NDArray[np.integer | np.bool_])


def any_array_like() -> _ArrayLikeOrScalar:
    """Return a value typed as broadly as the parameter that accepts it."""
    return [1, 2]


# Saying the array is one-dimensional narrows the list and tuple results to a flat container.
assert_types(validate_array([1, 2], must_have_ndim=1, to_list=True), list[int])
assert_types(validate_array([1.5, 2.5], must_have_ndim=1, to_list=True), list[float])
assert_types(
    validate_array([True], must_have_ndim=1, must_be_real=False, to_list=True), list[bool]
)
assert_types(validate_array(['a'], must_have_ndim=1, must_be_real=False, to_list=True), list[str])
assert_types(validate_array([1, 2], must_have_ndim=1, to_tuple=True), tuple[int, ...])
assert_types(validate_array([1.5], must_have_ndim=1, to_tuple=True), tuple[float, ...])
assert_types(
    validate_array([True], must_have_ndim=1, must_be_real=False, to_tuple=True), tuple[bool, ...]
)
assert_types(
    validate_array(['a'], must_have_ndim=1, must_be_real=False, to_tuple=True), tuple[str, ...]
)


def length() -> int:
    """Return a length the type checker cannot read."""
    return 2


def anything() -> Any:
    """Return a pair typed as anything."""
    return [3, 1]


def three() -> Any:
    """Return three numbers typed as anything."""
    return [3, 1, 2]


def any_three() -> _ArrayLikeOrScalar:
    """Return three numbers typed as broadly as the parameter that accepts them."""
    return [1, 2, 3]


# A length of two or three as the shape gives a tuple of that many elements.
assert_types(validate_array([1, 2], must_have_shape=2, to_tuple=True), tuple[int, int])
assert_types(validate_array([1.5, 2.5], must_have_shape=2, to_tuple=True), tuple[float, float])
assert_types(validate_array([1, 2, 3], must_have_shape=3, to_tuple=True), tuple[int, int, int])
assert_types(
    validate_array(np.array([1.5, 2.5, 3.5]), must_have_shape=3, to_tuple=True),
    tuple[float, float, float],
)
assert_types(
    validate_array([True, False], must_have_shape=2, must_be_real=False, to_tuple=True),
    tuple[bool, bool],
)
assert_types(
    validate_array(['a', 'b'], must_have_shape=2, must_be_real=False, to_tuple=True),
    tuple[str, str],
)
assert_types(
    validate_array(anything(), must_have_shape=2, dtype_out=float, to_tuple=True),
    tuple[float, float],
)
assert_types(
    validate_array(anything(), must_have_shape=2, dtype_out=int, to_tuple=True), tuple[int, int]
)
assert_types(
    validate_array([1, 0], must_have_shape=2, dtype_out=bool, to_tuple=True), tuple[bool, bool]
)
assert_types(
    validate_array(any_array_like(), must_have_shape=2, to_tuple=True),
    tuple[bool, bool] | tuple[int, int] | tuple[float, float],
)

# Any other length as the shape gives a flat list or tuple.
assert_types(validate_array([1, 2], must_have_shape=length(), to_tuple=True), tuple[int, ...])
assert_types(
    validate_array([1.5, 2.5], must_have_shape=length(), to_tuple=True), tuple[float, ...]
)
assert_types(
    validate_array([1, 2], must_have_shape=length(), dtype_out=float, to_tuple=True),
    tuple[float, ...],
)
assert_types(validate_array([1, 2], must_have_shape=2, to_list=True), list[int])
assert_types(validate_array([1.5, 2.5], must_have_shape=length(), to_list=True), list[float])
assert_types(
    validate_array(['a', 'b'], must_have_shape=2, must_be_real=False, to_list=True), list[str]
)
assert_types(
    validate_array(any_array_like(), must_have_shape=length(), dtype_out=float, to_list=True),
    list[float],
)
assert_types(
    validate_array([True, False, True], must_have_shape=3, must_be_real=False, to_tuple=True),
    tuple[bool, bool, bool],
)
assert_types(
    validate_array(['a', 'b', 'c'], must_have_shape=3, must_be_real=False, to_tuple=True),
    tuple[str, str, str],
)
assert_types(
    validate_array([1, 0, 1], must_have_shape=3, dtype_out=bool, to_tuple=True),
    tuple[bool, bool, bool],
)
assert_types(
    validate_array(three(), must_have_shape=3, dtype_out=int, to_tuple=True),
    tuple[int, int, int],
)
assert_types(
    validate_array(three(), must_have_shape=3, dtype_out=float, to_tuple=True),
    tuple[float, float, float],
)
assert_types(
    validate_array(any_three(), must_have_shape=3, to_tuple=True),
    tuple[bool, bool, bool] | tuple[int, int, int] | tuple[float, float, float],
)
assert_types(
    validate_array([True, False], must_have_shape=length(), must_be_real=False, to_tuple=True),
    tuple[bool, ...],
)
assert_types(
    validate_array(['a', 'b'], must_have_shape=length(), must_be_real=False, to_tuple=True),
    tuple[str, ...],
)
assert_types(
    validate_array([1, 0], must_have_shape=length(), dtype_out=bool, to_tuple=True),
    tuple[bool, ...],
)
assert_types(
    validate_array(anything(), must_have_shape=length(), dtype_out=int, to_tuple=True),
    tuple[int, ...],
)
assert_types(
    validate_array(any_array_like(), must_have_shape=length(), to_tuple=True),
    tuple[bool, ...] | tuple[int, ...] | tuple[float, ...],
)
assert_types(
    validate_array([True, False], must_have_shape=2, must_be_real=False, to_list=True), list[bool]
)
assert_types(validate_array([1, 0], must_have_shape=2, dtype_out=bool, to_list=True), list[bool])
assert_types(
    validate_array(anything(), must_have_shape=length(), dtype_out=int, to_list=True), list[int]
)
assert_types(
    validate_array(any_array_like(), must_have_shape=length(), to_list=True),
    list[bool] | list[int] | list[float],
)
# A shape changed after the check keeps the broad type.
assert_types(
    validate_array([1, 2], must_have_shape=2, reshape_to=(1, 2), to_tuple=True), _ToTupleInt
)
assert_types(
    validate_array([1.5, 2.5], must_have_shape=2, reshape_to=(2, 1), to_tuple=True),
    _ToTupleFloat,
)
assert_types(
    validate_array([1, 2], must_have_shape=2, broadcast_to=(3, 2), to_tuple=True), _ToTupleInt
)
assert_types(
    validate_array([1, 2], must_have_shape=2, broadcast_to=(3, 2), to_list=True), _ToListInt
)
assert_types(
    validate_array([1.5, 2.5], must_have_shape=2, reshape_to=(2, 1), to_list=True), _ToListFloat
)
assert_types(
    validate_array([1, 2], must_have_shape=2, dtype_out=float, reshape_to=(1, 2), to_tuple=True),
    _ToTupleFloat,
)
assert_types(
    validate_array(any_array_like(), must_have_shape=2, reshape_to=(1, 2), to_tuple=True),
    _ToTuple,
)
assert_types(
    validate_array([1, 2], must_have_ndim=1, dtype_out=float, to_tuple=True), tuple[float, ...]
)
assert_types(validate_array([1, 2], must_have_ndim=1, dtype_out=int, to_list=True), list[int])
assert_types(
    validate_array(any_array_like(), must_have_ndim=1, to_list=True),
    list[bool] | list[int] | list[float],
)
assert_types(
    validate_array(any_array_like(), must_have_ndim=1, to_tuple=True),
    tuple[bool, ...] | tuple[int, ...] | tuple[float, ...],
)


def integer_array_or_list() -> npt.NDArray[np.intp] | list[int]:
    """Return a value typed as a union of two integer array-likes."""
    return [1, 2]


# A union of integer array-likes keeps an integer dtype, which ty does not infer.
assert_types(
    validate_array(integer_array_or_list()),
    expect(mypy=npt.NDArray[np.integer], ty=Any),
)
