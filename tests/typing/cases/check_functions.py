"""Typing cases for the check functions, which return their input typed as what they checked."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Sequence
import numbers
from typing import TYPE_CHECKING
from typing import Any
from typing import Never
from typing import cast

import numpy as np
import numpy.typing as npt
from type_assert import assert_types
from type_assert import error
from type_assert import expect

from pyvista_validation import check_contains
from pyvista_validation import check_finite
from pyvista_validation import check_greater_than
from pyvista_validation import check_instance
from pyvista_validation import check_integer
from pyvista_validation import check_iterable
from pyvista_validation import check_iterable_items
from pyvista_validation import check_length
from pyvista_validation import check_less_than
from pyvista_validation import check_ndim
from pyvista_validation import check_nonnegative
from pyvista_validation import check_number
from pyvista_validation import check_range
from pyvista_validation import check_real
from pyvista_validation import check_sequence
from pyvista_validation import check_shape
from pyvista_validation import check_sorted
from pyvista_validation import check_string
from pyvista_validation import check_subdtype
from pyvista_validation import check_type
from pyvista_validation import check_unique
from pyvista_validation._typing import _AnyDType
from pyvista_validation._typing import _AnyScalar
from pyvista_validation._typing import _Array0D
from pyvista_validation._typing import _Array1D
from pyvista_validation._typing import _Array2D
from pyvista_validation._typing import _Array3D
from pyvista_validation._typing import _Floating
from pyvista_validation._typing import _Integer
from pyvista_validation._typing import _Real
from pyvista_validation._typing import _Scalar
from pyvista_validation.check import _dtype_of
from pyvista_validation.check import _is_floating
from pyvista_validation.check import _is_integer
from pyvista_validation.check import _is_ndim
from pyvista_validation.check import _is_real
from pyvista_validation.check import _issubdtype
from pyvista_validation.check import _Shape
from pyvista_validation.check import _shape_of
from pyvista_validation.check import _union_members
from pyvista_validation.check import _validate_real_value
from pyvista_validation.check import _validate_shape_value

if TYPE_CHECKING:
    from ty_extensions import Intersection  # type: ignore[import-not-found]  # noqa: F401

# Declared rather than inferred, so a case reads the array type it names.
ONES: npt.NDArray[np.float64] = np.ones(2)
INTS: npt.NDArray[np.int64] = np.ones(2, dtype=np.int64)
MATRIX: npt.NDArray[np.int64] = np.array([[0, 1], [2, 3]])
SCALAR: npt.NDArray[np.float64] = np.array(1.0)
CUBE: npt.NDArray[np.float64] = np.zeros((2, 2, 2))
TEXT: npt.NDArray[np.str_] = np.array(['a', 'b'])
# Arrays whose dtype a type checker cannot see, as np.asarray returns them.
ANY_FLOATS: npt.NDArray[Any] = np.ones(2)
ANY_INTS: npt.NDArray[Any] = np.ones(2, dtype=np.int32)
ANY_BOOLS: npt.NDArray[Any] = np.ones(2, dtype=bool)
ANY_INTEGERS = cast('npt.NDArray[np.integer[Any]]', np.ones(2, dtype=np.int32))
REALS_OR_BOOLS = cast(
    'npt.NDArray[np.floating[Any] | np.integer[Any] | np.bool_]', np.ones((2, 2))
)
# Arrays typed with a union of dtypes.
SCALAR_DTYPES = cast('npt.NDArray[_Scalar]', np.ones(2, dtype=np.uint8))
F32_OR_TEXT = cast('npt.NDArray[np.float32] | npt.NDArray[np.str_]', np.ones(2, dtype=np.float32))
I16_OR_TEXT = cast('npt.NDArray[np.int16] | npt.NDArray[np.str_]', np.ones(2, dtype=np.int16))


def rank() -> int:
    """Return a rank no type checker can narrow to a literal."""
    return 1


def integer() -> int:
    """Return an int no type checker can narrow to a literal."""
    return 1


def real() -> float:
    """Return a float typed as the annotation ``float``."""
    return 1.5


def text() -> str:
    """Return a string no type checker can narrow to a literal."""
    return 'b'


def dtype_name() -> str:
    """Return a dtype name no type checker can narrow to a literal."""
    return 'f8'


def float_type() -> type[float]:
    """Return the float type as a class no type checker can narrow."""
    return float


def unknown() -> object:
    """Return a list typed as nothing more than an object, for the checks that narrow it."""
    return [1, 2]


def unknown_str() -> object:
    """Return a string typed as an object."""
    return 'a'


def unknown_number() -> object:
    """Return a number typed as an object."""
    return 1


# The input comes back with its own type.
assert_types(check_subdtype(ONES, np.floating), npt.NDArray[np.float64])
assert_types(check_subdtype(float_type(), (np.floating, np.integer)), type[float])
assert_types(check_subdtype(dtype_name(), [np.floating]), str)
assert_types(check_subdtype([1, 2], np.integer), list[int])
assert_types(check_real([1.0]), list[float])
assert_types(check_real(ONES), npt.NDArray[np.float64])
assert_types(check_real(integer()), int)
assert_types(check_real(TEXT), Never)
assert_types(check_real(np.ones(2, dtype=bool)), Never)
assert_types(check_real(['a']), Never)
assert_types(check_real(True), Never)
assert_types(check_sorted([1, 2]), list[int])
assert_types(check_sorted(MATRIX, axis=None), npt.NDArray[np.int64])
assert_types(check_sorted(MATRIX, axis=0), npt.NDArray[np.int64])
assert_types(check_sorted([2, 1], ascending=False, strict=True), list[int])
assert_types(check_sorted(TEXT), npt.NDArray[np.str_])
assert_types(check_sorted(['a', 'b']), list[str])
assert_types(check_unique([1, 2]), list[int])
assert_types(check_unique([1.0, 2.0], equal_nan=False), list[float])
assert_types(check_unique(MATRIX), npt.NDArray[np.int64])
assert_types(check_unique(TEXT), npt.NDArray[np.str_])
assert_types(check_finite(real()), float)
assert_types(check_finite(ONES), npt.NDArray[np.float64])
assert_types(check_integer([1.0, 2.0]), list[float])
assert_types(check_integer(INTS, strict=True), npt.NDArray[np.int64])
assert_types(check_nonnegative([0, 1]), list[int])
assert_types(check_greater_than([1, 2], 0), list[int])
assert_types(check_greater_than([1, 2], np.float32(0.5)), list[int])
assert_types(check_greater_than([1, 2], 1, strict=False), list[int])
assert_types(check_less_than([1, 2], 3), list[int])
assert_types(check_less_than([1, 2], np.int8(2), strict=False), list[int])
assert_types(check_range([1], [0, 2]), list[int])
assert_types(check_range(ONES, np.array([0.0, 2.0]), strict_lower=True), npt.NDArray[np.float64])
assert_types(check_shape([1, 2], 2), list[int])
assert_types(check_shape([1, 2], [(2,), (3,)]), list[int])
assert_types(check_shape(integer(), ()), int)
assert_types(check_shape(TEXT, 2), npt.NDArray[np.str_])
assert_types(check_ndim([1], 1), list[int])
assert_types(check_ndim([[1]], [1, 2]), list[list[int]])
assert_types(check_ndim(MATRIX, range(3)), npt.NDArray[np.int64])
assert_types(check_ndim(['a'], 1), list[str])
# A literal rank narrows an array's shape type and keeps its dtype.
assert_types(check_ndim(SCALAR, 0), _Array0D[np.float64])
assert_types(check_ndim(ONES, 1), _Array1D[np.float64])
assert_types(check_ndim(MATRIX, 2), _Array2D[np.int64])
assert_types(check_ndim(CUBE, 3), _Array3D[np.float64])
assert_types(check_ndim(TEXT, 1), _Array1D[np.str_])
assert_types(check_ndim(ANY_FLOATS, 1), _Array1D[Any])
assert_types(check_ndim(np.asarray([1.0]), 1), _Array1D[np.float64])
# Abstract NumPy dtypes, as the array-like aliases spell them, keep their type.
assert_types(check_ndim(ANY_INTEGERS, 1), _Array1D[np.integer[Any]])
assert_types(
    check_ndim(REALS_OR_BOOLS, 2), _Array2D[np.floating[Any] | np.integer[Any] | np.bool_]
)
assert_types(check_ndim(ONES, (1, 2)), npt.NDArray[np.float64])
assert_types(check_ndim(ONES, rank()), npt.NDArray[np.float64])
assert_types(check_number(integer()), int)
assert_types(check_number(real()), float)
assert_types(check_number(np.int32(1)), np.int32)
assert_types(check_string(text()), str)
assert_types(check_sequence([1]), list[int])
assert_types(check_iterable((integer(),)), tuple[int])
assert_types(check_instance(1, int), int)
assert_types(check_instance(1, (int, float)), int | float)
assert_types(check_instance(integer(), int | float), int)
assert_types(check_type(1, int), int)
assert_types(check_type(1, (int, float)), int | float)
assert_types(check_type(integer(), int | float), int)
assert_types(check_iterable_items([1, 2], int), list[int])
assert_types(
    check_iterable_items((integer(), real()), (int, float), allow_subclass=False),
    tuple[int, float],
)
assert_types(check_contains([1, 2], must_contain=integer()), int)
assert_types(check_contains('abc', must_contain=text()), str)
assert_types(check_length([1, 2], exact_length=2), list[int])
assert_types(check_length([1, 2], exact_length=[1, 2], min_length=1, max_length=2), list[int])
assert_types(check_length((integer(), integer()), must_be_1d=True), tuple[int, int])
assert_types(check_length(real(), allow_scalar=True), float)
assert_types(check_length(SCALAR, allow_scalar=True), npt.NDArray[np.float64])

# An input of unknown type comes back narrowed to what the check established.
assert_types(check_number(unknown_number()), numbers.Number)
assert_types(check_string(unknown_str()), str)
assert_types(check_sequence(unknown()), Sequence[object])
assert_types(check_iterable(unknown()), Iterable[object])
assert_types(check_instance(unknown_str(), str), str)
assert_types(check_instance(unknown_number(), (int, float)), int | float)
assert_types(check_instance(unknown_number(), (int, float, str)), int | float | str)
assert_types(check_instance(unknown(), int | list), object)
assert_types(check_type(unknown_number(), int), int)
assert_types(check_iterable_items(unknown(), int), Iterable[int])
assert_types(check_iterable_items(unknown(), (int, float)), Iterable[object])

# Helpers.
assert_types(_validate_real_value(1.0), npt.NDArray[_Scalar])
assert_types(_validate_real_value(np.int32(1)), npt.NDArray[_Scalar])
assert_types(_validate_shape_value((1, 2)), _Shape)
assert_types(_validate_shape_value(3), _Shape)
assert_types(_validate_shape_value(()), _Shape)
# np.generic cannot be subscripted at runtime, so the type is quoted: the checker holds the
# case to it and the runtime half is skipped.
assert_types(_dtype_of(np.zeros(2)), 'np.dtype[np.generic[object]]')
assert_types(_dtype_of('f8'), 'np.dtype[np.generic[object]]')
assert_types(_dtype_of(TEXT), 'np.dtype[np.generic[object]]')
assert_types(_shape_of([1, 2]), tuple[int, ...])
assert_types(_shape_of(['a', 'b']), tuple[int, ...])
assert_types(_issubdtype(np.dtype('f8'), np.floating), bool)
assert_types(_union_members(int | float), tuple[type[object], ...])

# A dtype predicate narrows an array typed with a union of dtypes to the ones it admits.
assert_types(SCALAR_DTYPES if _is_integer(SCALAR_DTYPES) else None, npt.NDArray[_Integer] | None)

# A union of dtypes is narrowed to the rank over every scalar type, which mypy keeps as a union.
assert_types(check_ndim(F32_OR_TEXT, 1), expect(mypy=_Array1D[_AnyDType], ty=_Array1D[_AnyScalar]))

# The dtype predicates narrow the array they return True for, which ty states as an intersection.
assert_types(
    ANY_FLOATS if _is_floating(ANY_FLOATS) else None,
    expect(
        mypy=npt.NDArray[_Floating] | None,
        ty='Intersection[npt.NDArray[Any], npt.NDArray[_Floating]] | None',
    ),
)
assert_types(
    ANY_INTS if _is_floating(ANY_INTS) else None,
    expect(
        mypy=npt.NDArray[_Floating] | None,
        ty='Intersection[npt.NDArray[Any], npt.NDArray[_Floating]] | None',
    ),
)
assert_types(
    F32_OR_TEXT if _is_floating(F32_OR_TEXT) else None,
    expect(
        mypy=npt.NDArray[np.float32] | None,
        ty=(
            'npt.NDArray[np.float32]'
            ' | Intersection[npt.NDArray[np.str_], npt.NDArray[_Floating]] | None'
        ),
    ),
)
assert_types(
    ANY_INTS if _is_integer(ANY_INTS) else None,
    expect(
        mypy=npt.NDArray[_Integer] | None,
        ty='Intersection[npt.NDArray[Any], npt.NDArray[_Integer]] | None',
    ),
)
assert_types(
    I16_OR_TEXT if _is_integer(I16_OR_TEXT) else None,
    expect(
        mypy=npt.NDArray[np.int16] | None,
        ty=(
            'npt.NDArray[np.int16]'
            ' | Intersection[npt.NDArray[np.str_], npt.NDArray[_Integer]] | None'
        ),
    ),
)
assert_types(
    ANY_INTS if _is_real(ANY_INTS) else None,
    expect(
        mypy=npt.NDArray[_Real] | None,
        ty='Intersection[npt.NDArray[Any], npt.NDArray[_Real]] | None',
    ),
)
assert_types(
    ANY_BOOLS if _is_real(ANY_BOOLS) else None,
    expect(
        mypy=npt.NDArray[_Real] | None,
        ty='Intersection[npt.NDArray[Any], npt.NDArray[_Real]] | None',
    ),
)
assert_types(
    F32_OR_TEXT if _is_real(F32_OR_TEXT) else None,
    expect(
        mypy=npt.NDArray[np.float32] | None,
        ty=(
            'npt.NDArray[np.float32]'
            ' | Intersection[npt.NDArray[np.str_], npt.NDArray[_Real]] | None'
        ),
    ),
)

# The rank predicate narrows the array it returns True for, which ty states as an intersection.
assert_types(
    SCALAR if _is_ndim(SCALAR, 0) else None,
    expect(
        mypy=_Array0D[np.float64] | None,
        ty='Intersection[npt.NDArray[np.float64], _Array0D[np.float64]] | None',
    ),
)
assert_types(
    ONES if _is_ndim(ONES, 1) else None,
    expect(
        mypy=_Array1D[np.float64] | None,
        ty='Intersection[npt.NDArray[np.float64], _Array1D[np.float64]] | None',
    ),
)
assert_types(
    MATRIX if _is_ndim(MATRIX, 2) else None,
    expect(
        mypy=_Array2D[np.int64] | None,
        ty='Intersection[npt.NDArray[np.int64], _Array2D[np.int64]] | None',
    ),
)
assert_types(
    CUBE if _is_ndim(CUBE, 3) else None,
    expect(
        mypy=_Array3D[np.float64] | None,
        ty='Intersection[npt.NDArray[np.float64], _Array3D[np.float64]] | None',
    ),
)
assert_types(
    ANY_FLOATS if _is_ndim(ANY_FLOATS, 1) else None,
    expect(
        mypy=_Array1D[Any] | None,
        ty='Intersection[npt.NDArray[Any], _Array1D[Any]] | None',
    ),
)
assert_types(
    F32_OR_TEXT if _is_ndim(F32_OR_TEXT, 1) else None,
    expect(
        mypy=_Array1D[np.float32] | _Array1D[np.str_] | None,
        ty=(
            'Intersection[npt.NDArray[np.float32], _Array1D[_AnyScalar]]'
            ' | Intersection[npt.NDArray[np.str_], _Array1D[_AnyScalar]] | None'
        ),
    ),
)

# A predicate call is a bool to mypy, and to ty a TypeIs form that cannot be written.
assert_types(_is_floating(ONES), expect(mypy=bool, ty=error('assert-type-unspellable-subtype')))
assert_types(_is_ndim(ONES, 1), expect(mypy=bool, ty=error('assert-type-unspellable-subtype')))
