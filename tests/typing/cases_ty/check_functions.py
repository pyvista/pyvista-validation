"""Typing cases for the check functions that only ty infers this way."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np
import numpy.typing as npt
from type_assert import assert_types

from pyvista_validation import check_ndim
from pyvista_validation._typing import _AnyScalar
from pyvista_validation._typing import _Array0D
from pyvista_validation._typing import _Array1D
from pyvista_validation._typing import _Array2D
from pyvista_validation._typing import _Array3D
from pyvista_validation._typing import _Floating
from pyvista_validation._typing import _Integer
from pyvista_validation._typing import _Real
from pyvista_validation.check import _is_floating
from pyvista_validation.check import _is_integer
from pyvista_validation.check import _is_ndim
from pyvista_validation.check import _is_real

# ty_extensions exists only for ty, so a stand-in is used when a case runs.
if TYPE_CHECKING:
    from ty_extensions import Intersection
else:

    class Intersection:
        """Stand in for ty's intersection with its first member."""

        def __class_getitem__(cls, members: tuple[object, ...]) -> object:
            """Return the first member."""
            return members[0]


ONES: npt.NDArray[np.float64] = np.ones(2)
MATRIX: npt.NDArray[np.int64] = np.array([[0, 1], [2, 3]])
SCALAR: npt.NDArray[np.float64] = np.array(1.0)
CUBE: npt.NDArray[np.float64] = np.zeros((2, 2, 2))
ANY_FLOATS: npt.NDArray[Any] = np.ones(2)
ANY_INTS: npt.NDArray[Any] = np.ones(2, dtype=np.int32)
ANY_BOOLS: npt.NDArray[Any] = np.ones(2, dtype=bool)
F32_OR_TEXT = cast('npt.NDArray[np.float32] | npt.NDArray[np.str_]', np.ones(2, dtype=np.float32))
I16_OR_TEXT = cast('npt.NDArray[np.int16] | npt.NDArray[np.str_]', np.ones(2, dtype=np.int16))

# A union of dtypes is narrowed to the rank over every scalar type.
assert_types(check_ndim(F32_OR_TEXT, 1), _Array1D[_AnyScalar])

# The dtype predicates narrow the array they return True for to an intersection with the dtype.
assert_types(
    ANY_FLOATS if _is_floating(ANY_FLOATS) else None,
    Intersection[npt.NDArray[Any], npt.NDArray[_Floating]] | None,
)
assert_types(
    ANY_INTS if _is_floating(ANY_INTS) else None,
    Intersection[npt.NDArray[Any], npt.NDArray[_Floating]] | None,
)
assert_types(
    F32_OR_TEXT if _is_floating(F32_OR_TEXT) else None,
    npt.NDArray[np.float32] | Intersection[npt.NDArray[np.str_], npt.NDArray[_Floating]] | None,
)
assert_types(
    ANY_INTS if _is_integer(ANY_INTS) else None,
    Intersection[npt.NDArray[Any], npt.NDArray[_Integer]] | None,
)
assert_types(
    I16_OR_TEXT if _is_integer(I16_OR_TEXT) else None,
    npt.NDArray[np.int16] | Intersection[npt.NDArray[np.str_], npt.NDArray[_Integer]] | None,
)
assert_types(
    ANY_INTS if _is_real(ANY_INTS) else None,
    Intersection[npt.NDArray[Any], npt.NDArray[_Real]] | None,
)
assert_types(
    ANY_BOOLS if _is_real(ANY_BOOLS) else None,
    Intersection[npt.NDArray[Any], npt.NDArray[_Real]] | None,
)
assert_types(
    F32_OR_TEXT if _is_real(F32_OR_TEXT) else None,
    npt.NDArray[np.float32] | Intersection[npt.NDArray[np.str_], npt.NDArray[_Real]] | None,
)

# The rank predicate narrows the array it returns True for to an intersection with the rank.
assert_types(
    SCALAR if _is_ndim(SCALAR, 0) else None,
    Intersection[npt.NDArray[np.float64], _Array0D[np.float64]] | None,
)
assert_types(
    ONES if _is_ndim(ONES, 1) else None,
    Intersection[npt.NDArray[np.float64], _Array1D[np.float64]] | None,
)
assert_types(
    MATRIX if _is_ndim(MATRIX, 2) else None,
    Intersection[npt.NDArray[np.int64], _Array2D[np.int64]] | None,
)
assert_types(
    CUBE if _is_ndim(CUBE, 3) else None,
    Intersection[npt.NDArray[np.float64], _Array3D[np.float64]] | None,
)
assert_types(
    ANY_FLOATS if _is_ndim(ANY_FLOATS, 1) else None,
    Intersection[npt.NDArray[Any], _Array1D[Any]] | None,
)
