"""Typing cases for the check functions that only mypy infers this way."""

from __future__ import annotations

from typing import Any
from typing import cast

import numpy as np
import numpy.typing as npt
from type_assert import assert_types

from pyvista_validation import check_ndim
from pyvista_validation._typing import _AnyDType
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

ONES: npt.NDArray[np.float64] = np.ones(2)
MATRIX: npt.NDArray[np.int64] = np.array([[0, 1], [2, 3]])
SCALAR: npt.NDArray[np.float64] = np.array(1.0)
CUBE: npt.NDArray[np.float64] = np.zeros((2, 2, 2))
ANY_FLOATS: npt.NDArray[Any] = np.ones(2)
ANY_INTS: npt.NDArray[Any] = np.ones(2, dtype=np.int32)
ANY_BOOLS: npt.NDArray[Any] = np.ones(2, dtype=bool)
F32_OR_TEXT = cast('npt.NDArray[np.float32] | npt.NDArray[np.str_]', np.ones(2, dtype=np.float32))
I16_OR_TEXT = cast('npt.NDArray[np.int16] | npt.NDArray[np.str_]', np.ones(2, dtype=np.int16))

# A union of dtypes is narrowed to the rank over every scalar type; _is_ndim keeps the union.
assert_types(check_ndim(F32_OR_TEXT, 1), _Array1D[_AnyDType])

# The dtype predicates narrow the array they return True for, keeping a dtype it already has.
assert_types(ANY_FLOATS if _is_floating(ANY_FLOATS) else None, npt.NDArray[_Floating] | None)
assert_types(ANY_INTS if _is_floating(ANY_INTS) else None, npt.NDArray[_Floating] | None)
assert_types(F32_OR_TEXT if _is_floating(F32_OR_TEXT) else None, npt.NDArray[np.float32] | None)
assert_types(ANY_INTS if _is_integer(ANY_INTS) else None, npt.NDArray[_Integer] | None)
assert_types(I16_OR_TEXT if _is_integer(I16_OR_TEXT) else None, npt.NDArray[np.int16] | None)
assert_types(ANY_INTS if _is_real(ANY_INTS) else None, npt.NDArray[_Real] | None)
assert_types(ANY_BOOLS if _is_real(ANY_BOOLS) else None, npt.NDArray[_Real] | None)
assert_types(F32_OR_TEXT if _is_real(F32_OR_TEXT) else None, npt.NDArray[np.float32] | None)
assert_types(_is_floating(ONES), bool)

# The rank predicate narrows the array it returns True for, keeping its dtype.
assert_types(SCALAR if _is_ndim(SCALAR, 0) else None, _Array0D[np.float64] | None)
assert_types(ONES if _is_ndim(ONES, 1) else None, _Array1D[np.float64] | None)
assert_types(MATRIX if _is_ndim(MATRIX, 2) else None, _Array2D[np.int64] | None)
assert_types(CUBE if _is_ndim(CUBE, 3) else None, _Array3D[np.float64] | None)
assert_types(ANY_FLOATS if _is_ndim(ANY_FLOATS, 1) else None, _Array1D[Any] | None)
assert_types(
    F32_OR_TEXT if _is_ndim(F32_OR_TEXT, 1) else None,
    _Array1D[np.float32] | _Array1D[np.str_] | None,
)
assert_types(_is_ndim(ONES, 1), bool)
