"""Typing cases for validate_number."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import numpy.typing as npt
from type_assert import assert_types

from pyvista_validation import validate_number
from pyvista_validation._typing import _Scalar

if TYPE_CHECKING:
    from collections.abc import Sequence

_NumberOut = bool | int | float | npt.NDArray[_Scalar]


def true() -> np.bool_:
    """Return a NumPy bool no type checker can narrow to a literal."""
    return np.bool_(True)


def flag() -> bool:
    """Return a bool no type checker can narrow to a literal."""
    return False


def floating() -> np.floating[Any]:
    """Return a NumPy float of no particular precision."""
    return np.float32(1.0)


def integer() -> np.integer[Any]:
    """Return a NumPy integer of no particular precision."""
    return np.int32(1)


def number() -> float | np.floating[Any] | np.integer[Any]:
    """Return a Python or NumPy real number."""
    return np.float32(1.0)


def narrowed(value: float | Sequence[float] | str) -> float:
    """Return a number narrowed out of a wider union, validated."""
    if isinstance(value, (float, int, np.floating, np.integer)):
        return validate_number(value, must_be_in_range=[0, 1], name='opacity')
    return 0.0


assert_types(narrowed(0.5), float)
assert_types(validate_number(floating()), float)
assert_types(validate_number(integer()), int)
assert_types(validate_number(number()), int | float)
assert_types(validate_number(number(), dtype_out=int), int)
assert_types(validate_number(floating(), dtype_out=int), int)
assert_types(validate_number(integer(), dtype_out=float), float)
assert_types(
    validate_number(
        number(),
        must_be_in_range=[0, np.inf],
        strict_lower_bound=True,
        dtype_out=float,
        name='label_size',
    ),
    float,
)
assert_types(validate_number(floating(), to_list=False), npt.NDArray[np.floating[Any]])
assert_types(validate_number(True, must_be_real=False), bool)
assert_types(validate_number(1), int)
assert_types(validate_number(1.5), float)
assert_types(validate_number(1, dtype_out=bool), bool)
assert_types(validate_number(1, dtype_out=int), int)
assert_types(validate_number(1, dtype_out=float), float)
assert_types(validate_number(1, dtype_out='float32'), bool | int | float)
assert_types(validate_number(np.float32(1.5), to_list=False), npt.NDArray[np.float32])
assert_types(
    validate_number(true(), must_be_real=False, to_list=False),
    npt.NDArray[np.bool_],
)
assert_types(validate_number(True, must_be_real=False, to_list=False), npt.NDArray[np.bool_])
assert_types(validate_number(1, to_list=False), npt.NDArray[np.int64])
assert_types(validate_number(1.5, to_list=False), npt.NDArray[np.float64])
assert_types(validate_number(1, dtype_out=np.float32, to_list=False), npt.NDArray[np.float32])
assert_types(validate_number(1, dtype_out=bool, to_list=False), npt.NDArray[np.bool_])
assert_types(validate_number(1, dtype_out=int, to_list=False), npt.NDArray[np.int64])
assert_types(validate_number(1, dtype_out=float, to_list=False), npt.NDArray[np.float64])
assert_types(validate_number(1, dtype_out='float32', to_list=False), npt.NDArray[_Scalar])
assert_types(validate_number(1, to_list=flag()), _NumberOut)
assert_types(validate_number(np.int32(1)), int)
assert_types(validate_number(np.float32(1.5)), float)
assert_types(validate_number(np.True_, must_be_real=False), bool)
assert_types(validate_number(1, to_tuple=True), int)
assert_types(validate_number(1.5, reshape=False), float)
