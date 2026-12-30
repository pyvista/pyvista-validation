"""Typing cases for ``validate_array`` that only mypy infers this way."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from type_assert import assert_types

from pyvista_validation import validate_array


def integer_array_or_list() -> npt.NDArray[np.intp] | list[int]:
    """Return a value typed as a union of two integer array-likes."""
    return [1, 2]


# A union of integer array-likes keeps an integer dtype, which ty infers as Unknown.
assert_types(validate_array(integer_array_or_list()), npt.NDArray[np.integer])
