"""The wording that error messages share."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

# The letters that stand for the sizes of a shape that can vary.
_SIZE_LETTERS = 'NMLKJIHG'
# The most dimensions that the ``flat`` iterator of an array supports.
_MAX_FLAT_DIMS = 32


def _one_of(values: Iterable[str], /) -> str:
    """Return values as a phrase such as ``a, b or c``."""
    *first, last = [*dict.fromkeys(values)] or ['one of []']
    return f'{", ".join(first)} or {last}' if first else last


def _value_text(value: object, /) -> str:
    """Return the ``repr`` of a value, with a NumPy number or text shown as a plain one."""
    if isinstance(value, np.str_):
        return repr(str(value))
    return str(value) if isinstance(value, (np.number, np.bool_, np.void)) else repr(value)


def _dtype_text(dtype: np.dtype[np.generic[object]], /) -> str:
    """Return the name of a dtype, with text of any length shown as ``str`` or ``bytes``."""
    return {'U': 'str', 'S': 'bytes'}.get(dtype.kind) or str(dtype)


def _bound_text(value: object, limit: object, /) -> str:
    """Return a value as text that stands in the same order to a limit as the value does."""
    text = _value_text(value)
    if isinstance(value, (np.float16, np.float32)):
        exact, shown, bound = value.item(), float(text), cast('float', limit)
        if (shown < bound, shown > bound) != (exact < bound, exact > bound):
            return repr(exact)
    return text


def _shape_text(shape: tuple[int, ...], /) -> str:
    """Return a shape with a letter for each size that can vary, such as ``(N, 3)``."""
    letters = iter(_SIZE_LETTERS)
    sizes = [next(letters, '-1') if size == -1 else str(size) for size in shape]
    return f'({sizes[0]},)' if len(sizes) == 1 else f'({", ".join(sizes)})'


def _count_text(numbers: tuple[int, ...], noun: str, /) -> str:
    """Return allowed counts of something, such as ``1 or 2 dimensions``."""
    plural = '' if set(numbers) == {1} else 's'
    return f'{_one_of(map(str, numbers))} {noun}{plural}'


def _first_failure(passed: npt.NDArray[np.bool_], /) -> int | None:
    """Return the flat index of the first value that did not pass and is not masked, if any."""
    if isinstance(passed, np.ma.MaskedArray):
        passed = np.ma.filled(passed, fill_value=True)
    if not passed.size:
        return None
    index = int(np.argmin(passed))
    return None if passed.item(index) else index


def _item_at(array: npt.NDArray[np.generic[object]], index: int, /) -> object:
    """Return the item of an array at a flat index."""
    array = np.asarray(array)
    if array.ndim <= _MAX_FLAT_DIMS:
        return array.flat[index]
    return cast('object', array[np.unravel_index(index, array.shape)])


def _got_first(array: npt.NDArray[np.generic[object]], passed: npt.NDArray[np.bool_], /) -> str:
    """Return the sentence that shows the first value of an array that did not pass a check."""
    index = _first_failure(passed)
    return '' if index is None else f' Got {_value_text(_item_at(array, index))} instead.'
