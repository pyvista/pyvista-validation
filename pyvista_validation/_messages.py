"""The wording that error messages share."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

# The most values a message joins as a phrase, rather than showing them as a list.
_MAX_JOINED = 8

# The letters that stand for the sizes of a shape that can vary.
_SIZE_LETTERS = 'NMLKJIHG'


def _one_of(values: Iterable[str], /) -> str:
    """Return values as a phrase such as ``a, b or c``."""
    texts = list(values)
    if len(texts) == 1:
        return texts[0]
    if not texts or len(texts) > _MAX_JOINED:
        return f'one of [{", ".join(texts)}]'
    return f'{", ".join(texts[:-1])} or {texts[-1]}'


def _value_text(value: object, /) -> str:
    """Return the ``repr`` of a value, with a NumPy number or text shown as a plain one."""
    if isinstance(value, np.str_):
        return repr(str(value))
    return str(value) if isinstance(value, (np.number, np.bool_)) else repr(value)


def _shape_text(shape: tuple[int, ...], /) -> str:
    """Return a shape with a letter for each size that can vary, such as ``(N, 3)``."""
    letters = iter(_SIZE_LETTERS)
    sizes = [next(letters, '-1') if size == -1 else str(size) for size in shape]
    return f'({sizes[0]},)' if len(sizes) == 1 else f'({", ".join(sizes)})'


def _count_text(numbers: tuple[int, ...], noun: str, /) -> str:
    """Return allowed counts of something, such as ``1 or 2 dimensions``."""
    plural = '' if numbers == (1,) else 's'
    return f'{_one_of(map(str, numbers))} {noun}{plural}'


def _got_first(array: npt.ArrayLike, failed: npt.ArrayLike, /) -> str:
    """Return the sentence that shows the first value of an array that failed a check."""
    flags: npt.NDArray[np.generic[object]] = np.ma.filled(failed, fill_value=False)
    values = cast('npt.NDArray[np.generic[object]]', np.asarray(array))
    found = values.reshape(-1)[flags.reshape(-1).astype(bool)]
    return f' Got {_value_text(found[0])} instead.' if found.size else ''
