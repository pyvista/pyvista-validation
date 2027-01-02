"""Messages for shape options that no array can meet together."""

from __future__ import annotations

from itertools import combinations
import math
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

from pyvista_validation._messages import _count_text
from pyvista_validation._messages import _shape_text

if TYPE_CHECKING:
    from collections.abc import Iterable

# More dimensions than any NumPy array can have.
_TOO_MANY_DIMS = 65


class _Options(NamedTuple):
    """The options that decide the shape of a result, each None if it is not given."""

    ndim: tuple[int, ...] | None = None
    shape: tuple[tuple[int, ...], ...] | None = None
    reshape_to: tuple[int, ...] | None = None
    broadcast_to: tuple[int, ...] | None = None
    length: tuple[int, ...] | None = None
    min_length: int | None = None
    max_length: int | None = None


# The number of dimensions that every version of NumPy allows.
_ALWAYS_ALLOWED_DIMS = 32


def _is_one_size(options: Iterable[object], lowest: int = 0, /) -> bool:
    """Return whether the only option given has plain sizes, which some array always meets."""
    given = [option for option in options if option is not None]
    if len(given) != 1:
        return False
    only = given[0]
    shapes = cast('list[object]', only) if type(only) is list else [only]
    for shape in shapes or [None]:
        sizes = cast('tuple[object, ...]', shape) if type(shape) is tuple else (shape,)
        if len(sizes) > _ALWAYS_ALLOWED_DIMS:
            return False
        for size in sizes:
            if type(size) is not int or size < lowest:
                return False
    return True


def _conflict_message(options: _Options, names: dict[str, str], /) -> str | None:
    """Return the message for the fewest named options no array can meet, or None if one can."""
    if _can_be_met(options):
        return None
    given = [field for field in _given(options) if field in names]
    subsets = (subset for n in range(1, len(given) + 1) for subset in combinations(given, n))
    for subset in subsets:
        part = options._replace(**{field: None for field in given if field not in subset})
        if not _can_be_met(part):
            break
    texts = [f'{names[field]}={_option_text(part, field)}' for field in subset]
    if len(subset) == 1:
        alone = options._replace(
            **{field: None for field in _Options._fields if field not in subset}
        )
        if not _can_be_met(alone):
            return _invalid_message(alone, names[subset[0]])
        return f'{texts[0]} cannot be met.{_reason(part)}'
    both = 'both' if len(texts) == 2 else 'all'
    return f'{", ".join(texts[:-1])} and {texts[-1]} cannot {both} be met.{_reason(part)}'


def _given(options: _Options, /) -> dict[str, object]:
    """Return the options that are given, by field."""
    fields = zip(_Options._fields, options, strict=True)
    return {field: value for field, value in fields if value is not None}


def _invalid_message(option: _Options, name: str, /) -> str:
    """Return the message for one option that no array can meet."""
    if option.reshape_to is not None:
        problem = 'can have only one -1' if 0 not in option.reshape_to else 'cannot have 0 and -1'
        return f'{name} {problem}. Got {option.reshape_to} instead.'
    if option.broadcast_to is not None:
        lowest = min(option.broadcast_to)
        return f'{name} values must be greater than or equal to 0. Got {lowest} instead.'
    numbers = option.ndim or option.length
    if numbers or option.max_length is not None:
        number = max(numbers) if numbers else option.max_length
        return f'{name} must be greater than or equal to 0. Got {number} instead.'
    return f'{name} must allow at least one value. Got [] instead.'


def _option_text(options: _Options, field: str, /) -> str:
    """Return the value of an option, with a single allowed value shown by itself."""
    if options.shape is not None and field == 'shape':
        texts = [_shape_text(shape) for shape in options.shape]
        return texts[0] if len(texts) == 1 else f'[{", ".join(texts)}]'
    value = _given(options)[field]
    if field in ('ndim', 'length') and isinstance(value, tuple) and len(value) == 1:
        return str(value[0])
    return str(value)


def _reason(options: _Options, /) -> str:
    """Return a sentence that explains a conflict, or an empty string."""
    shapes = options.shape or ()
    subject = f'Shape {_shape_text(shapes[0])}' if len(shapes) == 1 else 'The shape always'
    ndims = {len(shape) for shape in shapes}
    if ndims and options.ndim and ndims.isdisjoint(options.ndim):
        return f' {subject} has {_count_text(tuple(sorted(ndims)), "dimension")}.'
    if len(shapes) == 1 and options.reshape_to and -1 not in shapes[0] + options.reshape_to:
        size, new_size = math.prod(shapes[0]), math.prod(options.reshape_to)
        return f' {subject} has {_count_text((size,), "element")}, not {new_size}.'
    possible = _possible_shapes(options)
    if possible and not any(possible):
        return ' A scalar counts as length 1.'
    lengths = _possible_lengths(options)
    if len(lengths) == 1 and -1 not in lengths:
        return f' The length is always {lengths.pop()}.'
    return ''


def _can_be_met(options: _Options, /) -> bool:
    """Return False only if no array can meet all of the options."""
    return any(_length_is_allowed(length, options) for length in _possible_lengths(options))


def _possible_lengths(options: _Options, /) -> set[int]:
    """Return the lengths a result can have, with -1 for any length."""
    possible = _possible_shapes(options)
    return {-1} if possible is None else {shape[0] if shape else 1 for shape in possible}


def _length_is_allowed(length: int, options: _Options, /) -> bool:
    """Return whether a length, or some length if it is -1, meets the length options."""
    low = max(options.min_length or 0, 0)
    high = math.inf if options.max_length is None else options.max_length
    if options.length is not None:
        return any(low <= item <= high for item in options.length if length in (-1, item))
    return low <= high if length == -1 else low <= length <= high


def _possible_shapes(options: _Options, /) -> list[tuple[int, ...]] | None:
    """Return the shapes a result can have, with -1 for any size, or None for any shape."""
    ndim, shapes = options.ndim, options.shape
    reshape_to, broadcast_to = options.reshape_to, options.broadcast_to
    possible = None
    if shapes is not None:
        possible = [shape for shape in shapes if ndim is None or len(shape) in ndim]
    elif ndim is not None:
        possible = [(-1,) * min(n, _TOO_MANY_DIMS) for n in ndim if n >= 0]
    if reshape_to is not None:
        if sum(size == -1 for size in reshape_to) > 1 or (-1 in reshape_to and 0 in reshape_to):
            return []
        if possible is None:
            possible = [reshape_to]
        else:
            reshaped = [_reshaped_shape(shape, reshape_to) for shape in possible]
            possible = [shape for shape in reshaped if shape is not None]
    if broadcast_to is not None:
        fits = min(broadcast_to, default=0) >= 0 and (
            possible is None or any(_can_broadcast(shape, broadcast_to) for shape in possible)
        )
        possible = [broadcast_to] if fits else []
    return possible


def _reshaped_shape(shape: tuple[int, ...], new: tuple[int, ...], /) -> tuple[int, ...] | None:
    """Return the shape that an allowed shape becomes, or None if it cannot be reshaped."""
    known = math.prod(size for size in new if size != -1)
    size = math.prod(size for size in shape if size != -1)
    if -1 in new:
        if -1 in shape:
            return new
        return None if size % known else tuple(size // known if dim == -1 else dim for dim in new)
    if -1 in shape:
        return new if (known % size == 0 if size else not known) else None
    return new if size == known else None


def _can_broadcast(shape: tuple[int, ...], new: tuple[int, ...], /) -> bool:
    """Return whether an allowed shape can be broadcast to a new one."""
    return len(shape) <= len(new) and all(
        old in (-1, 1, size) for old, size in zip(reversed(shape), reversed(new), strict=False)
    )
