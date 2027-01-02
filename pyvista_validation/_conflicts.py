"""Messages for shape options that no array can meet together."""

from __future__ import annotations

from itertools import combinations
import math
from typing import NamedTuple

from pyvista_validation._messages import _count_text
from pyvista_validation._messages import _shape_text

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


def _conflict_message(options: _Options, names: dict[str, str], /) -> str | None:
    """Return the message for the fewest options no array can meet, or None if one meets all."""
    if _can_be_met(options):
        return None
    given = [field for field in _Options._fields if getattr(options, field) is not None]
    subsets = (subset for n in range(1, len(given) + 1) for subset in combinations(given, n))
    for subset in subsets:
        part = _Options(**{field: getattr(options, field) for field in subset})
        if not _can_be_met(part):
            break
    if len(subset) == 1:
        return _invalid_message(part, names[subset[0]])
    texts = [f'{names[field]}={_option_text(part, field)}' for field in subset]
    both = 'both' if len(texts) == 2 else 'all'
    return f'{", ".join(texts[:-1])} and {texts[-1]} cannot {both} be met.{_reason(part)}'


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
    value: object = getattr(options, field)
    if field in ('ndim', 'length') and isinstance(value, tuple) and len(value) == 1:
        return str(value[0])
    return str(value)


def _reason(options: _Options, /) -> str:
    """Return a sentence that explains a conflict, or an empty string."""
    if options.ndim and options.shape and len(options.shape) == 1:
        shape = options.shape[0]
        if len(shape) not in options.ndim:
            return f' Shape {_shape_text(shape)} has {_count_text((len(shape),), "dimension")}.'
    possible = _possible_shapes(options)
    if possible and not any(possible):
        return ' A scalar counts as length 1.'
    lengths = {shape[0] if shape else 1 for shape in possible or [(-1,)]}
    if len(lengths) == 1 and -1 not in lengths:
        return f' The length is always {lengths.pop()}.'
    return ''


def _can_be_met(options: _Options, /) -> bool:
    """Return False only if no array can meet all of the options."""
    possible = _possible_shapes(options)
    lengths = {shape[0] if shape else 1 for shape in ([(-1,)] if possible is None else possible)}
    return any(_length_is_allowed(length, options) for length in lengths)


def _length_is_allowed(length: int, options: _Options, /) -> bool:
    """Return whether a length, or some length if it is -1, meets the length options."""
    low = max(options.min_length or 0, 0)
    high = math.inf if options.max_length is None else options.max_length
    if options.length is not None:
        return any(low <= item <= high for item in options.length if length in (-1, item))
    return low <= high if length == -1 else low <= length <= high


def _possible_shapes(options: _Options, /) -> list[tuple[int, ...]] | None:
    """Return the shapes a result can have, with -1 for any size, or None for any shape."""
    ndim, shapes, reshape_to, broadcast_to = options[:4]
    possible = None
    if shapes is not None:
        possible = [shape for shape in shapes if ndim is None or len(shape) in ndim]
    elif ndim is not None:
        possible = [(-1,) * min(n, _TOO_MANY_DIMS) for n in ndim if n >= 0]
    if reshape_to is not None:
        if reshape_to.count(-1) > 1 or (-1 in reshape_to and 0 in reshape_to):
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
