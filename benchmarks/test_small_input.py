"""Benchmark the small-input calls PyVista makes in property setters, by kind of input."""

from __future__ import annotations

from helpers import ids
from helpers import swallow
import numpy as np
import pytest

import pyvista_validation as pv

# The 3-vector inputs, the last three of which fail validation.
VECTORS: dict[str, object] = {
    'float tuple': (1.0, 2.0, 3.0),
    'int tuple': (1, 2, 3),
    'float list': [1.0, 2.0, 3.0],
    'mixed tuple': (1, 2.5, 3),
    'float64 array': np.array([1.0, 2.0, 3.0]),
    'int64 array': np.array([1, 2, 3]),
    '(1, 3) array': np.array([[1.0, 2.0, 3.0]]),
    '(3, 1) array': np.array([[1.0], [2.0], [3.0]]),
    'wrong length': (1.0, 2.0),
    'nested': ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0)),
    'strings': ('a', 'b', 'c'),
}


def array3(x: object) -> object:
    """Validate a 3-vector with the defaults."""
    return pv.validate_array3(x)


def array3_float(x: object) -> object:
    """Validate a 3-vector as a float array."""
    return pv.validate_array3(x, dtype_out=float)


def array3_center(x: object) -> object:
    """Validate a 3-vector the way a PyVista ``center`` setter does."""
    return pv.validate_array3(x, dtype_out=float, to_tuple=True, name='center')


def array3_broadcast(x: object) -> object:
    """Validate a 3-vector, broadcasting a single number."""
    return pv.validate_array3(x, broadcast=True)


def array3_scale(x: object) -> object:
    """Validate a 3-vector the way a PyVista ``scale`` setter does."""
    return pv.validate_array3(x, broadcast=True, dtype_out=float, to_tuple=True, name='scale')


def extent(x: object) -> object:
    """Validate six integers the way a PyVista ``extent`` setter does."""
    return pv.validate_arrayN(
        x, must_have_length=6, must_be_integer=True, dtype_out=int, to_tuple=True, name='extent'
    )


def bounds(x: object) -> object:
    """Validate six floats the way a PyVista ``bounds`` setter does."""
    return pv.validate_arrayN(x, must_have_length=6, dtype_out=float, to_tuple=True, name='bounds')


def float_tuple(x: object) -> object:
    """Validate a one-dimensional array of any length as a tuple of floats."""
    return pv.validate_arrayN(x, dtype_out=float, to_tuple=True)


def number(x: object) -> object:
    """Validate a number with the defaults."""
    return pv.validate_number(x)


def radius(x: object) -> object:
    """Validate a number the way a PyVista ``radius`` setter does."""
    return pv.validate_number(x, dtype_out=float, name='radius')


# Each case is a function making one call, written out the way a caller writes it, and its input.
CASES: dict[str, tuple] = {
    f'{form.__name__}: {kind}': (form, vector)
    for form in (array3, array3_float, array3_center)
    for kind, vector in VECTORS.items()
}
CASES |= {
    'array3_broadcast: float': (array3_broadcast, 1.0),
    'array3_scale: float': (array3_scale, 1.0),
    'array3_scale: float tuple': (array3_scale, (1.0, 2.0, 3.0)),
    'extent: int tuple': (extent, (0, 9, 0, 9, 0, 9)),
    'extent: int list': (extent, [0, 9, 0, 9, 0, 9]),
    'extent: float tuple': (extent, (0.0, 9.0, 0.0, 9.0, 0.0, 9.0)),
    'extent: int64 array': (extent, np.array([0, 9, 0, 9, 0, 9])),
    'extent: wrong length': (extent, (0, 9, 0, 9)),
    'extent: not integer': (extent, (0, 9, 0, 9, 0, 9.5)),
    'bounds: float tuple': (bounds, (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)),
    'bounds: int tuple': (bounds, (0, 1, 0, 1, 0, 1)),
    'bounds: float64 array': (bounds, np.arange(6.0)),
    'float_tuple: 100 floats': (float_tuple, tuple(map(float, range(100)))),
    'float_tuple: 10000 floats': (float_tuple, tuple(map(float, range(10_000)))),
    'float_tuple: 10000 float64 array': (float_tuple, np.arange(10_000.0)),
    'number: float': (number, 1.5),
    'number: int': (number, 1),
    'number: np.float64': (number, np.float64(1.5)),
    'number: nan': (number, float('nan')),
    'number: string': (number, 'a'),
    'radius: float': (radius, 1.5),
    'radius: int': (radius, 1),
}


@pytest.mark.parametrize('case', CASES.values(), ids=ids(CASES))
def test_small_input(benchmark, case) -> None:
    """Time one call, whether it returns or raises."""
    function, value = case
    benchmark(swallow(function, (value,), {}))
