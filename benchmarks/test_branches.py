"""Benchmark every option of every public function, on each kind of input and on failing input."""

from __future__ import annotations

from functools import partial

from helpers import ids
from helpers import swallow
import numpy as np
import pytest

import pyvista_validation as pv

N = 100_000
PASSING: dict[str, tuple] = {}
FAILING: dict[str, tuple] = {}


def passes(name: str, function, /, *args: object, **kwargs: object) -> None:
    """Add a call that returns."""
    PASSING[name] = (function, args, kwargs)


def fails(name: str, function, /, *args: object, **kwargs: object) -> None:
    """Add a call that raises a validation error."""
    FAILING[name] = (function, args, kwargs)


class Subclass(np.ndarray):
    """An array subclass, which the validators pass through."""


VECTOR = (1.0, 2.0, 3.0)
ARRAY = np.array([1.0, 2.0, 3.0])
DESCENDING = (3.0, 2.0, 1.0)
MATRIX = np.arange(6.0).reshape(2, 3)
LARGE = np.arange(N, dtype=float)
LARGE_INT = np.arange(N)
POINTS = np.random.default_rng(0).random((N, 3))

# The kinds of input an array validator takes.
INPUTS: dict[str, object] = {
    'float': 1.5,
    'int': 2,
    'np.float64': np.float64(1.5),
    'np.int64': np.int64(2),
    '0-d array': np.array(1.5),
    'float tuple': VECTOR,
    'int tuple': (1, 2, 3),
    'mixed tuple': (1, 2.5, 3),
    'float list': [1.0, 2.0, 3.0],
    'int list': [1, 2, 3],
    'nested tuple': ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)),
    'nested list': [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    'list of arrays': [ARRAY, ARRAY],
    '32 float list': [float(i) for i in range(32)],
    '10000 float tuple': tuple(map(float, range(10_000))),
    'range': range(3),
    'float64 array': ARRAY,
    'float32 array': ARRAY.astype(np.float32),
    'int64 array': np.array([1, 2, 3]),
    'uint8 array': np.array([1, 2, 3], dtype=np.uint8),
    '2-d array': MATRIX,
    'empty array': np.array([]),
    'non-contiguous array': np.arange(6.0)[::2],
    'subclass': ARRAY.view(Subclass),
    'masked array': np.ma.masked_array(ARRAY, mask=[False, True, False]),
    '1e5 float64 array': LARGE,
    '1e5 int64 array': LARGE_INT,
    '1e5x3 float64 array': POINTS,
}
for kind, value in INPUTS.items():
    passes(f'validate_array: {kind}', pv.validate_array, value)
passes(
    'validate_array: complex array', pv.validate_array, ARRAY.astype(complex), must_be_real=False
)
passes('validate_array: string array', pv.validate_array, np.array(['a', 'b']), must_be_real=False)
passes('validate_array: string', pv.validate_array, 'abc', must_be_real=False)
fails('validate_array: complex array, must be real', pv.validate_array, ARRAY.astype(complex))
BOOLS = np.array([True, False, True])
passes('validate_array must_be_real False: bool', pv.validate_array, True, must_be_real=False)
passes(
    'validate_array must_be_real False: bool tuple',
    pv.validate_array,
    (True, False),
    must_be_real=False,
)
passes(
    'validate_array must_be_real False: bool array', pv.validate_array, BOOLS, must_be_real=False
)
fails('validate_array: bool', pv.validate_array, True)
fails('validate_array: bool tuple', pv.validate_array, (True, False))
fails('validate_array: bool array', pv.validate_array, BOOLS)
fails('validate_array: string tuple, must be real', pv.validate_array, ('a', 'b', 'c'))
fails('validate_array: object array', pv.validate_array, np.array([1, 'a'], dtype=object))
fails('validate_array: ragged list', pv.validate_array, [[1, 2], [3]])
fails('validate_array: int beyond 64 bits', pv.validate_array, 2**70)

# Every option of validate_array, on a small tuple and on an array.
OPTIONS: dict[str, dict[str, object]] = {
    'must_have_shape int': {'must_have_shape': 3},
    'must_have_shape tuple': {'must_have_shape': (3,)},
    'must_have_shape wildcard': {'must_have_shape': (-1,)},
    'must_have_shape list of shapes': {'must_have_shape': [(), (3,), (-1, 3)]},
    'must_have_ndim': {'must_have_ndim': 1},
    'must_have_ndim sequence': {'must_have_ndim': (1, 2)},
    'must_have_dtype': {'must_have_dtype': np.floating},
    'must_have_dtype tuple': {'must_have_dtype': (np.integer, np.floating)},
    'must_have_length': {'must_have_length': 3},
    'must_have_length sequence': {'must_have_length': (2, 3)},
    'must_have_min_length': {'must_have_min_length': 1},
    'must_have_max_length': {'must_have_max_length': 5},
    'must_be_nonnegative': {'must_be_nonnegative': True},
    'must_be_finite': {'must_be_finite': True},
    'must_be_real False': {'must_be_real': False},
    'must_be_integer': {'must_be_integer': True},
    'must_be_sorted': {'must_be_sorted': True},
    'must_be_sorted strict': {'must_be_sorted': {'strict': True}},
    'must_be_unique': {'must_be_unique': True},
    'must_be_in_range': {'must_be_in_range': [0, 5]},
    'must_be_in_range strict bounds': {
        'must_be_in_range': [0, 5],
        'strict_lower_bound': True,
        'strict_upper_bound': True,
    },
    'must_be_in_range infinite': {'must_be_in_range': [0, np.inf]},
    'reshape_to': {'reshape_to': (1, 3)},
    'reshape_to wildcard': {'reshape_to': (-1, 1)},
    'broadcast_to': {'broadcast_to': (2, 3)},
    'dtype_out float': {'dtype_out': float},
    'dtype_out int': {'dtype_out': int},
    'dtype_out np.float32': {'dtype_out': np.float32},
    'dtype_out string': {'dtype_out': 'float64'},
    'as_any False': {'as_any': False},
    'copy': {'copy': True},
    'to_list': {'to_list': True},
    'to_tuple': {'to_tuple': True},
    'dtype_out float to_tuple': {'dtype_out': float, 'to_tuple': True},
    'dtype_out int to_list': {'dtype_out': int, 'to_list': True},
    'name': {'name': 'vector'},
    'every check': {
        'must_have_shape': 3,
        'must_have_ndim': 1,
        'must_have_dtype': np.floating,
        'must_have_length': 3,
        'must_be_nonnegative': True,
        'must_be_finite': True,
        'must_be_integer': True,
        'must_be_sorted': True,
        'must_be_unique': True,
        'must_be_in_range': [0, 5],
    },
}
for option, kwargs in OPTIONS.items():
    passes(f'validate_array {option}: tuple', pv.validate_array, VECTOR, **kwargs)
    passes(f'validate_array {option}: array', pv.validate_array, ARRAY, **kwargs)
passes('validate_array to_tuple: 0-d array', pv.validate_array, np.array(1.5), to_tuple=True)
passes('validate_array to_tuple: 2-d array', pv.validate_array, MATRIX, to_tuple=True)
passes(
    'validate_array to_tuple: 3-d array',
    pv.validate_array,
    np.arange(24.0).reshape(2, 3, 4),
    to_tuple=True,
)
passes(
    'validate_array to_tuple: 1e4x3 float64 array',
    pv.validate_array,
    POINTS[:10_000],
    to_tuple=True,
)
passes(
    'validate_array must_be_sorted descending: tuple',
    pv.validate_array,
    DESCENDING,
    must_be_sorted={'ascending': False},
)
passes(
    'validate_array must_be_sorted axis: 2-d array',
    pv.validate_array,
    MATRIX,
    must_be_sorted={'axis': 0},
)
passes(
    'validate_array as_any False: subclass', pv.validate_array, ARRAY.view(Subclass), as_any=False
)
passes(
    'validate_array dtype_out int to_list: int beyond 64 bits',
    pv.validate_array,
    2**70,
    dtype_out=int,
    to_list=True,
)
passes(
    'validate_array dtype_out int: uint64 array',
    pv.validate_array,
    np.array([1, 2, 3], dtype=np.uint64),
    dtype_out=int,
)

# The value checks of validate_array on large arrays.
LARGE_CHECKS: dict[str, dict[str, object]] = {
    'must_be_nonnegative': {'must_be_nonnegative': True},
    'must_be_finite': {'must_be_finite': True},
    'must_be_integer': {'must_be_integer': True},
    'must_be_sorted': {'must_be_sorted': True},
    'must_be_unique': {'must_be_unique': True},
    'must_be_in_range': {'must_be_in_range': [0, N]},
    'must_be_finite must_be_in_range': {'must_be_finite': True, 'must_be_in_range': [0, N]},
    'must_be_sorted strict must_be_unique': {
        'must_be_sorted': {'strict': True},
        'must_be_unique': True,
    },
    'must_be_finite dtype_out int': {'must_be_finite': True, 'dtype_out': int},
    'dtype_out float32': {'dtype_out': np.float32},
    'copy': {'copy': True},
    'to_list': {'to_list': True},
    'to_tuple': {'to_tuple': True},
}
for option, kwargs in LARGE_CHECKS.items():
    passes(f'validate_array {option}: 1e5 float64 array', pv.validate_array, LARGE, **kwargs)
    if not option.startswith('must_be_finite '):
        passes(f'validate_array {option}: 1e5 int64 array', pv.validate_array, LARGE_INT, **kwargs)
passes(
    'validate_array must_be_finite: strided 2-d array',
    pv.validate_array,
    POINTS[::2],
    must_be_finite=True,
)
CROPPED = np.ones((300, 302, 3))[1:-1, 1:-1]
passes('check_finite: cropped 3-d array', pv.check_finite, CROPPED)
passes('check_finite: cropped 2-d array', pv.check_finite, CROPPED[..., 0])

# The options of validate_array that are settled without an array, or without a second one.
INT_ARRAY = np.array([1, 2, 3])
WHOLE = np.array([1.0, 2.0, 3.0])
passes(
    'validate_array dtype_out float: int64 array', pv.validate_array, INT_ARRAY, dtype_out=float
)
passes('validate_array dtype_out int: int64 array', pv.validate_array, INT_ARRAY, dtype_out=int)
passes(
    'validate_array dtype_out int must_be_integer: array',
    pv.validate_array,
    WHOLE,
    dtype_out=int,
    must_be_integer=True,
)
passes(
    'validate_array must_be_sorted to_tuple: tuple',
    pv.validate_array,
    VECTOR,
    must_be_sorted=True,
    to_tuple=True,
)
passes(
    'validate_array must_have_dtype to_list: tuple',
    pv.validate_array,
    VECTOR,
    must_have_dtype=np.floating,
    to_list=True,
)
passes(
    'validate_array must_have_ndim list: tuple', pv.validate_array, VECTOR, must_have_ndim=[1, 2]
)
passes(
    'validate_array must_have_length list to_tuple: tuple',
    pv.validate_array,
    VECTOR,
    must_have_length=[3, 6, 12],
    to_tuple=True,
)
passes('validate_array: 32 int list', pv.validate_array, list(range(32)))
passes('validate_array: 10000 int tuple', pv.validate_array, tuple(range(10_000)))
passes(
    'validate_array to_tuple: 32 float list',
    pv.validate_array,
    [float(i) for i in range(32)],
    to_tuple=True,
)

# Each check of validate_array, on input that fails it.
VIOLATIONS: dict[str, tuple[object, dict[str, object]]] = {
    'must_have_shape': (VECTOR, {'must_have_shape': 2}),
    'must_have_shape list of shapes': (VECTOR, {'must_have_shape': [(), (2,)]}),
    'must_have_ndim': (VECTOR, {'must_have_ndim': 2}),
    'must_have_dtype': (VECTOR, {'must_have_dtype': np.integer}),
    'must_have_length': (VECTOR, {'must_have_length': 2}),
    'must_have_min_length': (VECTOR, {'must_have_min_length': 4}),
    'must_have_max_length': (VECTOR, {'must_have_max_length': 2}),
    'must_be_nonnegative': ((1.0, -2.0, 3.0), {'must_be_nonnegative': True}),
    'must_be_finite nan': ((1.0, float('nan'), 3.0), {'must_be_finite': True}),
    'must_be_finite inf': ((1.0, float('inf'), 3.0), {'must_be_finite': True}),
    'must_be_integer': ((1.0, 2.5, 3.0), {'must_be_integer': True}),
    'must_be_sorted': (DESCENDING, {'must_be_sorted': True}),
    'must_be_sorted strict': ((1.0, 1.0, 2.0), {'must_be_sorted': {'strict': True}}),
    'must_be_unique': ((1.0, 1.0, 2.0), {'must_be_unique': True}),
    'must_be_in_range below': (VECTOR, {'must_be_in_range': [2, 5]}),
    'must_be_in_range above': (VECTOR, {'must_be_in_range': [0, 2]}),
    'must_be_in_range strict lower': (
        VECTOR,
        {'must_be_in_range': [1, 5], 'strict_lower_bound': True},
    ),
    'must_be_in_range strict upper': (
        VECTOR,
        {'must_be_in_range': [0, 3], 'strict_upper_bound': True},
    ),
    'reshape_to': (VECTOR, {'reshape_to': (2, 2)}),
    'broadcast_to': (VECTOR, {'broadcast_to': (2, 2)}),
    'dtype_out signed': (np.array([200], dtype=np.uint8), {'dtype_out': np.int8}),
}
for check, (value, kwargs) in VIOLATIONS.items():
    fails(f'validate_array {check}: tuple', pv.validate_array, value, **kwargs)
    fails(f'validate_array {check}: array', pv.validate_array, np.asarray(value), **kwargs)
fails(
    'validate_array must_be_finite: 1e5 float64 array ending in nan',
    pv.validate_array,
    np.append(LARGE, np.nan),
    must_be_finite=True,
)
fails(
    'validate_array must_be_sorted: 1e5 float64 array ending out of order',
    pv.validate_array,
    np.append(LARGE, 0.0),
    must_be_sorted=True,
)

# The value checks, on each dtype with a loop of its own.
DTYPES = (
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
)
for dtype in DTYPES:
    values = np.arange(100, dtype=dtype)
    kind = f'100 {dtype.__name__} array'
    passes(f'check_finite: {kind}', pv.check_finite, values)
    passes(f'check_nonnegative: {kind}', pv.check_nonnegative, values)
    passes(f'check_integer: {kind}', pv.check_integer, values)
    passes(f'check_greater_than: {kind}', pv.check_greater_than, values, -1)
    passes(f'check_less_than: {kind}', pv.check_less_than, values, 100)
    passes(f'check_range: {kind}', pv.check_range, values, [0, 100])
    passes(f'check_sorted: {kind}', pv.check_sorted, values)
    passes(f'check_unique: {kind}', pv.check_unique, values)
    passes(
        f'validate_array every value check: {kind}',
        pv.validate_array,
        values,
        **OPTIONS['every check']
        | {
            'must_have_shape': 100,
            'must_have_dtype': np.number,
            'must_have_length': 100,
            'must_be_in_range': [0, 100],
        },
    )
passes('check_finite: bool array', pv.check_finite, np.array([True, False]))
passes('check_nonnegative: bool array', pv.check_nonnegative, np.array([True, False]))
passes('check_sorted: bool array', pv.check_sorted, np.array([False, True]))
passes('check_unique: bool array', pv.check_unique, np.array([False, True]))

# check_unique
passes('check_unique: tuple', pv.check_unique, VECTOR)
passes('check_unique: list', pv.check_unique, [1, 2, 3])
passes('check_unique: float64 array', pv.check_unique, ARRAY)
passes('check_unique: 2-d array', pv.check_unique, MATRIX)
passes('check_unique: string array', pv.check_unique, np.array(['a', 'b', 'c']))
passes('check_unique: one nan', pv.check_unique, np.array([1.0, np.nan]))
passes(
    'check_unique equal_nan False: two nan',
    pv.check_unique,
    np.array([np.nan, np.nan]),
    equal_nan=False,
)
passes('check_unique equal_nan False: float64 array', pv.check_unique, ARRAY, equal_nan=False)
passes('check_unique: empty array', pv.check_unique, np.array([]))
passes('check_unique: 1e5 float64 array', pv.check_unique, LARGE)
passes('check_unique: 1e5 int64 array', pv.check_unique, LARGE_INT)
passes(
    'check_unique: 1e5 shuffled int64 array',
    pv.check_unique,
    np.random.default_rng(0).permutation(N),
)
passes(
    'check_unique: 1e5 shuffled float64 array',
    pv.check_unique,
    np.random.default_rng(0).permutation(N).astype(float),
)
passes('check_unique name: tuple', pv.check_unique, VECTOR, name='ids')
fails('check_unique: tuple with a duplicate', pv.check_unique, (1.0, 2.0, 1.0))
fails('check_unique: array with a duplicate', pv.check_unique, np.array([1.0, 2.0, 1.0]))
fails('check_unique: string array with a duplicate', pv.check_unique, np.array(['a', 'b', 'a']))
fails('check_unique: two nan', pv.check_unique, np.array([np.nan, np.nan]))
fails('check_unique: 1e5 int64 array with a duplicate', pv.check_unique, np.append(LARGE_INT, 0))

# The other array checks
passes('check_finite: tuple', pv.check_finite, VECTOR)
passes('check_finite: float', pv.check_finite, 1.5)
fails('check_finite: nan', pv.check_finite, (1.0, float('nan')))
fails('check_finite: inf array', pv.check_finite, np.array([1.0, np.inf]))
passes('check_nonnegative: tuple', pv.check_nonnegative, VECTOR)
fails('check_nonnegative: negative tuple', pv.check_nonnegative, (1.0, -1.0))
fails('check_nonnegative: negative array', pv.check_nonnegative, np.array([1.0, -1.0]))
passes('check_integer: float tuple', pv.check_integer, VECTOR)
passes('check_integer strict: int64 array', pv.check_integer, np.array([1, 2]), strict=True)
passes('check_integer: 1e5 int64 array', pv.check_integer, LARGE_INT)
fails('check_integer: fractional tuple', pv.check_integer, (1.0, 2.5))
fails('check_integer strict: float64 array', pv.check_integer, ARRAY, strict=True)
passes('check_greater_than: tuple', pv.check_greater_than, VECTOR, 0)
passes('check_greater_than strict False: tuple', pv.check_greater_than, VECTOR, 1, strict=False)
passes('check_greater_than: 1e5 float64 array', pv.check_greater_than, LARGE, -1)
passes('check_greater_than float value: array', pv.check_greater_than, ARRAY, 0.5)
fails('check_greater_than: tuple at the value', pv.check_greater_than, VECTOR, 1)
fails(
    'check_greater_than strict False: tuple below', pv.check_greater_than, VECTOR, 2, strict=False
)
passes('check_less_than: tuple', pv.check_less_than, VECTOR, 4)
passes('check_less_than strict False: tuple', pv.check_less_than, VECTOR, 3, strict=False)
passes('check_less_than: 1e5 int64 array', pv.check_less_than, LARGE_INT, N)
fails('check_less_than: tuple at the value', pv.check_less_than, VECTOR, 3)
fails('check_less_than strict False: tuple above', pv.check_less_than, VECTOR, 2, strict=False)
passes('check_range: tuple', pv.check_range, VECTOR, [1, 3])
passes('check_range strict_lower: tuple', pv.check_range, VECTOR, [0, 3], strict_lower=True)
passes('check_range strict_upper: tuple', pv.check_range, VECTOR, [1, 4], strict_upper=True)
passes('check_range infinite: tuple', pv.check_range, VECTOR, [-np.inf, np.inf])
fails('check_range: tuple below', pv.check_range, VECTOR, [2, 3])
fails('check_range: tuple above', pv.check_range, VECTOR, [1, 2])
fails(
    'check_range strict_lower: tuple at the bound',
    pv.check_range,
    VECTOR,
    [1, 3],
    strict_lower=True,
)
fails(
    'check_range strict_upper: tuple at the bound',
    pv.check_range,
    VECTOR,
    [1, 3],
    strict_upper=True,
)
passes('check_sorted: tuple', pv.check_sorted, VECTOR)
passes('check_sorted descending: tuple', pv.check_sorted, DESCENDING, ascending=False)
passes('check_sorted strict: tuple', pv.check_sorted, VECTOR, strict=True)
passes(
    'check_sorted descending strict: tuple',
    pv.check_sorted,
    DESCENDING,
    ascending=False,
    strict=True,
)
passes('check_sorted axis 0: 2-d array', pv.check_sorted, MATRIX, axis=0)
passes('check_sorted axis None: 2-d array', pv.check_sorted, MATRIX, axis=None)
passes('check_sorted: 2-d array', pv.check_sorted, MATRIX)
passes('check_sorted: 1e5 float64 array', pv.check_sorted, LARGE)
fails('check_sorted: descending tuple', pv.check_sorted, DESCENDING)
fails('check_sorted strict: repeated value', pv.check_sorted, (1.0, 1.0, 2.0), strict=True)
fails('check_sorted descending: ascending array', pv.check_sorted, ARRAY, ascending=False)
passes('check_real: float64 array', pv.check_real, ARRAY)
passes('check_real: int tuple', pv.check_real, (1, 2, 3))
fails('check_real: complex array', pv.check_real, ARRAY.astype(complex))
fails('check_real: string tuple', pv.check_real, ('a', 'b'))
passes('check_subdtype: array', pv.check_subdtype, ARRAY, np.floating)
passes('check_subdtype: dtype', pv.check_subdtype, np.dtype('float64'), np.floating)
passes('check_subdtype: type', pv.check_subdtype, np.float64, np.floating)
passes('check_subdtype tuple of bases: array', pv.check_subdtype, ARRAY, (np.integer, np.floating))
fails('check_subdtype: array of another kind', pv.check_subdtype, ARRAY, np.integer)
fails(
    'check_subdtype tuple of bases: array of another kind',
    pv.check_subdtype,
    ARRAY,
    (np.integer, np.bool_),
)
passes('check_shape int: array', pv.check_shape, ARRAY, 3)
passes('check_shape tuple: array', pv.check_shape, ARRAY, (3,))
passes('check_shape wildcard: 2-d array', pv.check_shape, MATRIX, (-1, 3))
passes('check_shape list of shapes: array', pv.check_shape, ARRAY, [(), (3,), (-1, 3)])
passes('check_shape scalar: float', pv.check_shape, 1.5, ())
passes('check_shape: tuple', pv.check_shape, VECTOR, 3)
fails('check_shape: array of another shape', pv.check_shape, ARRAY, 2)
fails('check_shape list of shapes: array of another shape', pv.check_shape, ARRAY, [(), (2,)])
passes('check_ndim: array', pv.check_ndim, ARRAY, 1)
passes('check_ndim sequence: 2-d array', pv.check_ndim, MATRIX, (1, 2))
passes('check_ndim list: 2-d array', pv.check_ndim, MATRIX, [1, 2])
passes('check_ndim: tuple', pv.check_ndim, VECTOR, 1)
passes('check_ndim: float', pv.check_ndim, 1.5, 0)
fails('check_ndim: array of another rank', pv.check_ndim, ARRAY, 2)
fails('check_ndim sequence: array of another rank', pv.check_ndim, ARRAY, (0, 2))
passes('check_length exact_length: tuple', pv.check_length, VECTOR, exact_length=3)
passes('check_length exact_length sequence: tuple', pv.check_length, VECTOR, exact_length=(2, 3))
passes('check_length exact_length list: tuple', pv.check_length, VECTOR, exact_length=[2, 3])
passes('check_length min_length: tuple', pv.check_length, VECTOR, min_length=1)
passes('check_length max_length: tuple', pv.check_length, VECTOR, max_length=5)
passes('check_length min and max: array', pv.check_length, ARRAY, min_length=1, max_length=5)
passes('check_length must_be_1d: array', pv.check_length, ARRAY, exact_length=3, must_be_1d=True)
passes('check_length allow_scalar: float', pv.check_length, 1.5, exact_length=1, allow_scalar=True)
passes('check_length: 2-d array', pv.check_length, MATRIX, exact_length=2)
passes('check_length exact_length: array', pv.check_length, ARRAY, exact_length=3)
fails(
    'check_length exact_length: tuple of another length', pv.check_length, VECTOR, exact_length=2
)
fails('check_length min_length: short tuple', pv.check_length, VECTOR, min_length=4)
fails('check_length max_length: long tuple', pv.check_length, VECTOR, max_length=2)
fails('check_length must_be_1d: 2-d array', pv.check_length, MATRIX, must_be_1d=True)
fails('check_length: float', pv.check_length, 1.5, exact_length=1)

# The object checks
passes('check_number: float', pv.check_number, 1.5)
passes('check_number: int', pv.check_number, 1)
passes('check_number: np.float64', pv.check_number, np.float64(1.5))
passes('check_number: complex', pv.check_number, 1j)
fails('check_number: string', pv.check_number, 'a')
fails('check_number: 0-d array', pv.check_number, np.array(1.5))
passes('check_string: string', pv.check_string, 'abc')
passes('check_string allow_subclass False: string', pv.check_string, 'abc', allow_subclass=False)
passes('check_string: np.str_', pv.check_string, np.str_('abc'))
fails('check_string: int', pv.check_string, 1)
fails(
    'check_string allow_subclass False: np.str_',
    pv.check_string,
    np.str_('abc'),
    allow_subclass=False,
)
passes('check_sequence: list', pv.check_sequence, [1, 2])
passes('check_sequence: tuple', pv.check_sequence, (1, 2))
passes('check_sequence: string', pv.check_sequence, 'ab')
fails('check_sequence: set', pv.check_sequence, {1, 2})
fails('check_sequence: array', pv.check_sequence, ARRAY)
passes('check_iterable: list', pv.check_iterable, [1, 2])
passes('check_iterable: array', pv.check_iterable, ARRAY)
passes('check_iterable: set', pv.check_iterable, {1, 2})
fails('check_iterable: int', pv.check_iterable, 1)
passes('check_instance: int', pv.check_instance, 1, int)
passes('check_instance tuple of types: int', pv.check_instance, 1, (str, int))
passes('check_instance: subclass', pv.check_instance, True, int)
passes('check_instance allow_subclass False: int', pv.check_instance, 1, int, allow_subclass=False)
fails('check_instance: string', pv.check_instance, 'a', int)
fails(
    'check_instance allow_subclass False: subclass',
    pv.check_instance,
    True,
    int,
    allow_subclass=False,
)
passes('check_type: int', pv.check_type, 1, int)
passes('check_type tuple of types: int', pv.check_type, 1, (str, int))
fails('check_type: subclass', pv.check_type, True, int)
fails('check_type: string', pv.check_type, 'a', int)
passes('check_iterable_items: list', pv.check_iterable_items, [1, 2, 3], int)
passes('check_iterable_items tuple of types: list', pv.check_iterable_items, [1, 'a'], (int, str))
passes(
    'check_iterable_items allow_subclass False: list',
    pv.check_iterable_items,
    [1, 2],
    int,
    allow_subclass=False,
)
passes('check_iterable_items: empty list', pv.check_iterable_items, [], int)
fails('check_iterable_items: list with another type', pv.check_iterable_items, [1, 'a'], int)
fails(
    'check_iterable_items allow_subclass False: subclass',
    pv.check_iterable_items,
    [1, True],
    int,
    allow_subclass=False,
)
fails('check_iterable_items: int', pv.check_iterable_items, 1, int)
passes('check_contains: list', pv.check_contains, ['a', 'b'], 'a')
passes('check_contains: string', pv.check_contains, 'abc', 'a')
passes('check_contains: set', pv.check_contains, {'a', 'b'}, 'a')
passes('check_contains: range', pv.check_contains, range(10_000), 9_999)
fails('check_contains: list without it', pv.check_contains, ['a', 'b'], 'c')

# validate_array3
for kind in ('float tuple', 'int tuple', 'float list', 'float64 array', 'int64 array', 'subclass'):
    passes(f'validate_array3: {kind}', pv.validate_array3, INPUTS[kind])
passes('validate_array3: (1, 3) array', pv.validate_array3, ARRAY.reshape(1, 3))
passes('validate_array3: (3, 1) array', pv.validate_array3, ARRAY.reshape(3, 1))
passes('validate_array3 reshape False: tuple', pv.validate_array3, VECTOR, reshape=False)
passes('validate_array3 broadcast: float', pv.validate_array3, 1.5, broadcast=True)
passes('validate_array3 broadcast: one-item list', pv.validate_array3, [1.5], broadcast=True)
passes('validate_array3 broadcast: tuple', pv.validate_array3, VECTOR, broadcast=True)
passes(
    'validate_array3 dtype_out float to_tuple: tuple',
    pv.validate_array3,
    VECTOR,
    dtype_out=float,
    to_tuple=True,
)
passes(
    'validate_array3 must_be_nonnegative: tuple',
    pv.validate_array3,
    VECTOR,
    must_be_nonnegative=True,
)
passes(
    'validate_array3 must_be_in_range: array', pv.validate_array3, ARRAY, must_be_in_range=[0, 5]
)
fails('validate_array3: tuple of two', pv.validate_array3, (1.0, 2.0))
fails('validate_array3: float', pv.validate_array3, 1.5)
fails(
    'validate_array3 reshape False: (1, 3) array',
    pv.validate_array3,
    ARRAY.reshape(1, 3),
    reshape=False,
)
fails('validate_array3: nested tuple', pv.validate_array3, ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0)))
fails('validate_array3: string tuple', pv.validate_array3, ('a', 'b', 'c'))

# validate_arrayN
for kind in (
    'float',
    'float tuple',
    'int list',
    '32 float list',
    'float64 array',
    '1e5 float64 array',
):
    passes(f'validate_arrayN: {kind}', pv.validate_arrayN, INPUTS[kind])
passes('validate_arrayN: (1, N) array', pv.validate_arrayN, ARRAY.reshape(1, 3))
passes('validate_arrayN reshape False: tuple', pv.validate_arrayN, VECTOR, reshape=False)
passes('validate_arrayN must_have_length: tuple', pv.validate_arrayN, VECTOR, must_have_length=3)
passes(
    'validate_arrayN dtype_out float to_tuple: tuple',
    pv.validate_arrayN,
    VECTOR,
    dtype_out=float,
    to_tuple=True,
)
passes('validate_arrayN must_be_unique: tuple', pv.validate_arrayN, VECTOR, must_be_unique=True)
fails('validate_arrayN: 2-d array', pv.validate_arrayN, MATRIX)
fails('validate_arrayN reshape False: float', pv.validate_arrayN, 1.5, reshape=False)
fails(
    'validate_arrayN must_have_length: tuple of another length',
    pv.validate_arrayN,
    VECTOR,
    must_have_length=2,
)

# validate_arrayN_unsigned
passes('validate_arrayN_unsigned: int', pv.validate_arrayN_unsigned, 2)
passes('validate_arrayN_unsigned: int tuple', pv.validate_arrayN_unsigned, (0, 1, 2))
passes(
    'validate_arrayN_unsigned: integral float tuple', pv.validate_arrayN_unsigned, (0.0, 1.0, 2.0)
)
passes('validate_arrayN_unsigned: int64 array', pv.validate_arrayN_unsigned, np.array([0, 1, 2]))
passes(
    'validate_arrayN_unsigned: uint8 array',
    pv.validate_arrayN_unsigned,
    np.array([0, 1, 2], dtype=np.uint8),
)
passes('validate_arrayN_unsigned: 1e5 int64 array', pv.validate_arrayN_unsigned, LARGE_INT)
passes(
    'validate_arrayN_unsigned reshape False: tuple',
    pv.validate_arrayN_unsigned,
    (0, 1, 2),
    reshape=False,
)
passes(
    'validate_arrayN_unsigned dtype_out np.uint8: tuple',
    pv.validate_arrayN_unsigned,
    (0, 1, 2),
    dtype_out=np.uint8,
)
passes(
    'validate_arrayN_unsigned to_tuple: tuple',
    pv.validate_arrayN_unsigned,
    (0, 1, 2),
    to_tuple=True,
)
fails('validate_arrayN_unsigned: negative tuple', pv.validate_arrayN_unsigned, (0, -1, 2))
fails('validate_arrayN_unsigned: fractional tuple', pv.validate_arrayN_unsigned, (0, 1.5, 2))
fails(
    'validate_arrayN_unsigned: 2-d array', pv.validate_arrayN_unsigned, np.array([[0, 1], [2, 3]])
)

# validate_arrayNx3
passes('validate_arrayNx3: tuple', pv.validate_arrayNx3, VECTOR)
passes('validate_arrayNx3: nested tuple', pv.validate_arrayNx3, INPUTS['nested tuple'])
passes('validate_arrayNx3: nested list', pv.validate_arrayNx3, INPUTS['nested list'])
passes('validate_arrayNx3: float64 array', pv.validate_arrayNx3, ARRAY)
passes('validate_arrayNx3: 2-d array', pv.validate_arrayNx3, MATRIX)
passes('validate_arrayNx3: 1e5x3 float64 array', pv.validate_arrayNx3, POINTS)
passes('validate_arrayNx3 reshape False: 2-d array', pv.validate_arrayNx3, MATRIX, reshape=False)
passes(
    'validate_arrayNx3 must_be_finite: 1e5x3 float64 array',
    pv.validate_arrayNx3,
    POINTS,
    must_be_finite=True,
)
passes(
    'validate_arrayNx3 dtype_out float: nested list',
    pv.validate_arrayNx3,
    INPUTS['nested list'],
    dtype_out=float,
)
fails('validate_arrayNx3: tuple of two', pv.validate_arrayNx3, (1.0, 2.0))
fails('validate_arrayNx3 reshape False: tuple', pv.validate_arrayNx3, VECTOR, reshape=False)
fails('validate_arrayNx3: (3, 2) array', pv.validate_arrayNx3, MATRIX.T)

# validate_number
for kind in ('float', 'int', 'np.float64', 'np.int64', '0-d array'):
    passes(f'validate_number: {kind}', pv.validate_number, INPUTS[kind])
passes('validate_number: one-item list', pv.validate_number, [1.5])
passes('validate_number: one-item array', pv.validate_number, np.array([1.5]))
passes(
    'validate_number must_be_finite False: nan',
    pv.validate_number,
    float('nan'),
    must_be_finite=False,
)
fails('validate_number: nan', pv.validate_number, float('nan'))
fails('validate_number: bool', pv.validate_number, True)
passes('validate_number reshape False: float', pv.validate_number, 1.5, reshape=False)
passes('validate_number dtype_out float: int', pv.validate_number, 1, dtype_out=float)
passes('validate_number dtype_out int: float', pv.validate_number, 2.0, dtype_out=int)
passes(
    'validate_number dtype_out int: int beyond 64 bits', pv.validate_number, 2**70, dtype_out=int
)
passes('validate_number must_be_finite: float', pv.validate_number, 1.5, must_be_finite=True)
passes('validate_number must_be_integer: int', pv.validate_number, 2, must_be_integer=True)
passes(
    'validate_number must_be_nonnegative: float', pv.validate_number, 1.5, must_be_nonnegative=True
)
passes('validate_number must_be_in_range: float', pv.validate_number, 1.5, must_be_in_range=[0, 2])
passes('validate_number must_be_real False: complex', pv.validate_number, 1j, must_be_real=False)
passes('validate_number must_have_dtype: float', pv.validate_number, 1.5, must_have_dtype=float)
passes('validate_number must_have_dtype: int', pv.validate_number, 2, must_have_dtype=int)
passes(
    'validate_number must_have_dtype: np.int64',
    pv.validate_number,
    np.int64(2),
    must_have_dtype=int,
)
passes('validate_number to_list False: float', pv.validate_number, 1.5, to_list=False)
passes('validate_number name: float', pv.validate_number, 1.5, name='radius')
fails('validate_number: string', pv.validate_number, 'a')
fails('validate_number: tuple of two', pv.validate_number, (1.0, 2.0))
fails('validate_number reshape False: one-item list', pv.validate_number, [1.5], reshape=False)
fails('validate_number must_be_integer: float', pv.validate_number, 1.5, must_be_integer=True)
fails('validate_number must_be_in_range: float', pv.validate_number, 3.5, must_be_in_range=[0, 2])
fails('validate_number: complex', pv.validate_number, 1j)
fails(
    'validate_number: int beyond 64 bits as float', pv.validate_number, 2**70, dtype_out=np.int64
)

# validate_data_range
passes('validate_data_range: int list', pv.validate_data_range, [0, 1])
passes('validate_data_range: float tuple', pv.validate_data_range, (0.0, 1.0))
passes('validate_data_range: equal values', pv.validate_data_range, (1.0, 1.0))
passes('validate_data_range: float64 array', pv.validate_data_range, np.array([0.0, 1.0]))
fails('validate_data_range: (1, 2) array', pv.validate_data_range, np.array([[0.0, 1.0]]))
passes(
    'validate_data_range dtype_out float: int list',
    pv.validate_data_range,
    [0, 1],
    dtype_out=float,
)
passes('validate_data_range to_list: tuple', pv.validate_data_range, (0.0, 1.0), to_list=True)
passes(
    'validate_data_range to_tuple False: tuple', pv.validate_data_range, (0.0, 1.0), to_tuple=False
)
passes(
    'validate_data_range must_be_in_range: tuple',
    pv.validate_data_range,
    (0.0, 1.0),
    must_be_in_range=[0, 1],
)
fails('validate_data_range: descending tuple', pv.validate_data_range, (1.0, 0.0))
fails('validate_data_range: tuple of three', pv.validate_data_range, VECTOR)
fails('validate_data_range: float', pv.validate_data_range, 1.5)
fails('validate_data_range: string tuple', pv.validate_data_range, ('a', 'b'))

# validate_dimensionality
for value in (0, 1, 2, 3, '0D', '1D', '2D', '3D', 2.0, np.int64(2), [2]):
    passes(f'validate_dimensionality: {value!r}', pv.validate_dimensionality, value)
passes('validate_dimensionality reshape False: 2', pv.validate_dimensionality, 2, reshape=False)
passes(
    'validate_dimensionality must_be_in_range: 2',
    pv.validate_dimensionality,
    2,
    must_be_in_range=[1, 3],
)
fails('validate_dimensionality: 4', pv.validate_dimensionality, 4)
fails('validate_dimensionality: -1', pv.validate_dimensionality, -1)
fails('validate_dimensionality: 1.5', pv.validate_dimensionality, 1.5)
fails("validate_dimensionality: '4D'", pv.validate_dimensionality, '4D')
fails("validate_dimensionality: 'x'", pv.validate_dimensionality, 'x')
fails("validate_dimensionality: '2d'", pv.validate_dimensionality, '2d')
fails('validate_dimensionality: int beyond 64 bits', pv.validate_dimensionality, 2**70)
fails(
    'validate_dimensionality must_be_in_range: 0',
    pv.validate_dimensionality,
    0,
    must_be_in_range=[1, 3],
)

# validate_axes
X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
LEFT = np.diag([1.0, 1.0, -1.0])
SKEWED = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
passes('validate_axes: matrix', pv.validate_axes, np.eye(3))
passes('validate_axes: transposed matrix', pv.validate_axes, np.array([X, Y, Z], dtype=float).T)
passes('validate_axes: nested list', pv.validate_axes, [X, Y, Z])
passes('validate_axes: three vectors', pv.validate_axes, X, Y, Z)
passes('validate_axes: two vectors', pv.validate_axes, X, Y)
passes('validate_axes: scaled matrix', pv.validate_axes, np.eye(3) * 2)
passes('validate_axes normalize False: matrix', pv.validate_axes, np.eye(3), normalize=False)
passes(
    'validate_axes must_be_orthogonal False: skewed',
    pv.validate_axes,
    SKEWED,
    must_be_orthogonal=False,
)
passes(
    'validate_axes must_have_orientation left: left-handed',
    pv.validate_axes,
    LEFT,
    must_have_orientation='left',
)
passes(
    'validate_axes must_have_orientation None: left-handed',
    pv.validate_axes,
    LEFT,
    must_have_orientation=None,
)
passes(
    'validate_axes must_have_orientation None: two vectors',
    pv.validate_axes,
    X,
    Y,
    must_have_orientation='right',
)
passes('validate_axes name: matrix', pv.validate_axes, np.eye(3), name='Frame')
fails('validate_axes: skewed', pv.validate_axes, SKEWED)
fails('validate_axes: left-handed', pv.validate_axes, LEFT)
fails(
    'validate_axes must_have_orientation left: right-handed',
    pv.validate_axes,
    np.eye(3),
    must_have_orientation='left',
)
fails('validate_axes: zero vector', pv.validate_axes, np.zeros((3, 3)))
fails('validate_axes: one vector', pv.validate_axes, X)
fails('validate_axes: (2, 3) matrix', pv.validate_axes, MATRIX)
fails('validate_axes: parallel vectors', pv.validate_axes, X, X)

# validate_rotation
ROTATED = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
passes('validate_rotation: identity', pv.validate_rotation, np.eye(3))
passes('validate_rotation: rotation', pv.validate_rotation, ROTATED)
passes('validate_rotation: nested list', pv.validate_rotation, ROTATED.tolist())
passes('validate_rotation: reflection', pv.validate_rotation, LEFT)
passes(
    'validate_rotation must_have_handedness right: rotation',
    pv.validate_rotation,
    ROTATED,
    must_have_handedness='right',
)
passes(
    'validate_rotation must_have_handedness left: reflection',
    pv.validate_rotation,
    LEFT,
    must_have_handedness='left',
)
passes('validate_rotation tolerance: rotation', pv.validate_rotation, ROTATED, tolerance=1e-3)
passes('validate_rotation name: rotation', pv.validate_rotation, ROTATED, name='Orientation')
fails('validate_rotation: skewed', pv.validate_rotation, SKEWED)
fails('validate_rotation: scaled matrix', pv.validate_rotation, np.eye(3) * 2)
fails(
    'validate_rotation must_have_handedness right: reflection',
    pv.validate_rotation,
    LEFT,
    must_have_handedness='right',
)
fails(
    'validate_rotation must_have_handedness left: rotation',
    pv.validate_rotation,
    ROTATED,
    must_have_handedness='left',
)
fails('validate_rotation: 4x4 matrix', pv.validate_rotation, np.eye(4))

# validate_transform3x3 and validate_transform4x4
NOT_FINITE3 = np.full((3, 3), np.nan)
NOT_FINITE4 = np.full((4, 4), np.nan)
passes('validate_transform3x3: 3x3 array', pv.validate_transform3x3, np.eye(3))
passes('validate_transform3x3: nested list', pv.validate_transform3x3, np.eye(3).tolist())
passes('validate_transform3x3: int array', pv.validate_transform3x3, np.eye(3, dtype=int))
passes(
    'validate_transform3x3 must_be_finite False: nan',
    pv.validate_transform3x3,
    NOT_FINITE3,
    must_be_finite=False,
)
passes('validate_transform3x3 name: 3x3 array', pv.validate_transform3x3, np.eye(3), name='Matrix')
fails('validate_transform3x3: nan', pv.validate_transform3x3, NOT_FINITE3)
fails('validate_transform3x3: 4x4 array', pv.validate_transform3x3, np.eye(4))
fails('validate_transform3x3: tuple', pv.validate_transform3x3, VECTOR)
fails('validate_transform3x3: string', pv.validate_transform3x3, 'abc')
passes('validate_transform4x4: 4x4 array', pv.validate_transform4x4, np.eye(4))
passes('validate_transform4x4: 3x3 array', pv.validate_transform4x4, np.eye(3))
passes('validate_transform4x4: nested list', pv.validate_transform4x4, np.eye(4).tolist())
passes('validate_transform4x4: int array', pv.validate_transform4x4, np.eye(4, dtype=int))
passes(
    'validate_transform4x4 must_be_finite False: nan',
    pv.validate_transform4x4,
    NOT_FINITE4,
    must_be_finite=False,
)
passes('validate_transform4x4 name: 4x4 array', pv.validate_transform4x4, np.eye(4), name='Matrix')
fails('validate_transform4x4: nan', pv.validate_transform4x4, NOT_FINITE4)
fails('validate_transform4x4: (2, 3) array', pv.validate_transform4x4, MATRIX)
fails('validate_transform4x4: tuple', pv.validate_transform4x4, VECTOR)
fails('validate_transform4x4: string', pv.validate_transform4x4, 'abc')

try:
    from vtkmodules.vtkCommonMath import vtkMatrix3x3
    from vtkmodules.vtkCommonMath import vtkMatrix4x4
    from vtkmodules.vtkCommonTransforms import vtkTransform
except ModuleNotFoundError:
    pass
else:
    passes('validate_transform4x4: vtkMatrix4x4', pv.validate_transform4x4, vtkMatrix4x4())
    passes('validate_transform4x4: vtkTransform', pv.validate_transform4x4, vtkTransform())
    passes('validate_transform4x4: vtkMatrix3x3', pv.validate_transform4x4, vtkMatrix3x3())
    passes('validate_transform3x3: vtkMatrix3x3', pv.validate_transform3x3, vtkMatrix3x3())
    passes('validate_rotation: vtkMatrix3x3', pv.validate_rotation, vtkMatrix3x3())
    fails('validate_transform3x3: vtkMatrix4x4', pv.validate_transform3x3, vtkMatrix4x4())
    fails('validate_transform3x3: vtkTransform', pv.validate_transform3x3, vtkTransform())

try:
    from scipy.spatial.transform import Rotation
except ModuleNotFoundError:
    pass
else:
    passes('validate_transform3x3: Rotation', pv.validate_transform3x3, Rotation.identity())
    passes('validate_transform4x4: Rotation', pv.validate_transform4x4, Rotation.identity())
    passes('validate_rotation: Rotation', pv.validate_rotation, Rotation.identity())
    fails('validate_rotation: stack of Rotation', pv.validate_rotation, Rotation.random(2))


@pytest.mark.parametrize('case', PASSING.values(), ids=ids(PASSING))
def test_passing(benchmark, case) -> None:
    """Time one call that returns."""
    function, args, kwargs = case
    benchmark(partial(function, *args, **kwargs))


@pytest.mark.parametrize('case', FAILING.values(), ids=ids(FAILING))
def test_failing(benchmark, case) -> None:
    """Time one call that raises a validation error."""
    function, args, kwargs = case
    with pytest.raises((TypeError, ValueError)):
        function(*args, **kwargs)
    benchmark(swallow(*case))
