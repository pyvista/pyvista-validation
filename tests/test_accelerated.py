"""The C fast paths present exactly like the Python functions they stand in for."""

from __future__ import annotations

import gc
import importlib.util
import inspect
import itertools
import math
import numbers
import pickle
import random
import subprocess
import sys
from types import SimpleNamespace
from typing import Optional
from typing import Union
from unittest import mock
import warnings
import weakref

import numpy as np
import pytest

import pyvista_validation
from pyvista_validation import _accelerate
from pyvista_validation import _lazy_import


class NdarraySubclass(np.ndarray):
    """Minimal ndarray subclass, standing in for PyVista's pyvista_ndarray."""

    def __new__(cls, array):
        """Create the subclass from any array-like input."""
        return np.asarray(array).view(cls)


ACCELERATED = sorted(
    name
    for name, function in _accelerate.reference.items()
    if getattr(pyvista_validation, name) is not function
)

pytestmark = pytest.mark.skipif(not _accelerate.enabled, reason='the C extension is not in use')


@pytest.mark.parametrize('name', ACCELERATED)
def test_builtin_presents_like_the_python_function(name):
    builtin = getattr(pyvista_validation, name)
    function = _accelerate.reference[name]
    assert inspect.isbuiltin(builtin)
    assert builtin.__name__ == function.__name__
    assert builtin.__module__ == function.__module__
    assert builtin.__doc__ == function.__doc__
    expected = [
        (p.name, p.kind, p.default) for p in inspect.signature(function).parameters.values()
    ]
    actual = [(p.name, p.kind, p.default) for p in inspect.signature(builtin).parameters.values()]
    assert actual == expected


def test_every_public_function_is_registered():
    public = {name for name in dir(pyvista_validation) if name.startswith(('check_', 'validate_'))}
    assert set(_accelerate.reference) == public


# The fast paths must agree with the Python implementations on every input, including the
# ones they decline: the same result or the same error.


@pytest.fixture(scope='module')
def pure():
    """Load the Python implementations so that they call each other, not the C fast paths."""

    def keep(namespace, names):
        """Leave the module's functions as they are."""

    def load(name, **modules):
        spec = importlib.util.find_spec(f'pyvista_validation.{name}')
        module = importlib.util.module_from_spec(spec)
        no_op = mock.patch.object(_accelerate, 'accelerate', new=keep)
        with no_op, mock.patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
        return module

    check = load('check')
    validate = load('validate', **{'pyvista_validation.check': check})
    names = {**vars(check), **vars(validate)}
    return SimpleNamespace(**{k: v for k, v in names.items() if not k.startswith('__')})


def outcome(function, *args, **kwargs):
    """Return what a call returns or which error it raises, and the warnings it emits."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result = ('returned', function(*args, **kwargs))
        except Exception as error:  # noqa: BLE001
            result = ('raised', type(error), str(error))
    return (*result, [(w.category, str(w.message)) for w in caught])


def equal(a, b):
    """Return whether two results are the same value of the same type, NaN included."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return (
            a.dtype == b.dtype
            and a.shape == b.shape
            and a.flags.writeable == b.flags.writeable
            and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc'))
        )
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and math.isnan(a):
        return math.isnan(b)
    return bool(a == b)


def assert_same(fast, slow, *args, **kwargs):
    """Assert that the accelerated and the pure call agree."""
    expected = outcome(slow, *args, **kwargs)
    actual = outcome(fast, *args, **kwargs)
    compare(actual, expected)


def assert_same_fresh(fast, slow, make, *args, **kwargs):
    """Assert agreement on an input that each call must get fresh, like an iterator."""
    expected = outcome(slow, make(), *args, **kwargs)
    actual = outcome(fast, make(), *args, **kwargs)
    if expected[0] == 'returned':
        # Two fresh inputs only compare by type
        assert actual[0] == 'returned', actual
        assert type(actual[1]) is type(expected[1]), (actual[1], expected[1])
    else:
        compare(actual, expected)


def compare(actual, expected):
    """Assert that two outcomes are the same result or the same error."""
    if expected[0] == 'raised':
        assert actual == expected
    else:
        assert actual[0] == 'returned', actual
        assert equal(actual[1], expected[1]), (actual[1], expected[1])
        assert actual[2] == expected[2]


def sample_arrays():
    """Arrays of every dtype in every layout the loops treat differently."""
    out = {}
    for dtype in (
        'bool', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64',
        'float16', 'float32', 'float64', 'longdouble', 'complex128', 'str_',
    ):  # fmt: skip
        if dtype == 'bool':
            values = [True, False, True, True]
        elif dtype.startswith('uint'):
            values = [3, 0, 1, 2**63 + 5 if dtype == 'uint64' else 250]
        elif dtype.startswith('int'):
            values = [1, -2, 0, 5]
        elif dtype == 'complex128':
            values = [1 + 1j, 0, -1, 2]
        elif dtype == 'str_':
            values = ['b', 'a', 'c', 'a']
        else:
            values = [2.5, -1.5, -0.0, 0.0, 1.0, np.nan, np.inf, -np.inf]
        base = np.array(values, dtype=dtype)
        out[f'{dtype}-1d'] = base
        out[f'{dtype}-1d-step2'] = np.repeat(base, 2)[::2]
        out[f'{dtype}-1d-reversed'] = base[::-1]
        out[f'{dtype}-sorted'] = np.sort(base[np.isfinite(base)] if dtype[0] == 'f' else base)
        two = np.stack([base, base[::-1]])
        out[f'{dtype}-2d'] = two
        out[f'{dtype}-2d-T'] = two.T
        out[f'{dtype}-2d-F'] = np.asfortranarray(two)
        out[f'{dtype}-3d-slice'] = np.stack([two, two])[:, ::-1, 1:]
        out[f'{dtype}-0d'] = np.array(values[0], dtype=dtype)
        out[f'{dtype}-empty'] = base[:0]
    return out


ARRAYS = sample_arrays()
VALUES = [
    0,
    -1,
    1,
    0.5,
    2**63,
    2**64,
    np.float32(1),
    np.int8(-2),
    np.uint64(2**63),
    True,
    [1],
    'a',
]
RANGES = [
    [0, 1], [1, 0], [-1, 2**63], [0.5, 1.5], [0, np.inf], [np.nan, 1], [1, 2, 3], [True, False],
    np.array([0, 3], dtype=np.uint64), (-1.5, 4),
]  # fmt: skip


@pytest.mark.parametrize('array', ARRAYS.values(), ids=ARRAYS)
def test_value_checks_agree(array, pure):
    assert_same(pyvista_validation.check_finite, pure.check_finite, array)
    for equal_nan in (True, False):
        assert_same(pyvista_validation.check_unique, pure.check_unique, array, equal_nan=equal_nan)
    assert_same(pyvista_validation.check_nonnegative, pure.check_nonnegative, array)
    for strict in (True, False):
        assert_same(pyvista_validation.check_integer, pure.check_integer, array, strict=strict)
        for value in VALUES:
            assert_same(
                pyvista_validation.check_greater_than, pure.check_greater_than, array, value,
                strict=strict,
            )  # fmt: skip
            assert_same(
                pyvista_validation.check_less_than, pure.check_less_than, array, value,
                strict=strict,
            )  # fmt: skip
        for rng in RANGES:
            assert_same(
                pyvista_validation.check_range, pure.check_range, array, rng,
                strict_lower=strict, strict_upper=not strict,
            )  # fmt: skip


@pytest.mark.parametrize('array', ARRAYS.values(), ids=ARRAYS)
@pytest.mark.parametrize('axis', [None, -1, 0, 1, -2, 2, 0.0, 1.5, 'a'])
def test_sorted_agrees(array, axis, pure):
    for ascending in (True, False):
        for strict in (True, False):
            assert_same(
                pyvista_validation.check_sorted, pure.check_sorted, array,
                ascending=ascending, strict=strict, axis=axis,
            )  # fmt: skip


def validate_array_kwargs(rng, array):
    """Return a random combination of validate_array's options for the array."""
    shape = array.shape
    pick = rng.choice
    kwargs = {
        'must_have_shape': pick([None, shape, (-1,), (-1, 3), [(), shape], 0]),
        'must_have_ndim': pick([None, array.ndim, [0, 2], 1.0, 3]),
        'must_have_dtype': pick([None, np.number, np.floating, [np.integer, np.bool_], 'float64']),
        'must_have_length': pick([None, len(shape) and shape[0], [1, 2], 2.5, range(5)]),
        'must_have_min_length': pick([None, 0, 1, 3]),
        'must_have_max_length': pick([None, 1, 2, 8]),
        'must_be_nonnegative': bool(pick([False, True])),
        'must_be_finite': bool(pick([False, True])),
        'must_be_real': bool(pick([True, True, False])),
        'must_be_integer': bool(pick([False, True])),
        'must_be_sorted': pick([False, True, {'ascending': False}, {'strict': True, 'axis': 0}]),
        'must_be_unique': pick([None, None, False, True]),
        'must_be_in_range': pick([None, [0, 1], [-2, 2**63], [1, 0]]),
        'strict_lower_bound': bool(pick([False, True])),
        'strict_upper_bound': bool(pick([False, True])),
        'reshape_to': pick([None, -1, shape, (2, -1)]),
        'broadcast_to': pick([None, shape, (2, *shape)]),
        'dtype_out': pick([None, float, int, 'float32', bool, np.uint8]),
        'as_any': bool(pick([True, False])),
        'copy': bool(pick([False, True])),
        'to_list': bool(pick([False, True])),
        'to_tuple': bool(pick([False, True])),
    }
    return {key: value for key, value in kwargs.items() if value is not None}


@pytest.mark.parametrize('array', ARRAYS.values(), ids=ARRAYS)
def test_copy_returns_or_reuses_the_same_object(array, pure):
    """Whether copy=True hands back the input, which the value comparison cannot see."""
    for copy in (True, False):
        fast = pyvista_validation.validate_array(array, copy=copy, must_be_real=False)
        slow = pure.validate_array(array, copy=copy, must_be_real=False)
        assert (fast is array) == (slow is array)
        assert np.shares_memory(fast, array) == np.shares_memory(slow, array)


@pytest.mark.parametrize('array', ARRAYS.values(), ids=ARRAYS)
def test_validate_array_agrees(array, pure):
    rng = random.Random(array.dtype.name)
    inputs = [array, NdarraySubclass(array)]
    if array.ndim <= 2 and array.size:
        inputs.append(array.tolist())
    for _ in range(40):
        kwargs = validate_array_kwargs(rng, array)
        for value in inputs:
            assert_same(pyvista_validation.validate_array, pure.validate_array, value, **kwargs)


SHAPES = [(), (-1,), (4,), (2, 4), (-1, 4), [(), (4,)], 4, -1, 0, (1.5,), 'x', None, True, [(-2,)]]
NDIMS = [0, 1, 2, [0, 2], range(3), 1.0, 1.5, [1, 1.5], 'a', -1, np.array([1, 2])]
BASES = [
    np.floating, np.integer, np.number, np.generic, float, int, bool, 'float64', 'u1',
    (np.integer, np.bool_), [np.str_], [], None, 'not a dtype', 5, np.dtype('int8'),
]  # fmt: skip


@pytest.mark.parametrize('array', ARRAYS.values(), ids=ARRAYS)
def test_structural_checks_agree(array, pure):
    assert_same(pyvista_validation.check_real, pure.check_real, array)
    for shape in SHAPES:
        assert_same(pyvista_validation.check_shape, pure.check_shape, array, shape)
    for ndim in NDIMS:
        assert_same(pyvista_validation.check_ndim, pure.check_ndim, array, ndim)
    for base in BASES:
        assert_same(pyvista_validation.check_subdtype, pure.check_subdtype, array, base)
        assert_same(pyvista_validation.check_subdtype, pure.check_subdtype, array.dtype, base)


DTYPE_LIKES = ['uint8', np.dtype('f4'), float, int, np.int8, 1.5, [1, 2], 'abc', None, object]


@pytest.mark.parametrize('obj', DTYPE_LIKES, ids=repr)
def test_check_subdtype_agrees_on_dtype_likes(obj, pure):
    for base in BASES:
        assert_same(pyvista_validation.check_subdtype, pure.check_subdtype, obj, base)


SIZED = [
    lambda: [1, 2, 3], lambda: (1,), lambda: 'abc', lambda: 5, lambda: 5.0, lambda: True,
    lambda: np.int64(5), lambda: np.float32(1), lambda: np.array(5), lambda: np.zeros((2, 3)),
    lambda: np.zeros(0), lambda: {1: 2}, lambda: None, lambda: range(4), lambda: [[1], [2, 3]],
]  # fmt: skip
LENGTH_OPTIONS = [
    {}, {'exact_length': 3}, {'exact_length': [3, 4]}, {'exact_length': 2.5},
    {'exact_length': range(6)}, {'exact_length': 'a'}, {'min_length': 2}, {'max_length': 2},
    {'min_length': 1, 'max_length': 3}, {'min_length': 3, 'max_length': 1},
    {'min_length': np.nan}, {'max_length': -1}, {'min_length': 'a'}, {'must_be_1d': True},
    {'allow_scalar': True}, {'allow_scalar': True, 'exact_length': 1, 'must_be_1d': True},
]  # fmt: skip


@pytest.mark.parametrize('make', SIZED)
def test_check_length_agrees(make, pure):
    for options in LENGTH_OPTIONS:
        assert_same(pyvista_validation.check_length, pure.check_length, make(), **options)


class StrSubclass(str):
    """A str subclass, which exact-type checks reject."""


OBJECTS = [
    lambda: 0, lambda: 1.5, lambda: True, lambda: 1 + 1j, lambda: np.float64(1),
    lambda: np.int8(1),
    lambda: np.True_, lambda: np.array(1), lambda: np.array([1, 2]), lambda: 'a', lambda: b'a',
    lambda: StrSubclass('x'), lambda: [1], lambda: [1, 'a'], lambda: (1,), lambda: range(2),
    lambda: {1}, lambda: {1: 2}, lambda: None, lambda: object(), lambda: iter([1, 2]),
    lambda: (x for x in [1, 'a']),
]  # fmt: skip
CLASSINFOS = [
    int, str, (int, str), int | None, Optional[int], Union[int, str], numbers.Number,  # noqa: UP007, UP045
    np.generic, np.ndarray, object, [int], 5, (int, 5),
]  # fmt: skip
CONTAINERS = [lambda: [1, 2], lambda: (1, 2), lambda: {1, 2}, lambda: {1: 'a'}, lambda: 'abc',
              lambda: range(3), lambda: np.array([1, 2]), lambda: 5]  # fmt: skip


@pytest.mark.parametrize('make', OBJECTS)
def test_object_checks_agree(make, pure):
    same = assert_same_fresh
    for name in ('x', 5):
        same(pyvista_validation.check_number, pure.check_number, make, name=name)
        same(pyvista_validation.check_sequence, pure.check_sequence, make, name=name)
        same(pyvista_validation.check_iterable, pure.check_iterable, make, name=name)
        for allow_subclass in (True, False):
            same(
                pyvista_validation.check_string, pure.check_string, make,
                allow_subclass=allow_subclass, name=name,
            )  # fmt: skip
            for classinfo in CLASSINFOS:
                same(
                    pyvista_validation.check_instance, pure.check_instance, make, classinfo,
                    allow_subclass=allow_subclass, name=name,
                )  # fmt: skip
                same(pyvista_validation.check_type, pure.check_type, make, classinfo, name=name)
                same(
                    pyvista_validation.check_iterable_items, pure.check_iterable_items, make,
                    classinfo, allow_subclass=allow_subclass, name=name,
                )  # fmt: skip


@pytest.mark.parametrize('make', CONTAINERS)
def test_check_contains_agrees(make, pure):
    for item in (1, 3, 'a', 'bc', None, [1]):
        assert_same(pyvista_validation.check_contains, pure.check_contains, make(), item)


FAMILIES = [
    ('validate_number', {'reshape': [True, False]}),
    ('validate_data_range', {}),
    ('validate_arrayNx3', {'reshape': [True, False]}),
    ('validate_arrayN', {'reshape': [True, False]}),
    ('validate_arrayN_unsigned', {'reshape': [True, False]}),
    ('validate_array3', {'reshape': [True, False], 'broadcast': [True, False]}),
    ('validate_dimensionality', {'reshape': [True, False]}),
]
FAMILY_INPUTS = [
    1, 2.0, -1, 2.5, np.int8(2), np.float32(1.5), [2], [1, 2], [1, 2, 3], [[1, 2, 3]],
    [[1], [2], [3]], [[1, 2, 3], [4, 5, 6]], [0, 1], [1, 0], np.zeros((0, 3)), [], '2D', '4D',
    '1d', ['1D'], 'x', np.array([1e300]), [2**63], [300], True, [True, False], 2**70, -(2**70),
    10**400, [2**70, 1],
]  # fmt: skip


@pytest.mark.parametrize(('name', 'flags'), FAMILIES, ids=[f[0] for f in FAMILIES])
def test_families_agree(name, flags, pure):
    rng = random.Random(name)
    fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
    for value in FAMILY_INPUTS:
        assert_same(fast, slow, value)
        for _ in range(25):
            array = np.asarray(value) if not isinstance(value, str) else np.zeros(())
            kwargs = validate_array_kwargs(rng, array)
            kwargs = {k: v for k, v in kwargs.items() if rng.random() < 0.3}
            for flag, choices in flags.items():
                kwargs[flag] = rng.choice(choices)
            if name == 'validate_arrayN_unsigned' and rng.random() < 0.5:
                kwargs['dtype_out'] = rng.choice([int, np.uint8, 'int32', float])
            assert_same(fast, slow, value, **kwargs)


class FloatSubclass(float):
    """A float subclass, which the small-input path leaves to NumPy."""


# What the small-input path reads without NumPy, at its limits, and what it must leave alone.
SMALL_INPUTS = [
    1.5, 3, -0.0, float('nan'), float('inf'), 2**31 - 1, 2**31, -(2**31), -(2**31) - 1,
    2**53 + 1, 2**63 - 1, 2**63, -(2**63), -(2**63) - 1, 2**64, True, np.float64(1.5),
    FloatSubclass(1.5), (1.0, 2.0, 3.0), [1.0, 2.0, 3.0], (1, 2, 3), (1, 2.5, 3), (0.0, -0.0, 1.0),
    (3.0, 2.0, 1.0), (1.0, float('nan'), 3.0), (1.0, float('-inf'), 3.0), (1.5, 2.5, -3.5),
    (-1, 2, 3), (2**31 - 1, 0, 1), (2**31, 0, 1), (2147483647.5, 0.0, 1.0), (2147483648.0, 0, 1),
    (-2147483648.5, 0.0, 1.0), (-2147483649.0, 0, 1), (2**53 + 1, 0, 1), (2**53 + 1, 0.5, 1),
    (2**63 - 1, 0, 1), (2**63, 0, 1), (2**64, 0.5, 1), (1e300, 0.0, 1.0), (True, 2, 3),
    (1, np.float64(2), 3), (1, np.int8(2), 3), (1.0, FloatSubclass(2), 3.0), (1.0, '2', 3.0),
    (1.0, None, 3.0), (1.0, 2j, 3.0), ((1.0, 2.0, 3.0),), ([1.0], [2.0], [3.0]),
    (1.0, (2.0,), 3.0), (), [], (7.0,), [7], (0, 9, 0, 9, 0, 9), (0.0, 9.0, 0.0, 9.0, 0.0, 9.5),
    tuple(range(16)), tuple(range(17)), [0.5] * 16, [0.5] * 17,
]  # fmt: skip
SMALL_OPTIONS = {
    'must_have_shape': [(), 3, (3,), (-1,), -1, [(), (1,), 3], (1, 3), [3.0], 'x'],
    'must_have_ndim': [0, 1, [0, 1], 2, 1.5],
    'must_have_dtype': [np.floating, int],
    'must_have_length': [3, [1, 3, 6], 2, 2.5],
    'must_have_min_length': [0, 3, 4],
    'must_have_max_length': [2, 3, 20],
    'must_be_nonnegative': [True],
    'must_be_finite': [True],
    'must_be_real': [False],
    'must_be_integer': [True],
    'must_be_sorted': [True, {'ascending': False}],
    'must_be_in_range': [[0, 10], [-(2**31), 2**31], [1, 0], [0.5, 2.5]],
    'strict_lower_bound': [True],
    'strict_upper_bound': [True],
    'reshape_to': [-1, (-1,), 3, (3,), (), 1, (1, 3), (3, 1), 0, 1.5],
    'broadcast_to': [3, (3,), (), 1, (1,), 16, 17, (2, 3), 0, 'x'],
    'dtype_out': [float, int, np.float64, 'float32', bool, np.uint8, 'x'],
    'as_any': [False],
    'copy': [True],
    'to_list': [True],
    'to_tuple': [True],
}


def layout(result):
    """Return what tells a view from an array that owns its data."""
    if not isinstance(result, np.ndarray):
        return None
    return result.base is None, result.flags.owndata, result.flags.c_contiguous


@pytest.mark.parametrize('value', SMALL_INPUTS, ids=repr)
def test_small_input_agrees(value, pure):
    rng = random.Random(repr(value))
    families = [(name, flags) for name, flags in FAMILIES if name != 'validate_dimensionality']
    for round_ in range(150):
        name, flags = rng.choice([('validate_array', {}), *families])
        fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
        kwargs = {
            key: rng.choice(choices)
            for key, choices in SMALL_OPTIONS.items()
            if rng.random() < (0.5 if key in ('to_list', 'to_tuple') else 0.07)
        }
        if round_ == 0:
            kwargs = {}
        for flag, choices in flags.items():
            kwargs[flag] = rng.choice(choices)
        assert_same(fast, slow, value, **kwargs)
        expected, actual = outcome(slow, value, **kwargs), outcome(fast, value, **kwargs)
        if expected[0] == 'returned':
            assert layout(actual[1]) == layout(expected[1]), (name, kwargs)


def test_small_input_is_not_shared_with_the_result():
    """A list or tuple that passes validation comes back as a new object."""
    for value in ((1.0, 2.0, 3.0), [1.0, 2.0, 3.0], (1, 2, 3), [1, 2, 3]):
        for to_list in (True, False):
            result = pyvista_validation.validate_array3(
                value, to_list=to_list, to_tuple=not to_list
            )
            assert type(result) is (list if to_list else tuple)
            assert result is not value
            assert result == type(result)(value)
            assert [type(item) for item in result] == [type(item) for item in value]


def transform_inputs():
    """Return the inputs the transform validators take, and some they reject."""
    inputs = [
        np.eye(3), np.eye(4), np.eye(3, dtype=int), np.eye(4, dtype=int), np.eye(3).tolist(),
        np.arange(16.0).reshape(4, 4), np.arange(9.0).reshape(3, 3).T, np.eye(2), np.ones(3),
        np.full((3, 3), np.nan), np.full((4, 4), np.inf), 1.0, [1, 2, 3], 'abc', None, object(),
        np.array(['a']), NdarraySubclass(np.eye(3)), NdarraySubclass(np.eye(4, dtype=int)),
        np.arange(16).reshape(4, 4).T, np.eye(4, dtype=np.float32), np.eye(3, dtype=np.float32),
        np.arange(9, dtype=np.float16).reshape(3, 3).T,
    ]  # fmt: skip
    if HAS_VTK:
        rotated = vtkMatrix3x3()
        rotated.SetElement(0, 1, 5.0)
        translated = vtkTransform()
        translated.Translate(1, 2, 3)
        translated.RotateZ(90)
        inputs += [vtkMatrix3x3(), rotated, vtkMatrix4x4(), vtkTransform(), translated]
    if HAS_SCIPY:
        inputs += [Rotation.identity(), Rotation.from_euler('xyz', [10, 20, 30], degrees=True)]
    return inputs


try:
    from vtkmodules.vtkCommonMath import vtkMatrix3x3
    from vtkmodules.vtkCommonMath import vtkMatrix4x4
    from vtkmodules.vtkCommonTransforms import vtkTransform
except ModuleNotFoundError:
    HAS_VTK = False
else:
    HAS_VTK = True
try:
    from scipy.spatial.transform import Rotation
except ModuleNotFoundError:
    HAS_SCIPY = False
else:
    HAS_SCIPY = True


@pytest.mark.parametrize('transform', transform_inputs(), ids=lambda x: type(x).__name__)
def test_transforms_agree(transform, pure):
    for must_be_finite in (True, False):
        for name in ('T', 1):
            assert_same(
                pyvista_validation.validate_transform4x4, pure.validate_transform4x4, transform,
                must_be_finite=must_be_finite, name=name,
            )  # fmt: skip
            assert_same(
                pyvista_validation.validate_transform3x3, pure.validate_transform3x3, transform,
                must_be_finite=must_be_finite, name=name,
            )  # fmt: skip


def non_finite_transform_inputs():
    """Return VTK and SciPy objects that hold a non-finite value."""
    inputs = []
    if HAS_VTK:
        for bad in (np.nan, np.inf, -np.inf):
            matrix3x3 = vtkMatrix3x3()
            matrix3x3.SetElement(0, 1, bad)
            matrix4x4 = vtkMatrix4x4()
            matrix4x4.SetElement(1, 1, bad)
            transform = vtkTransform()
            transform.Scale(bad, 1, 1)
            inputs += [matrix3x3, matrix4x4, transform]
    if HAS_SCIPY:
        inputs.append(Rotation.from_rotvec([np.inf, 0, 0]))
    return inputs


@pytest.mark.parametrize(
    'transform', non_finite_transform_inputs(), ids=lambda x: type(x).__name__
)
def test_non_finite_transform_objects_agree(transform, pure):
    # The first object of each type goes to Python, which resolves the lazy class
    pyvista_validation.validate_transform4x4(transform, must_be_finite=False)
    for options in ({}, {'must_be_finite': False}, {'must_be_finite': True, 'name': 'T'}):
        for name in ('validate_transform4x4', 'validate_transform3x3'):
            assert_same(
                getattr(pyvista_validation, name), getattr(pure, name), transform, **options
            )
    assert_same(pyvista_validation.validate_rotation, pure.validate_rotation, transform)


@pytest.mark.parametrize('size', [3, 4])
def test_transforms_agree_on_arrays_that_are_not_real(size, pure):
    huge = np.eye(size, dtype=int).tolist()
    huge[0][0] = 2**64
    arrays = [
        np.eye(size, dtype=bool), np.eye(size, dtype=complex), np.eye(size).astype(str),
        np.eye(size, dtype=object), np.eye(size, dtype=bool).tolist(), huge, True, 1j, b'abc', {},
    ]  # fmt: skip
    for array in arrays:
        for name in ('validate_transform4x4', 'validate_transform3x3', 'validate_rotation'):
            assert_same(getattr(pyvista_validation, name), getattr(pure, name), array)


def axes_inputs():
    """Return argument tuples for validate_axes, valid and not."""
    eye = np.eye(3)
    left = np.diag([1.0, 1.0, -1.0])
    bias = eye.copy()
    bias[0, 1] = 0.1
    inputs = [
        (eye,), (2 * eye,), (left,), (bias,), (np.eye(3, dtype=int),), (eye.tolist(),),
        ([[1, 0, 0], [1, 0, 0], [0, 1, 0]],), ([[2, 0, 0], [1, 0, 0], [0, 0, 1]],),
        ([[1, 0, 0], [0, 0, 0], [0, 0, 1]],), (np.full((3, 3), np.nan),), (np.eye(3)[:2],),
        ([1, 0, 0], [0, 1, 0]), ([1, 0, 0], [2, 0, 0]), ([0, 0, 0], [0, 1, 0]),
        ([1, 0, 0], [[0, 1, 0]], (0, 0, 1)), ([[1], [0], [0]], [0, 1, 0], [0, 0, -1]),
        ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]), ('abc',), (None,),
        (np.array([[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1]]),),
    ]  # fmt: skip
    if HAS_SCIPY:
        inputs.append((Rotation.from_euler('xyz', [10, 20, 30], degrees=True).as_matrix(),))
    return inputs


AXES_OPTIONS = [
    {},
    {'normalize': False},
    {'must_be_orthogonal': False},
    {'must_have_orientation': 'left'},
    {'must_have_orientation': None, 'must_be_orthogonal': False},
    {'must_have_orientation': 'up'},
    {'normalize': False, 'must_be_orthogonal': False, 'must_have_orientation': None},
    {'name': 1},
]


@pytest.mark.parametrize('axes', axes_inputs(), ids=str)
def test_validate_axes_agrees(axes, pure):
    for options in AXES_OPTIONS:
        assert_same(pyvista_validation.validate_axes, pure.validate_axes, *axes, **options)


def assert_same_bits(fast, slow, *args, **kwargs):
    """Assert agreement, and that returned arrays hold the same bytes."""
    assert_same(fast, slow, *args, **kwargs)
    expected = outcome(slow, *args, **kwargs)
    if expected[0] == 'returned':
        assert fast(*args, **kwargs).tobytes() == expected[1].tobytes()


AXES_BASES = {
    'right': np.array([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, 1.0]]),
    'left': np.array([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]]),
    'skewed': np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    'parallel': np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]]),
    'nearly-parallel': np.array([[1.0, 0.0, 0.0], [1.0, 1e-9, 0.0], [0.0, 0.0, 1.0]]),
    'nearly-orthogonal': np.array([[1.0, 1e-7, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    'zero-row': np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    'general': np.array([[0.3, -1.7, 0.9], [2.1, 0.4, -0.6], [-0.2, 0.8, 1.5]]),
}
AXES_EXPONENTS = [-323, -320, -310, *range(-300, 301, 25), 305, 308]


@pytest.mark.parametrize('base', AXES_BASES)
@pytest.mark.parametrize('exponent', AXES_EXPONENTS)
def test_validate_axes_agrees_at_any_scale(base, exponent, pure):
    with np.errstate(over='ignore'):
        axes = AXES_BASES[base] * float(f'1e{exponent}')
    bounded = max(-300, min(300, exponent))
    mixed = AXES_BASES[base] * [[float(f'1e{bounded}')], [1.0], [float(f'1e{-bounded}')]]
    forms = [
        (axes,), (axes[0], axes[1]), (axes[0], axes[1], axes[2]), (axes.tolist(),),
        (mixed,), (mixed[0], mixed[1]), (mixed[1], mixed[2]),
    ]  # fmt: skip
    for form in forms:
        for options in AXES_OPTIONS:
            assert_same_bits(
                pyvista_validation.validate_axes, pure.validate_axes, *form, **options
            )


def test_validate_axes_agrees_on_a_wide_range_within_a_row(pure):
    for small in (1e-200, 1e-300, 1e-310, 5e-324):
        axes = np.array([[1e200, small, 0.0], [-small, 1e200, 0.0], [0.0, 0.0, 1.0]])
        for form in ((axes,), (axes[0], axes[1])):
            for options in AXES_OPTIONS:
                assert_same_bits(
                    pyvista_validation.validate_axes, pure.validate_axes, *form, **options
                )


@pytest.mark.parametrize('exponent', [-1022, -501, -500, -499, -250, 250, 499, 500, 501, 1018])
def test_validate_axes_agrees_around_a_power_of_two(exponent, pure):
    rng = np.random.default_rng(exponent % 97)
    for index in range(60):
        axes = np.ldexp(rng.standard_normal((3, 3)), exponent + rng.integers(-2, 3, size=(3, 1)))
        if index % 3 == 0:
            axes[index % 2, index % 3] *= 2.0 ** -int(rng.integers(1, 1074))
        options = AXES_OPTIONS[index % len(AXES_OPTIONS)]
        for form in ((axes,), (axes[0], axes[1]), tuple(axes)):
            assert_same_bits(
                pyvista_validation.validate_axes, pure.validate_axes, *form, **options
            )


def test_validate_axes_agrees_on_random_axes(pure):
    rng = np.random.default_rng(0)
    for index in range(400):
        rotation, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        axes = rotation + rng.standard_normal((3, 3)) * 10.0 ** rng.uniform(-12, 0) * (index % 2)
        axes = axes * 10.0 ** rng.uniform(-3, 3, size=(3, 1))
        options = AXES_OPTIONS[index % len(AXES_OPTIONS)]
        for form in ((axes,), (axes[0], axes[1]), tuple(axes.tolist())):
            assert_same_bits(
                pyvista_validation.validate_axes, pure.validate_axes, *form, **options
            )


def rotation_inputs():
    """Return inputs for validate_rotation, valid and not."""
    nearly = np.eye(3)
    nearly[0, 0] += 1e-4
    inputs = [
        np.eye(3), -np.eye(3), 2 * np.eye(3), nearly, np.eye(3, dtype=int), np.eye(3).tolist(),
        np.eye(4), np.full((3, 3), np.nan), np.array([[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1]]),
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]), 'abc', None,
    ]  # fmt: skip
    if HAS_VTK:
        inputs.append(vtkMatrix3x3())
    if HAS_SCIPY:
        inputs += [Rotation.identity(), Rotation.from_euler('xyz', [10, 20, 30], degrees=True)]
    return inputs


@pytest.mark.parametrize('rotation', rotation_inputs(), ids=lambda x: type(x).__name__)
def test_validate_rotation_agrees(rotation, pure):
    for hand in ('right', 'left', None, 'up'):
        for tolerance in (1e-6, 1e-3, 0, 'a'):
            for name in ('R', 1):
                assert_same(
                    pyvista_validation.validate_rotation, pure.validate_rotation, rotation, hand,
                    tolerance=tolerance, name=name,
                )  # fmt: skip


# The block size and the size from which the loops drop the GIL, from src/fast/values.c.
BLOCK = 4096
GIL_RELEASE = 65536
LARGE = GIL_RELEASE + BLOCK + 2


@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64', 'int16', 'int64', 'uint8'])
@pytest.mark.parametrize('index', [0, BLOCK - 1, BLOCK, BLOCK + 1, GIL_RELEASE, LARGE - 2])
def test_large_arrays_agree(dtype, index, pure):
    """One element out of place at each block and GIL-release boundary must still be caught."""
    array = np.zeros(LARGE, dtype=dtype)
    assert_same(pyvista_validation.check_range, pure.check_range, array, [0, 1])
    assert_same(pyvista_validation.check_sorted, pure.check_sorted, array)
    array[index] = 5
    assert_same(pyvista_validation.check_range, pure.check_range, array, [0, 1])
    assert_same(pyvista_validation.check_sorted, pure.check_sorted, array)
    assert_same(
        pyvista_validation.validate_array, pure.validate_array, array,
        must_be_nonnegative=True, must_be_integer=True, must_be_in_range=[0, 5],
    )  # fmt: skip
    if dtype.startswith('float'):
        array[index] = np.nan
        assert_same(pyvista_validation.check_finite, pure.check_finite, array)
        assert_same(pyvista_validation.check_nonnegative, pure.check_nonnegative, array)
        assert_same(
            pyvista_validation.validate_array, pure.validate_array, array, must_be_finite=True
        )


BOUNDS = [
    [0, 5], (0, 5), [0.0, 5.0], [0, np.inf], [1, 1], [5, 0], [0.0, np.nan], [np.nan, 1],
    [True, 5], [0, 2**63], [2**62, 2**62 + 1], [-(2**63), 2**63 - 1], [np.float64(0), 5],
    [0, 5.5], [1.5, 2], (2**53 + 1, 2**53 + 2.0), [0], [0, 1, 2], np.array([0, 5]), [-0.0, 0.0],
]  # fmt: skip
BOUNDED = [
    1.5, 2, 0, -1, np.inf, np.float64(1.5), np.float32(1.5), np.int64(2), True, 2**62, 2**63,
    (1.0, 2.0, 3.0), (1, 2, 3), (1, 2.5, 3), (np.float64(1.0), 2.0, 3), [np.float64(1.0)] * 3,
    [np.float64(1.0), np.float32(2.0)], (np.int64(1), 2), (1.0, np.inf), (True, 2), (), 'a',
    np.array([1.0, 2.0]),
]  # fmt: skip


@pytest.mark.parametrize('bounds', BOUNDS, ids=repr)
@pytest.mark.parametrize('strict', [False, True])
def test_range_bounds_agree(bounds, strict, pure):
    for value in BOUNDED:
        assert_same(
            pyvista_validation.check_range, pure.check_range, value, bounds,
            strict_lower=strict, strict_upper=strict,
        )  # fmt: skip
        assert_same(
            pyvista_validation.validate_array, pure.validate_array, value,
            must_be_in_range=bounds, strict_lower_bound=strict, to_tuple=strict,
        )  # fmt: skip


@pytest.mark.parametrize('value', BOUNDED, ids=repr)
def test_checks_of_small_input_agree(value, pure):
    for name in ('check_finite', 'check_nonnegative', 'check_integer', 'check_unique'):
        assert_same(getattr(pyvista_validation, name), getattr(pure, name), value)
    for bound in (0, 1, 1.5, np.nan, 2**63, np.float64(1.0), True):
        for name in ('check_greater_than', 'check_less_than'):
            for strict in (True, False):
                fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
                assert_same(fast, slow, value, bound, strict=strict)
    for kwargs in ({}, {'to_tuple': True}, {'dtype_out': float, 'to_list': True}):
        assert_same(pyvista_validation.validate_array, pure.validate_array, value, **kwargs)


UNIQUE_ARRAYS = {
    'ascending': np.arange(50),
    'descending': np.arange(50)[::-1],
    'ascending float': np.arange(50.0),
    'repeat at the end': np.append(np.arange(50), 49),
    'repeat at the start': np.append(0, np.arange(50)),
    'shuffled': np.random.default_rng(0).permutation(50),
    'one nan': np.array([1.0, 2.0, np.nan]),
    'two nan': np.array([1.0, np.nan, np.nan]),
    'nan first': np.array([np.nan, 1.0, 2.0]),
    'zeros of both signs': np.array([-0.0, 0.0]),
    'infinities': np.array([-np.inf, 0.0, np.inf]),
    '2-d': np.arange(6).reshape(2, 3),
    '2-d Fortran': np.asfortranarray(np.arange(6).reshape(2, 3)),
    '2-d repeat': np.array([[1, 2], [2, 3]]),
    'strided': np.arange(20)[::2],
    'reversed': np.arange(20.0)[::-3],
    'float16': np.array([1, 2, np.nan], dtype=np.float16),
    'uint64': np.array([2**63, 2**64 - 1], dtype=np.uint64),
    'bool': np.array([False, True]),
    'empty': np.array([]),
}


@pytest.mark.parametrize('array', UNIQUE_ARRAYS.values(), ids=UNIQUE_ARRAYS)
@pytest.mark.parametrize('equal_nan', [True, False])
def test_unique_agrees(array, equal_nan, pure):
    assert_same(pyvista_validation.check_unique, pure.check_unique, array, equal_nan=equal_nan)
    assert_same(pyvista_validation.validate_array, pure.validate_array, array, must_be_unique=True)


INTEGER_TYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]


def shuffled_integers(dtype):
    """Return shuffled integer arrays of one dtype, with and without a repeat."""
    low, high = int(np.iinfo(dtype).min), int(np.iinfo(dtype).max)
    order = [int(k) for k in np.random.default_rng(1).permutation(200)]
    dense = [low + k for k in order]
    top = [high - k for k in order]
    sparse = [low + 50 * k for k in order if low + 50 * k <= high]
    wide = [high, low, 3, 1, 2]
    lists = [dense, top, sparse, wide, dense[:100], dense[::3], dense[::-1]]
    lists += [[*values, values[len(values) // 2]] for values in (dense, top, sparse, wide)]
    lists += [[dense[0], *dense]]
    arrays = [np.array(values, dtype=dtype) for values in lists]
    grid = np.array(dense, dtype=dtype).reshape(2, -1)
    return [*arrays, grid, np.asfortranarray(grid)]


@pytest.mark.parametrize('dtype', INTEGER_TYPES)
def test_unique_integers_agree_with_numpy(dtype, pure):
    for array in shuffled_integers(dtype):
        assert_same(pyvista_validation.check_unique, pure.check_unique, array)
        for candidate in (array, array.T[::2], array.astype(array.dtype.newbyteorder())):
            unique = np.unique(candidate).size == candidate.size
            try:
                pyvista_validation.check_unique(candidate)
            except ValueError:
                assert not unique
            else:
                assert unique


def test_unique_whole_int8_range():
    every = np.random.default_rng(2).permutation(256).astype(np.uint8)
    pyvista_validation.check_unique(every)
    pyvista_validation.check_unique(every.view(np.int8))
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        pyvista_validation.check_unique(np.append(every, np.uint8(7)))


@pytest.mark.parametrize('bad', [(0, 0, 0), (17, 19, 2), (39, 39, 3), (20, 0, 1)])
def test_finite_check_reads_every_element_of_a_cropped_array(bad, pure):
    for order in ('C', 'F'):
        whole = np.full((42, 42, 5), np.nan, order=order)
        for view in (
            whole[1:-1, 1:-1, :4],
            whole[1:-1, 1:-1, :4].transpose(2, 0, 1),
            whole[1:-1, 1:-1, :4][::-1, :, ::-1],
        ):
            view[...] = 1.0
            assert pyvista_validation.check_finite(view) is view
            view[tuple(np.minimum(bad, np.array(view.shape) - 1))] = np.nan
            assert_same(pyvista_validation.check_finite, pure.check_finite, view)


class ShrinksWhenRead:
    """Minimal object whose dtype attribute empties the list that holds it."""

    def __init__(self, items):
        """Hold the list to empty."""
        self.items = items

    @property
    def dtype(self):
        """Empty the list and name a dtype that does not match."""
        self.items.clear()
        return np.dtype(int)


def test_dtype_list_emptied_while_it_is_read():
    dtypes = []
    dtypes += [ShrinksWhenRead(dtypes), float]
    with pytest.raises((TypeError, IndexError)):
        pyvista_validation.validate_array([1.5], must_have_dtype=dtypes)


@pytest.mark.parametrize('dtype', [np.float64, np.float32, np.float16, np.int64, np.longdouble])
@pytest.mark.parametrize('order', ['C', 'F', 'transposed', 'strided', 'read-only'])
def test_3x3_padded_to_4x4_agrees(dtype, order, pure):
    matrix = np.arange(9, dtype=dtype).reshape(3, 3)
    if order == 'F':
        matrix = np.asfortranarray(matrix)
    elif order == 'transposed':
        matrix = matrix.T
    elif order == 'strided':
        matrix = np.arange(18, dtype=dtype).reshape(3, 6)[:, ::2]
    elif order == 'read-only':
        matrix.flags.writeable = False
    assert_same(pyvista_validation.validate_transform4x4, pure.validate_transform4x4, matrix)
    result = pyvista_validation.validate_transform4x4(matrix)
    assert layout(result) == layout(pure.validate_transform4x4(matrix))
    assert not np.shares_memory(result, matrix)


SEQUENCE_ARRAYS = {
    'float64': np.array([1.0, 2.0, 3.0]),
    'int64': np.array([1, 2, 3], dtype=np.int64),
    'int32': np.array([1, 2, 3], dtype=np.int32),
    'uint64': np.array([1, 2, 2**63], dtype=np.uint64),
    'float32': np.array([1.0, 2.0, 3.0], dtype=np.float32),
    'big-endian': np.array([1.0, 2.0, 3.0], dtype='>f8'),
    'strided': np.arange(6.0)[::2],
    'reversed': np.arange(3)[::-1],
    'read-only': np.broadcast_to(np.float64(1.5), (3,)),
    'nan': np.array([np.nan, np.inf, -0.0]),
    'empty': np.array([]),
    '2-d': np.arange(6.0).reshape(2, 3),
    '0-d': np.array(1.5),
    'subclass': NdarraySubclass([1.0, 2.0, 3.0]),
}


@pytest.mark.parametrize('array', SEQUENCE_ARRAYS.values(), ids=SEQUENCE_ARRAYS)
@pytest.mark.parametrize('dtype_out', [None, float, int, np.float64, np.float32])
def test_array_as_a_sequence_agrees(array, dtype_out, pure):
    for kwargs in ({'to_tuple': True}, {'to_list': True}, {}):
        if dtype_out is not None:
            kwargs['dtype_out'] = dtype_out
        assert_same(pyvista_validation.validate_array, pure.validate_array, array, **kwargs)
        expected = outcome(pure.validate_array, array, **kwargs)
        actual = outcome(pyvista_validation.validate_array, array, **kwargs)
        if expected[0] == 'returned' and isinstance(expected[1], np.ndarray):
            assert (actual[1] is array) == (expected[1] is array)


INFINITE_BOUNDS = [
    [-np.inf, np.inf], [0, np.inf], [-np.inf, 0], [np.inf, np.inf], [-np.inf, -np.inf],
    [-np.inf, 1.5], [1.5, np.inf],
]  # fmt: skip
BOUNDARY_VALUES = [
    np.nan, np.float64(np.nan), (1.0, np.nan), [np.nan], np.array([1.0, np.nan]),
    np.array([np.nan], dtype=np.float32), np.array([np.nan, 1], dtype=np.float16),
    np.array([np.nan], dtype=np.longdouble), np.inf, -np.inf, (np.inf, -np.inf), 1.5, (1, 2),
]  # fmt: skip


@pytest.mark.parametrize('bounds', INFINITE_BOUNDS, ids=repr)
@pytest.mark.parametrize('strict_lower', [False, True])
@pytest.mark.parametrize('strict_upper', [False, True])
def test_infinite_bounds_agree(bounds, strict_lower, strict_upper, pure):
    for value in BOUNDARY_VALUES:
        assert_same(
            pyvista_validation.check_range, pure.check_range, value, bounds,
            strict_lower=strict_lower, strict_upper=strict_upper,
        )  # fmt: skip
        assert_same(
            pyvista_validation.validate_array, pure.validate_array, value,
            must_be_in_range=bounds, strict_lower_bound=strict_lower,
            strict_upper_bound=strict_upper,
        )  # fmt: skip


@pytest.mark.parametrize('bound', [-np.inf, np.inf, 0, 1.5])
@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize('name', ['check_greater_than', 'check_less_than'])
def test_single_infinite_bound_agrees(bound, strict, name, pure):
    for value in BOUNDARY_VALUES:
        assert_same(
            getattr(pyvista_validation, name), getattr(pure, name), value, bound, strict=strict
        )


SWAPPED = ['>f8', '>f4', '>f2', '>i8', '>i4', '>u2']


@pytest.mark.parametrize('dtype', [*SWAPPED, '<f8', '<i2'])
@pytest.mark.parametrize('size', [3, 4])
@pytest.mark.parametrize('corner', [0, np.nan])
def test_transforms_agree_on_byte_order(dtype, size, corner, pure):
    if np.isnan(corner) and np.dtype(dtype).kind != 'f':
        pytest.skip('Only floating dtypes hold NaN.')
    matrix = np.arange(size * size, dtype=dtype).reshape(size, size)
    matrix[0, 0] = corner
    names = ['validate_transform4x4'] + ['validate_transform3x3'] * (size == 3)
    for name in names:
        assert_same(getattr(pyvista_validation, name), getattr(pure, name), matrix)


@pytest.mark.parametrize('dtype', SWAPPED)
@pytest.mark.parametrize('values', [[1, 5], [1, 500], [0, 1]])
def test_value_checks_agree_on_byte_order(dtype, values, pure):
    array = np.array(values, dtype=dtype)
    arrays = [array, array - 3, array + 0.5, array * np.nan][: 4 if array.dtype.kind == 'f' else 1]
    for swapped in arrays:
        swapped = swapped.astype(dtype)
        for name in ('check_finite', 'check_nonnegative', 'check_integer'):
            assert_same(getattr(pyvista_validation, name), getattr(pure, name), swapped)
        for name in ('check_greater_than', 'check_less_than'):
            assert_same(getattr(pyvista_validation, name), getattr(pure, name), swapped, 2)
        assert_same(pyvista_validation.check_range, pure.check_range, swapped, [0, 1.5])
        assert_same(
            pyvista_validation.validate_array, pure.validate_array, swapped,
            must_be_in_range=[0, 1.5], must_be_finite=True,
        )  # fmt: skip


CAST_DTYPES = [np.int8, np.int32, np.int64, np.uint8, np.uint64, int, '>i4']
CAST_INPUTS = [
    [127, -128], [128], [-129], [255.9], [-0.9], [-1.0], (2**31, 0), [2.0**63], [-(2.0**63)],
    [2.0**64], [np.nan], [np.inf], [1e300], np.array([300]), np.array([-1], dtype=np.int8),
    np.array([200], dtype=np.uint8), np.array([2**63], dtype=np.uint64),
    np.array([128.5], dtype=np.float32), np.array([1.0, 2.0], dtype='>f8'), np.array([]),
    [2**63 + 1, -1], (2**64 - 1, 0), [[2**63 + 1, -1], [0, 5]], [2**63 + 1, 1.5], [2**64, 1],
    np.array([1.5, 2.0], dtype='>f8'), np.array([300, 1], dtype='>u2'),
    np.array([40000.0], dtype=np.float16), np.ma.masked_array([2.0**63, 1.0]),
    np.ma.masked_array([1.5, 2.0], mask=[True, False]), [1.5, 2.0], np.arange(40.0) + 0.5,
]  # fmt: skip


@pytest.mark.parametrize('dtype_out', [None, float, *CAST_DTYPES])
@pytest.mark.parametrize('output', [{}, {'to_list': True}, {'to_tuple': True}])
@pytest.mark.parametrize('must_be_integer', [False, True])
def test_integer_dtype_out_agrees(dtype_out, output, must_be_integer, pure):
    for values in CAST_INPUTS:
        assert_same(
            pyvista_validation.validate_array, pure.validate_array, values,
            dtype_out=dtype_out, must_be_finite=False, must_be_integer=must_be_integer, **output,
        )  # fmt: skip


# Options that name sizes: every type of value, valid or not, for every function that takes it.

SIZE_VALUES = [
    3, 0, 1, 2, 6, -1, -2, np.int64(3), np.int64(-2), np.uint8(6), True, False, np.True_, 2.0, 2.5,
    np.timedelta64(3, 's'),
    np.float64(3.0), 2 + 0j, '2', None, [3], (3,), (2, 3), (3, 2), (-1,), (-1, 3), (1, 3), (), [],
    (-2, 3), (True, 3), (2.0, 3), (np.int64(2), 3), ('2', 3), [1, 3, 6], [1, 2.0], [True, 2],
    [[2]],
    range(4), np.array(3), np.array([3]), np.array([2, 3]), np.array([2.0, 3.0]), np.array([True]),
    np.array([[2, 3]]), np.array([2, 3], dtype=np.uint8), (2, 2, 2), 2**70, -(2**70),
]  # fmt: skip
SIZE_KEYS = [
    'reshape_to', 'broadcast_to', 'must_have_shape', 'must_have_ndim', 'must_have_length',
    'must_have_min_length', 'must_have_max_length',
]  # fmt: skip
SIZE_INPUTS = {
    'array 2x3': np.arange(6.0).reshape(2, 3),
    'array 3': np.array([1.0, 2.0, 3.0]),
    'array 1x3': np.array([[1, 2, 3]]),
    'list 3': [1.0, 2.0, 3.0],
    'tuple 3': (1, 2, 3),
    'list 1': [2],
    'list 2': [0, 1],
    'float': 2.0,
    'int': 2,
    'subclass': NdarraySubclass([1.0, 2.0, 3.0]),
    'masked': np.ma.array([1.0, 2.0, 3.0], mask=[False, False, True]),
}
SIZE_FUNCTIONS = {
    'validate_array': [{}, {'to_list': True}, {'to_tuple': True}, {'as_any': False}],
    'validate_number': [{}, {'reshape': False}],
    'validate_data_range': [{}],
    'validate_arrayNx3': [{}, {'reshape': False}],
    'validate_arrayN': [{}, {'reshape': False}],
    'validate_arrayN_unsigned': [{}, {'reshape': False}],
    'validate_array3': [{}, {'reshape': False}, {'broadcast': True}],
    'validate_dimensionality': [{}, {'reshape': False}],
}


def agree(fast, slow, *args, **kwargs):
    """Assert that the accelerated and the pure call agree, in the layout of an array too."""
    expected = outcome(slow, *args, **kwargs)
    actual = outcome(fast, *args, **kwargs)
    compare(actual, expected)
    if expected[0] == 'returned':
        assert layout(actual[1]) == layout(expected[1]), (args, kwargs)


@pytest.mark.parametrize('name', SIZE_FUNCTIONS)
@pytest.mark.parametrize('key', SIZE_KEYS)
def test_size_options_agree(name, key, pure):
    fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
    for size, flags in itertools.product(SIZE_VALUES, SIZE_FUNCTIONS[name]):
        for value in SIZE_INPUTS.values():
            agree(fast, slow, value, **{key: size}, **flags)


@pytest.mark.parametrize('size', SIZE_VALUES, ids=repr)
def test_size_checks_agree(size, pure):
    for value in [*SIZE_INPUTS.values(), 5, 1j, None, {1, 2}, 'abc', np.array(3)]:
        assert_same(pyvista_validation.check_shape, pure.check_shape, value, size)
        assert_same(pyvista_validation.check_shape, pure.check_shape, value, [size, (9, 9)])
        assert_same(pyvista_validation.check_ndim, pure.check_ndim, value, size)
        for allow_scalar in (False, True):
            kwargs = {'allow_scalar': allow_scalar}
            assert_same(pyvista_validation.check_length, pure.check_length, value, size, **kwargs)
            for key in ('min_length', 'max_length'):
                kwargs = {'allow_scalar': allow_scalar, key: size}
                assert_same(pyvista_validation.check_length, pure.check_length, value, **kwargs)
            kwargs = {'allow_scalar': allow_scalar, 'min_length': size, 'max_length': 3}
            assert_same(pyvista_validation.check_length, pure.check_length, value, **kwargs)


SORTED_VALUES = [
    True, False, {}, {'ascending': False}, {'strict': True}, {'axis': 0}, {'bad': 1}, 'descending',
    None, 0, 1, [], (), np.True_, np.False_, 1.5,
]  # fmt: skip


@pytest.mark.parametrize('must_be_sorted', SORTED_VALUES, ids=repr)
def test_must_be_sorted_agrees(must_be_sorted, pure):
    for value in ([3, 1], [1, 3], (1.0, 1.0), np.array([[2, 1], [0, 5]]), [], 2.0, [1, np.nan]):
        for output in ({}, {'to_list': True}, {'to_tuple': True}):
            assert_same(
                pyvista_validation.validate_array, pure.validate_array, value,
                must_be_sorted=must_be_sorted, **output,
            )  # fmt: skip
            assert_same(
                pyvista_validation.validate_arrayN, pure.validate_arrayN, value,
                must_be_sorted=must_be_sorted, **output,
            )  # fmt: skip


DIMENSIONALITIES = [
    '0D', '1D', '2D', '3D', '4D', '9D', '0D3', '1D2', 'D2', '2DD', ' 2D', '2D ', '+2D', '2', '٣D',
    '99999999999999999999D', '2d', 'D', '', np.str_('2D'), ['2D'], ['2D', '1D'], [['3D']],
    np.array('1D'), np.array(['0D']), ['2D', 1], b'2D', 0, 3, 4, -1, 2.0, 2.5, [3], True, None,
]  # fmt: skip


@pytest.mark.parametrize('dimensionality', DIMENSIONALITIES, ids=repr)
def test_dimensionality_spellings_agree(dimensionality, pure):
    fast, slow = pyvista_validation.validate_dimensionality, pure.validate_dimensionality
    options = [
        {}, {'reshape': False}, {'to_list': False}, {'must_be_in_range': [0, 10]},
        {'dtype_out': float}, {'broadcast_to': (3,)}, {'broadcast_to': None}, {'reshape_to': ()},
        {'reshape': False, 'reshape_to': None}, {'reshape': False, 'reshape_to': ()},
    ]  # fmt: skip
    for kwargs in options:
        agree(fast, slow, dimensionality, **kwargs)


TIME_INPUTS = [
    np.timedelta64(5, 's'),
    np.array([1, 2], dtype='timedelta64[s]'),
    np.datetime64('2020-01-01'),
    np.array(['2020-01-01'], dtype='datetime64[D]'),
    True,
    np.array([1 + 0j]),
    np.array([1.0], dtype=np.float16),
    np.array([1], dtype='>i4'),
]


@pytest.mark.parametrize('value', TIME_INPUTS, ids=repr)
def test_real_checks_agree_on_times(value, pure):
    assert_same(pyvista_validation.check_real, pure.check_real, value)
    assert_same(pyvista_validation.check_integer, pure.check_integer, value, strict=True)
    for name in (
        'validate_array',
        'validate_number',
        'validate_arrayN',
        'validate_arrayN_unsigned',
    ):
        assert_same(getattr(pyvista_validation, name), getattr(pure, name), value)
    assert_same(
        pyvista_validation.validate_arrayN_unsigned, pure.validate_arrayN_unsigned, value,
        dtype_out=np.uint8,
    )  # fmt: skip


class _ArrayProtocol:
    """An object NumPy reads through ``__array__``, which returns the array it holds."""

    def __init__(self, array):
        self.array = array

    def __array__(self, dtype=None, copy=None):
        return self.array


COPIED = {
    '__array__': lambda: _ArrayProtocol(np.arange(4.0)),
    '__array__ subclass': lambda: _ArrayProtocol(NdarraySubclass([1.0, 2.0])),
    '__array__ empty': lambda: _ArrayProtocol(np.array([])),
    'bytearray': lambda: bytearray(b'abcd'),
    'memoryview': lambda: memoryview(bytearray(b'abcd')),
    'ndarray': lambda: np.arange(4.0),
    'view': lambda: np.arange(8.0)[::2],
    'empty': lambda: np.array([]),
    'subclass': lambda: NdarraySubclass([1.0, 2.0]),
    'masked': lambda: np.ma.array([1.0, 2.0], mask=[False, True]),
    'list': lambda: [1.0, 2.0],
    'tuple': lambda: (1, 2),
    'nested': lambda: [[1, 2], [3, 4]],
    'float': lambda: 2.0,
    'numpy float': lambda: np.float64(2.0),
    'range': lambda: range(3),
    'structured scalar': lambda: np.ones(2, [('a', int)])[0],
    'list subclass': lambda: type('Listed', (list,), {})([1, 2]),
}


@pytest.mark.parametrize('kind', COPIED)
@pytest.mark.parametrize('copy', [True, False])
@pytest.mark.parametrize('as_any', [True, False])
def test_copy_agrees(kind, copy, as_any, pure):
    def result(function, **kwargs):
        value = COPIED[kind]()
        source = np.asarray(getattr(value, 'array', value))
        out = function(value, copy=copy, as_any=as_any, must_be_real=False, **kwargs)
        shares = isinstance(out, np.ndarray) and bool(np.shares_memory(out, source))
        return out, shares, out is getattr(value, 'array', value), layout(out)

    for kwargs in ({}, {'dtype_out': float}, {'reshape_to': -1}, {'to_list': True}):
        expected = result(pure.validate_array, **kwargs)
        actual = result(pyvista_validation.validate_array, **kwargs)
        assert equal(actual[0], expected[0])
        assert actual[1:] == expected[1:], kwargs
        if copy:
            assert not actual[1]
            # An empty array shares no memory with anything, so it comes back as it is
            assert not actual[2] or kind == 'empty'


UNSIGNED_RANGES = [
    None, [0, 1000], [0, 10, 20], 5, [], [1, 0], (0, 127), [5, 5], [0, np.inf], [-5, 10],
    [[0, 10]],
    [0.5, 2.5], 'ab', [0, 2**64], np.array([0, 200], dtype=np.uint8), [0, np.nan], [None, 3],
]  # fmt: skip
UNSIGNED_DTYPES = [
    int, np.int8, np.uint8, 'uint16', np.int64, np.uint64, '>i2', float, bool, None, 'bad',
    'timedelta64[s]', complex, [1, 2],
]  # fmt: skip
UNSIGNED_INPUTS = [
    [127], [128], [0], [5], [255], [256], [2**31], [2**63], [2**64 - 1], 2**70, [-1], [1.5],
    (1.0, 2.0), 42, [[1, 2]], np.array([2**63], dtype=np.uint64), np.array([200], dtype=np.uint8),
    [2**63, 1.0], [2**53 + 1, 1.0], [], [3, 1, 2], 2.0**70,
]  # fmt: skip


@pytest.mark.parametrize('dtype_out', UNSIGNED_DTYPES, ids=repr)
@pytest.mark.parametrize(
    'strict', [{}, {'strict_upper_bound': True}, {'strict_lower_bound': True}], ids=repr
)
def test_unsigned_ranges_agree(dtype_out, strict, pure):
    fast, slow = pyvista_validation.validate_arrayN_unsigned, pure.validate_arrayN_unsigned
    outputs = ({}, {'to_list': True}, {'to_tuple': True})
    for rng, value, output in itertools.product(UNSIGNED_RANGES, UNSIGNED_INPUTS, outputs):
        kwargs = {'dtype_out': dtype_out, **strict, **output}
        if rng is not None:
            kwargs['must_be_in_range'] = rng
        assert_same(fast, slow, value, **kwargs)
    for value in UNSIGNED_INPUTS:
        assert_same(fast, slow, value, **strict)


ITERABLES = {
    'generator': lambda: (i for i in range(3)),
    'iterator': lambda: iter([0, 1, 2]),
    'map': lambda: map(int, '012'),
    'list': lambda: [0, 1, 2],
    'set': lambda: {0, 1, 2},
    'dict': lambda: {0: 1},
    'keys': lambda: {0: 1}.keys(),
    'range': lambda: range(3),
    'array': lambda: np.array([0, 1, 2]),
    'matrix': lambda: np.array([[1, 2], [3, 4]]),
    'text': lambda: '012',
    'number': lambda: 5,
}


@pytest.mark.parametrize('kind', ITERABLES)
def test_iterators_agree_and_are_not_consumed(kind, pure):
    make = ITERABLES[kind]
    for item in (1, 7, '1', [1, 4]):
        assert_same_fresh(pyvista_validation.check_contains, pure.check_contains, make, item)
    for item_type in (int, str, (int, str)):
        fast, slow = pyvista_validation.check_iterable_items, pure.check_iterable_items
        assert_same_fresh(fast, slow, make, item_type)
    if kind in ('generator', 'iterator', 'map'):
        for function, argument in (('check_contains', 1), ('check_iterable_items', int)):
            iterator = make()
            with pytest.raises(TypeError, match='not an iterator'):
                getattr(pyvista_validation, function)(iterator, argument)
            assert list(iterator) == [0, 1, 2]


@pytest.mark.parametrize('value', [None, float, 'float64', np.array([1.0]), [1], 1.0], ids=repr)
def test_subdtype_of_none_agrees(value, pure):
    for base in (float, None, np.floating, [None, float], [float, None], (np.integer, None), []):
        assert_same(pyvista_validation.check_subdtype, pure.check_subdtype, value, base)
        if value is not None and not isinstance(value, (type, str)):
            assert_same(
                pyvista_validation.validate_array, pure.validate_array, value, must_have_dtype=base
            )


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
def test_matrix_shapes_agree(pure):
    matrices = [
        np.matrix([[1.0, 2.0], [3.0, 4.0]]),
        np.matrix([[1.0, 2.0, 3.0]]),
        np.matrix([[5.0]]),
    ]
    shapes = [None, -1, 4, 3, (1, 4), (4,), (-1, 2), (2, 2), (1, 3), (2, 2, 2), (3, 3), (), (1, 1)]
    for matrix, reshape_to, broadcast_to in itertools.product(matrices, shapes, shapes):
        for as_any in (True, False):
            assert_same(
                pyvista_validation.validate_array, pure.validate_array, matrix,
                reshape_to=reshape_to, broadcast_to=broadcast_to, as_any=as_any,
            )  # fmt: skip
    for name in ('validate_arrayN', 'validate_array3', 'validate_number', 'validate_arrayNx3'):
        for matrix, as_any in itertools.product(matrices, (True, False)):
            assert_same(
                getattr(pyvista_validation, name), getattr(pure, name), matrix, as_any=as_any
            )


FLOAT64_EDGES = [2**53, 2**53 + 1, 2**63 - 1, 2**63, 2**64 - 1, 2**64]
EDGE_INTEGERS = sorted(
    {sign * edge + step for sign in (1, -1) for edge in FLOAT64_EDGES for step in (-1, 0, 1)}
    | {0, 2**70 + 1, -(2**70) - 1}
)
EDGE_FLOATS = sorted(
    {
        near
        for edge in EDGE_INTEGERS
        for near in (
            math.nextafter(float(edge), -math.inf),
            float(edge),
            math.nextafter(float(edge), math.inf),
        )
    }
)


def edge_inputs():
    """Return inputs of every kind with values where float64 stops holding every integer."""
    out = []
    for dtype in INTEGER_TYPES:
        info = np.iinfo(dtype)
        held = [i for i in EDGE_INTEGERS if info.min <= i <= info.max]
        out += [np.array([i], dtype=dtype) for i in held]
        out += [np.array(held, dtype=dtype), np.array(held[-1], dtype=dtype)]
    for dtype in (np.float64, np.float32, np.float16):
        with np.errstate(over='ignore'):
            out += [np.array([f], dtype=dtype) for f in EDGE_FLOATS[::2]]
            out += [np.array(EDGE_FLOATS, dtype=dtype), np.array([2.0**53, np.nan], dtype=dtype)]
    out += [np.array([True, False]), np.array([2.0**63], dtype=np.longdouble)]
    out += [np.ma.masked_array([1, 2**62], mask=[False, True])]
    out += [np.array([2**53 + 1, 2**62])[::-1], np.array([2**63 - 1], dtype='>i8')]
    out += EDGE_INTEGERS
    out += EDGE_FLOATS[::3]
    out += [[i] for i in EDGE_INTEGERS[::2]] + [(i, 0.5) for i in EDGE_INTEGERS[::3]]
    out += [np.int64(2**53 + 1), np.uint64(2**64 - 1), np.float32(2.0**53)]
    return out


EDGE_INPUTS = edge_inputs()
EDGE_BOUNDS = [
    *EDGE_INTEGERS, *EDGE_FLOATS, math.inf, -math.inf, math.nan, 2**2000, -(2**2000),
    np.int64(2**53 + 1), np.int64(-(2**63)), np.uint64(2**64 - 1), np.uint64(2**63),
    np.float32(2.0**53), np.float64(2.0**63), np.array(2**53 + 1), np.array(2.0**64),
    np.longdouble(2.0**53), True,
]  # fmt: skip
EDGE_RANGE_BOUNDS = [
    0, 0.5, -(2**53) - 1, 2**53, 2**53 + 1, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1, 2**64,
    2**70 + 1, float(2**53), float(2**63), -float(2**63), float(2**64), -math.inf, math.inf,
    math.nan,
]  # fmt: skip
EDGE_RANGES = [
    *[list(pair) for pair in itertools.product(EDGE_RANGE_BOUNDS, repeat=2)],
    *[tuple(pair) for pair in itertools.product(EDGE_RANGE_BOUNDS[::3], repeat=2)],
    np.array([0, 2**64 - 1], dtype=np.uint64), np.array([-(2**53) - 1, 2**53 + 1]),
    np.array([-0.5, 2.0**63]), np.array([0.5, 2.0**53], dtype=np.float32),
    [np.uint64(2**64 - 2), np.uint64(2**64 - 1)], [0.5, np.uint64(2**64 - 2)],
    [np.int64(2**53 + 1), 2.0**60], [np.float32(0.5), 2**53 + 1], (np.float64(-1.0), 2**53 + 1),
    range(2**53, 2**53 + 2), [0, 2**2000], [False, True], [0, 1, 2], 5,
]  # fmt: skip


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.parametrize('name', ['check_greater_than', 'check_less_than'])
def test_bounds_at_the_edges_of_float64_agree(strict, name, pure):
    for value, bound in itertools.product(EDGE_INPUTS, EDGE_BOUNDS):
        assert_same(
            getattr(pyvista_validation, name), getattr(pure, name), value, bound, strict=strict
        )


@pytest.mark.parametrize('strict_lower', [False, True])
@pytest.mark.parametrize('strict_upper', [False, True])
def test_ranges_at_the_edges_of_float64_agree(strict_lower, strict_upper, pure):
    for value, rng in itertools.product(EDGE_INPUTS[::3], EDGE_RANGES):
        assert_same(
            pyvista_validation.check_range, pure.check_range, value, rng,
            strict_lower=strict_lower, strict_upper=strict_upper,
        )  # fmt: skip
        assert_same(
            pyvista_validation.validate_array, pure.validate_array, value,
            must_be_in_range=rng, strict_lower_bound=strict_lower,
            strict_upper_bound=strict_upper,
        )  # fmt: skip


@pytest.mark.parametrize('dtype_out', [int, np.uint64, np.uint8])
def test_unsigned_ranges_at_the_edges_of_float64_agree(dtype_out, pure):
    for value, rng in itertools.product(EDGE_INPUTS[::3], EDGE_RANGES[::5]):
        assert_same(
            pyvista_validation.validate_arrayN_unsigned, pure.validate_arrayN_unsigned, value,
            must_be_in_range=rng, dtype_out=dtype_out,
        )  # fmt: skip


@pytest.mark.parametrize('output', [{}, {'to_list': True}, {'dtype_out': float}])
def test_number_ranges_at_the_edges_of_float64_agree(output, pure):
    for value, rng in itertools.product([*EDGE_INTEGERS, *EDGE_FLOATS[::3]], EDGE_RANGES[::2]):
        assert_same(
            pyvista_validation.validate_number, pure.validate_number, value,
            must_be_in_range=rng, **output,
        )  # fmt: skip


SIZED_FROM_DATA = [
    str, 'str', 'U', np.str_, np.dtype('U'), bytes, 'S', np.bytes_, np.void, np.datetime64,
    np.timedelta64, 'U8', 'S2', 'M8[s]', 'm8[s]', 'V4',
]  # fmt: skip
SIZED_INPUTS = [
    [300], [1.5], np.int8(100), 0, 2**31 - 1, np.array([True]), np.array(['ab', 'c'], dtype='>U2'),
    np.zeros(3, dtype=[('a', 'f8')]), np.timedelta64(1, 's'), np.array([b'ab']), [[1, 22], [3, 4]],
]  # fmt: skip


@pytest.mark.parametrize('dtype_out', SIZED_FROM_DATA, ids=repr)
@pytest.mark.parametrize('output', [{}, {'to_list': True}, {'to_tuple': True}])
def test_dtype_out_sized_from_the_data_agrees(dtype_out, output, pure):
    for values in SIZED_INPUTS:
        # NumPy 1 can crash when it casts bytes that are not a date to datetime64
        if np.__version__ < '2' and dtype_out == 'M8[s]' and np.asarray(values).dtype.kind == 'S':
            continue
        for name in ('validate_array', 'validate_arrayN', 'validate_number'):
            fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
            actual = outcome(fast, values, dtype_out=dtype_out, must_be_real=False, **output)
            expected = outcome(slow, values, dtype_out=dtype_out, must_be_real=False, **output)
            compare(actual, expected)
            if isinstance(expected[1], np.ndarray):
                assert actual[1].dtype.str == expected[1].dtype.str
                assert (actual[1] is values) == (expected[1] is values)


class IntSubclass(int):
    """Minimal int subclass, which NumPy reads as the object dtype."""


OBJECT_DTYPES = [
    object,
    'O',
    'object',
    np.object_,
    np.dtype(object),
    list,
    type(None),
    IntSubclass,
]


@pytest.mark.parametrize('dtype_out', OBJECT_DTYPES, ids=repr)
@pytest.mark.parametrize('output', [{}, {'to_list': True}, {'to_tuple': True}])
def test_object_dtype_out_agrees(dtype_out, output, pure):
    for values in ([1, 2], 0, [1.0, 1.0], np.array([1.5, 2.5]), [[1, 2], [3, 4]]):
        for name in (
            'validate_array',
            'validate_arrayN',
            'validate_data_range',
            'validate_number',
        ):
            assert_same(
                getattr(pyvista_validation, name), getattr(pure, name), values,
                dtype_out=dtype_out, **output,
            )  # fmt: skip


def rotation_z(degrees):
    """Return the rotation about z by an angle in degrees."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


MASKED = {
    'all masked': np.ma.masked_array([1.5, 2.0], mask=[True, True]),
    'all masked int8': np.ma.masked_array(np.array([0, 1, 2], 'int8'), mask=True),
    'all masked bool': np.ma.masked_array(np.array([0, 1, 1], bool), mask=True),
    'middle masked': np.ma.masked_array([1, 0, 3], mask=[False, True, False]),
    'first masked': np.ma.masked_array(np.array([-1.0, 1.0], 'float16'), mask=[True, False]),
    'unmasked': np.ma.masked_array([0, 1, 2]),
    'scalar': np.ma.masked_array(5.0, mask=True),
    'constant': np.ma.masked,
    'nan masked': np.ma.masked_array([np.nan, 1.0], mask=[True, False]),
    '3x3': np.ma.masked_array(rotation_z(30), mask=np.eye(3, dtype=bool)),
    '4x4': np.ma.masked_array(np.eye(4), mask=True),
    'in a list': [np.ma.masked_array([1.0, 2.0], mask=[True, False])],
}
MASKED_CALLS = [
    ('check_finite', (), {}),
    ('check_nonnegative', (), {}),
    ('check_integer', (), {}),
    ('check_integer', (), {'strict': True}),
    ('check_real', (), {}),
    ('check_unique', (), {}),
    ('check_sorted', (), {}),
    ('check_sorted', (), {'ascending': False, 'strict': True}),
    ('check_greater_than', (-1,), {}),
    ('check_less_than', (5,), {'strict': False}),
    ('check_range', ([0, 1],), {}),
    ('check_shape', ((-1,),), {}),
    ('check_ndim', (1,), {}),
    ('check_length', (), {'exact_length': 3}),
    ('validate_array', (), {}),
    ('validate_array', (), {'must_be_sorted': True}),
    ('validate_array', (), {'must_be_in_range': [0, 1]}),
    ('validate_array', (), {'must_be_finite': True, 'must_be_nonnegative': True}),
    ('validate_array', (), {'must_be_unique': True}),
    ('validate_array', (), {'copy': True}),
    ('validate_array', (), {'as_any': False, 'copy': True}),
    ('validate_array', (), {'reshape_to': (1, -1)}),
    ('validate_array', (), {'broadcast_to': (2, 3)}),
    ('validate_array', (), {'dtype_out': float}),
    ('validate_array', (), {'to_tuple': True}),
    ('validate_array', (), {'to_list': True}),
    ('validate_arrayN', (), {}),
    ('validate_arrayNx3', (), {}),
    ('validate_array3', (), {}),
    ('validate_arrayN_unsigned', (), {}),
    ('validate_number', (), {}),
    ('validate_data_range', (), {}),
    ('validate_dimensionality', (), {}),
    ('validate_transform3x3', (), {}),
    ('validate_transform4x4', (), {}),
    ('validate_rotation', (), {}),
    ('validate_axes', (), {}),
]  # fmt: skip


def same_memory_layout(actual, expected, given):
    """Assert that two returned arrays relate to the input and own their data alike."""
    assert (actual is given) == (expected is given)
    assert actual.flags.owndata == expected.flags.owndata
    assert actual.flags.c_contiguous == expected.flags.c_contiguous
    assert actual.flags.f_contiguous == expected.flags.f_contiguous
    assert type(actual.base) is type(expected.base)
    if isinstance(expected, np.ma.MaskedArray):
        assert np.array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))


@pytest.mark.parametrize('array', MASKED.values(), ids=MASKED)
@pytest.mark.parametrize('call', MASKED_CALLS, ids=repr)
def test_masked_array_input_agrees(array, call, pure):
    name, args, kwargs = call
    actual = outcome(getattr(pyvista_validation, name), array, *args, **kwargs)
    expected = outcome(getattr(pure, name), array, *args, **kwargs)
    compare(actual, expected)
    if isinstance(expected[1], np.ndarray):
        same_memory_layout(actual[1], expected[1], array)


MASKED_SPECS = [
    np.ma.masked, np.ma.masked_array([1, 2], mask=[True, False]),
    np.ma.masked_array([3, 2], mask=[True, False]), np.ma.masked_array([0, 1], mask=[True, False]),
    np.ma.masked_array([0, 5]), np.ma.masked_array(1, mask=True), np.ma.masked_array(1),
]  # fmt: skip


@pytest.mark.parametrize('spec', MASKED_SPECS, ids=repr)
def test_masked_array_as_a_spec_agrees(spec, pure):
    fast = pyvista_validation
    for values in ([], [1, 2, 3], 0, 'abc', np.array([1.0, 2.0])):
        assert_same(fast.check_ndim, pure.check_ndim, values, spec)
        assert_same(fast.check_length, pure.check_length, values, spec)
        assert_same(fast.check_length, pure.check_length, values, min_length=spec)
        assert_same(fast.check_length, pure.check_length, values, max_length=spec)
        assert_same(fast.check_greater_than, pure.check_greater_than, values, spec, strict=False)
        assert_same(fast.check_less_than, pure.check_less_than, values, spec)
        assert_same(fast.check_range, pure.check_range, values, spec)
        for key in ('must_have_ndim', 'must_have_length', 'must_be_in_range', 'must_have_shape'):
            for name in ('validate_array', 'validate_arrayN', 'validate_number'):
                assert_same(getattr(fast, name), getattr(pure, name), values, **{key: spec})


@pytest.mark.parametrize('dtype', SWAPPED)
@pytest.mark.parametrize('values', [[2, 1, 1], [1, 256], [1, 2, 3], [[1, 2], [0, 3]]])
@pytest.mark.parametrize('kwargs', [{}, {'ascending': False}, {'strict': True}, {'axis': 0}])
def test_sorted_agrees_on_byte_order(dtype, values, kwargs, pure):
    swapped = np.array(values, dtype=dtype)
    assert_same(pyvista_validation.check_sorted, pure.check_sorted, swapped, **kwargs)
    assert_same(
        pyvista_validation.validate_array,
        pure.validate_array,
        swapped,
        must_be_sorted=kwargs or True,
    )
    assert_same(pyvista_validation.check_unique, pure.check_unique, swapped)
    if swapped.shape == (2,):
        assert_same(pyvista_validation.validate_data_range, pure.validate_data_range, swapped)


@pytest.mark.parametrize('dtype', SWAPPED)
@pytest.mark.parametrize('values', [1, 3, [1, 1], [300.5], [2, 1], np.array([0.5])], ids=repr)
def test_bounds_agree_on_byte_order(dtype, values, pure):
    fast = pyvista_validation
    rng = np.array([0, 1], dtype=dtype)
    for strict in (False, True):
        bound = np.array(1, dtype=dtype)
        assert_same(fast.check_less_than, pure.check_less_than, values, bound, strict=strict)
        assert_same(fast.check_greater_than, pure.check_greater_than, values, bound, strict=strict)
        assert_same(fast.check_range, pure.check_range, values, rng, strict_upper=strict)
        for name in ('validate_array', 'validate_arrayN', 'validate_data_range'):
            assert_same(
                getattr(fast, name), getattr(pure, name), values,
                must_be_in_range=rng, strict_lower_bound=strict,
            )  # fmt: skip


AXES = [
    -1.0, 0.0, 1.0, -2.0, 2.0, 0.5, np.bool_(True), np.bool_(False), True, False, 0, 1, -1, -2, 2,
    -3, np.int64(-1), np.int8(1), np.uint8(0), np.float64(-1), np.float32(0), IntSubclass(0), None,
    '0', 2**70, (0,), [0],
]  # fmt: skip


@pytest.mark.parametrize('axis', AXES, ids=repr)
def test_sorted_axis_agrees(axis, pure):
    fast = pyvista_validation
    for values in ([1, 2], [[1, 2]], np.zeros((2, 2)), np.array([[1, 2], [0, 3]]), 5, []):
        assert_same(fast.check_sorted, pure.check_sorted, values, axis=axis)
        for name in ('validate_array', 'validate_arrayN'):
            assert_same(
                getattr(fast, name), getattr(pure, name), values, must_be_sorted={'axis': axis}
            )


DIMENSIONS = [True, False, (True,), (False,), (True, 3), (1, True), [True], 1, (1,), (1, 3), -1, 3]


@pytest.mark.parametrize('dims', DIMENSIONS, ids=repr)
def test_bool_as_a_dimension_agrees(dims, pure):
    fast = pyvista_validation
    for values in (5, [5], [1, 2, 3], [[1, 2, 3]], np.array([5.0]), []):
        for key in ('reshape_to', 'broadcast_to', 'must_have_shape', 'must_have_ndim'):
            for output in ({}, {'to_tuple': True}, {'to_list': True}):
                assert_same(
                    fast.validate_array, pure.validate_array, values, **{key: dims}, **output
                )
        assert_same(fast.check_shape, pure.check_shape, values, dims)


AXES_INPUTS = {
    'subclass': NdarraySubclass(rotation_z(30)),
    'subclass int': NdarraySubclass(np.eye(3, dtype=int)),
    'masked': np.ma.masked_array(rotation_z(30)),
    'matrix': rotation_z(30).view(np.matrix),
    'matrix identity': np.eye(3).view(np.matrix),
    'transposed': rotation_z(90).T,
    'fortran': np.asfortranarray(rotation_z(30)),
    'reversed': rotation_z(30)[::-1],
    'strided': np.repeat(rotation_z(30), 2, axis=1)[:, ::2],
    'float32 transposed': rotation_z(30).astype(np.float32).T,
    'int transposed': (2 * np.eye(3, dtype=int)).T,
    'contiguous': rotation_z(30),
    'list': rotation_z(30).tolist(),
    'tuple of subclass rows': tuple(NdarraySubclass(row) for row in rotation_z(30)),
}


@pytest.mark.parametrize('axes', AXES_INPUTS.values(), ids=AXES_INPUTS)
@pytest.mark.parametrize('normalize', [True, False])
def test_validate_axes_agrees_on_subclass_and_layout(axes, normalize, pure):
    actual = outcome(pyvista_validation.validate_axes, axes, normalize=normalize)
    expected = outcome(pure.validate_axes, axes, normalize=normalize)
    compare(actual, expected)
    if expected[0] == 'returned':
        same_memory_layout(actual[1], expected[1], axes)
    if not isinstance(axes, (list, tuple)):
        rows = outcome(pyvista_validation.validate_axes, *axes, normalize=normalize)
        compare(rows, outcome(pure.validate_axes, *axes, normalize=normalize))
        pair = outcome(pyvista_validation.validate_axes, axes[0], axes[1], normalize=normalize)
        compare(pair, outcome(pure.validate_axes, axes[0], axes[1], normalize=normalize))


class ReadOnce:
    """Minimal iterable whose items can only be read once."""

    def __init__(self, items):
        """Hold the one iterator over the items."""
        self.items = iter(items)

    def __iter__(self):
        """Return the same iterator every time."""
        return self.items


@pytest.mark.parametrize('must_contain', [2, 9, np.array([1, 2]), 'a'], ids=repr)
def test_check_contains_reads_a_single_use_iterable_alike(must_contain, pure):
    left = []
    for function in (pyvista_validation.check_contains, pure.check_contains):
        container = ReadOnce([1, 2, 3])
        outcome(function, container, must_contain)
        left.append(list(container))
    assert left[0] == left[1]


def test_import_does_not_load_masked_arrays():
    code = (
        'import sys, numpy; before = "numpy.ma" in sys.modules; '
        'import pyvista_validation; sys.exit(("numpy.ma" in sys.modules) != before)'
    )
    assert subprocess.run([sys.executable, '-c', code], check=False).returncode == 0


@pytest.mark.parametrize('must_contain', [2, 9, np.array([1, 2]), 'a'], ids=repr)
@pytest.mark.parametrize('make', [iter, lambda items: (item for item in items), reversed, list])
def test_check_contains_consumes_an_iterator_alike(must_contain, make, pure):
    left = []
    outcomes = []
    for function in (pyvista_validation.check_contains, pure.check_contains):
        container = make([1, 2, 3])
        outcomes.append(outcome(function, container, must_contain))
        left.append(list(container))
    assert left[0] == left[1]
    if outcomes[1][0] == 'raised' and make is not list:
        # The message shows the address of each iterator
        assert outcomes[0][:2] == outcomes[1][:2]
    else:
        compare(*outcomes)


@pytest.mark.parametrize('name', ACCELERATED)
def test_builtin_is_named_like_the_python_function(name):
    builtin = getattr(pyvista_validation, name)
    assert builtin.__qualname__ == _accelerate.reference[name].__qualname__
    assert pickle.loads(pickle.dumps(builtin)) is builtin


def test_duplicate_keyword_error_agrees(pure):
    sorted_spec = {'name': 'x'}
    assert_same(
        pyvista_validation.validate_array, pure.validate_array, 0, must_be_sorted=sorted_spec
    )
    assert_same(pyvista_validation.validate_array, pure.validate_array, [1, 2], must_be_sorted=1)


ROUNDED_INTEGERS = [2**53 + 1, -(2**53) - 1, 2**53, 2**63 - 1, 2**63, 2**64 - 1, -(2**63), 2**64]
ROUNDED_FLOATS = [1.0, 1.5, -3.0, 2.0**63, np.nan, np.inf, np.float32(2.0)]


@pytest.mark.parametrize('integer', [*ROUNDED_INTEGERS, np.uint64(2**53 + 1), True])
@pytest.mark.parametrize('dtype_out', [None, np.int32, np.int64, np.uint64, int, '>i8', 'u8'])
def test_dtype_out_agrees_on_integers_float64_rounds(integer, dtype_out, pure):
    fast, slow = pyvista_validation.validate_array, pure.validate_array
    for number in ROUNDED_FLOATS:
        sequences = [
            [integer, number], [number, integer], (integer, number, 7), [[integer], [number]],
            [[number, integer], [integer, 3]], [integer, -1, number],
        ]  # fmt: skip
        for values in sequences:
            for output in ({}, {'to_list': True}, {'to_tuple': True}):
                for extra in ({}, {'must_be_integer': True}, {'reshape_to': -1}):
                    kwargs = {'dtype_out': dtype_out, **output, **extra}
                    assert_same(fast, slow, values, must_be_finite=False, **kwargs)
            if dtype_out is not None:
                assert_same(
                    pyvista_validation.validate_arrayN_unsigned, pure.validate_arrayN_unsigned,
                    values, dtype_out=dtype_out,
                )  # fmt: skip


def test_dtype_out_that_equals_another_object_agrees(pure):
    fast, slow = pyvista_validation.validate_array, pure.validate_array
    for dtype_out in (True, 1, 1.0, np.int8(1), np.uint8(1), np.float16(1), np.float32(1)):
        for values in ([1.5], [1.5, 300], [-1, 300.7], [1.0, 2.0], [1e300], np.array([1e10])):
            assert_same(fast, slow, values, dtype_out=dtype_out)


def ordered_inputs():
    """Return arrays in and out of strict order, at sizes on both sides of the order test."""
    threshold = pyvista_validation.check._MIN_SIZE_TO_TEST_ORDER
    inputs = {}
    for size in (4, threshold - 2, threshold, threshold + 2):
        for dtype in ('i2', 'i8', 'u8', 'f4', 'f8', '>f8', '>i4'):
            ascending = np.arange(size).astype(dtype)
            repeated = ascending.copy()
            repeated[-1] = repeated[-2]
            inputs[f'{dtype} {size} ascending'] = ascending
            inputs[f'{dtype} {size} descending'] = ascending[::-1]
            inputs[f'{dtype} {size} repeated'] = repeated
            inputs[f'{dtype} {size} shuffled'] = np.random.default_rng(0).permutation(ascending)
            inputs[f'{dtype} {size} 2-d'] = ascending.reshape(2, -1)
            inputs[f'{dtype} {size} 2-d Fortran'] = np.asfortranarray(ascending.reshape(2, -1))
            inputs[f'{dtype} {size} 3-d'] = ascending.reshape(2, 1, -1)
            if ascending.dtype.kind == 'f':
                for index in (0, -1):
                    one = ascending.copy()
                    one[index] = np.nan
                    two = one.copy()
                    two[1] = np.nan
                    inputs[f'{dtype} {size} nan at {index}'] = one
                    inputs[f'{dtype} {size} two nan, one at {index}'] = two
                zeros = ascending.copy()
                zeros[:2] = [-0.0, 0.0]
                inputs[f'{dtype} {size} zeros of both signs'] = zeros
    inputs['0-d int'] = np.array(3)
    inputs['0-d float'] = np.array(2.5)
    inputs['empty int'] = np.array([], dtype=int)
    inputs['empty 2-d'] = np.zeros((3, 0))
    inputs['uint64 extremes'] = np.array([0, 2**63, 2**64 - 1], dtype=np.uint64)
    inputs['int64 extremes'] = np.array([-(2**63), 0, 2**63 - 1])
    inputs['int list'] = [1, 2, 3]
    inputs['float tuple'] = (1.0, 2.0, 3.0)
    inputs['nested list'] = [[1, 2, 3], [4, 5, 6]]
    return inputs


ORDERED_INPUTS = ordered_inputs()


@pytest.mark.parametrize('array', ORDERED_INPUTS.values(), ids=ORDERED_INPUTS)
def test_checks_of_ordered_and_integer_input_agree(array, pure):
    fast = pyvista_validation
    for equal_nan in (True, False):
        assert_same(fast.check_unique, pure.check_unique, array, equal_nan=equal_nan)
    for strict in (True, False):
        assert_same(fast.check_integer, pure.check_integer, array, strict=strict)
        for value in (0, -1, 1, 2.5, 2**63 - 1, -(2**63), 2**63, np.inf, np.nan):
            assert_same(
                fast.check_greater_than, pure.check_greater_than, array, value, strict=strict
            )
            assert_same(fast.check_less_than, pure.check_less_than, array, value, strict=strict)
        for axis in (-1, 0, 1, None):
            assert_same(fast.check_sorted, pure.check_sorted, array, axis=axis, strict=strict)
            assert_same(
                fast.check_sorted, pure.check_sorted, array, axis=axis, strict=strict,
                ascending=False,
            )  # fmt: skip
    for number in (0, 1, 2, 3, 4, 2**63 - 1, 2**63):
        assert_same(fast.check_ndim, pure.check_ndim, array, number)
        assert_same(fast.check_length, pure.check_length, array, number, allow_scalar=True)
        assert_same(fast.validate_array, pure.validate_array, array, must_have_length=number)
        assert_same(fast.validate_array, pure.validate_array, array, must_have_ndim=number)
    for shape in (3, (2, -1), (), [(4,), (-1, 3)]):
        assert_same(fast.check_shape, pure.check_shape, array, shape)
    for kwargs in (
        {'to_tuple': True},
        {'to_tuple': True, 'dtype_out': float},
        {'must_be_integer': True},
        {'must_be_unique': True, 'must_be_sorted': {'strict': True}},
        {'must_be_in_range': [0, 2**63 - 1], 'strict_lower_bound': True},
    ):
        assert_same(fast.validate_array, pure.validate_array, array, **kwargs)


def test_python_sort_axis_must_be_an_integer(pure):
    for array in ([1, 2], [[1, 2], [3, 4]]):
        with pytest.raises(TypeError, match='not iterable'):
            pure.check_sorted(array, axis=-1.0)


def test_python_integer_check_rejects_a_fully_masked_integer_array(pure):
    with pytest.raises(ValueError, match='integer-like'):
        pure.check_integer(np.ma.masked_array(1, mask=True))


# The paths that skip redundant work must return what the Python functions return: the same
# value, type, dtype, memory layout and relation to the input, or the same error and warnings.


def detail(result, value):
    """Return the layout of a result and how it relates to the input."""
    if not isinstance(result, np.ndarray):
        return type(result), result is value
    shares = isinstance(value, np.ndarray) and bool(np.shares_memory(result, value))
    flags = result.flags
    return (
        type(result), result.dtype.str, result.shape, result.strides, flags.c_contiguous,
        flags.f_contiguous, flags.writeable, flags.owndata, flags.aligned, result is value, shares,
    )  # fmt: skip


def assert_identical(fast, slow, value, *args, **kwargs):
    """Assert that the accelerated and the pure call agree, layout and warnings included."""
    expected = outcome(slow, value, *args, **kwargs)
    actual = outcome(fast, value, *args, **kwargs)
    compare(actual, expected)
    assert actual[-1] == expected[-1], (value, kwargs)
    if expected[0] == 'returned':
        assert detail(actual[1], value) == detail(expected[1], value), (value, kwargs)


def unaligned(values, dtype):
    """Return a contiguous array that starts one byte off its alignment."""
    dtype = np.dtype(dtype)
    buffer = bytearray(dtype.itemsize * len(values) + 1)
    array = np.ndarray(len(values), dtype, buffer=buffer, offset=1)
    array[:] = values
    return array


def packed(values, dtype):
    """Return an unaligned array whose stride is not a multiple of its item size."""
    record = np.zeros(len(values), dtype=[('pad', 'u1'), ('value', dtype)])
    record['value'] = values
    return record['value']


def read_only(array):
    """Return a copy of the array that cannot be written."""
    array = array.copy()
    array.flags.writeable = False
    return array


def layouts(values, dtype):
    """Return arrays of the values in each memory layout a fast path tells apart."""
    array = np.array(values, dtype=dtype)
    swapped = array.astype(array.dtype.newbyteorder())
    doubled = np.repeat(array, 2)
    return [
        array, array[::-1], doubled[::2], swapped, read_only(array), unaligned(values, dtype),
        packed(values, dtype), np.broadcast_to(array[:1], (3,)), array.reshape(1, -1),
        np.asfortranarray(np.stack([array, array])), np.stack([array, array]).T,
        np.stack([array, array])[:, ::-1], NdarraySubclass(array), np.array(array[0]),
        array[:0], array[:1],
    ]  # fmt: skip


DEFAULT_INT = np.array(0).dtype.type
CAST_ARRAYS = [
    *layouts([1.0, 2.0, 3.0], 'f8'), *layouts([1, 2, 3], 'i8'), *layouts([1.5, -0.0, 3.0], 'f8'),
    *layouts([1, 2, 3], 'i4'), *layouts([1, 2, 3], 'u8'), *layouts([1.0, 2.0, 3.0], 'f4'),
    np.array([2.0**63, 1.0]), np.array([-(2.0**63), 1.0]), np.array([np.nan, 1.0]),
    np.array([np.inf, 1.0]), np.array([2.0**53 + 2, -0.0]), np.array([2**62, -(2**63)]),
    np.array([2**53 + 1, 2**63 - 1]), np.arange(64.0), np.arange(65.0), np.arange(64),
    np.arange(65), np.arange(64.0)[::-1], np.arange(6.0).reshape(2, 3), np.array([1, 2, 3], 'q'),
    np.array([1, 2, 3], 'l'), np.array([1.0, 2.0], dtype=np.dtype('f8', metadata={'unit': 'm'})),
]  # fmt: skip
CAST_TARGETS = [
    float, int, np.float64, np.int64, DEFAULT_INT, np.longlong, np.intp, np.uint8, np.float32,
    'f8', 'i8', np.dtype('f8'), np.dtype('i8'), np.dtype('>f8'), np.dtype('>i8'), np.dtype('q'),
    np.dtype('f8', metadata={'unit': 's'}), np.dtype('i8', metadata={'unit': 's'}),
]  # fmt: skip


@pytest.mark.parametrize('dtype_out', CAST_TARGETS, ids=repr)
@pytest.mark.parametrize('output', [{}, {'to_list': True}, {'to_tuple': True}, {'copy': True}])
def test_dtype_out_cast_agrees(dtype_out, output, pure):
    for array in CAST_ARRAYS:
        for checks in ({}, {'must_be_integer': True}, {'must_be_finite': True, 'as_any': False}):
            assert_identical(
                pyvista_validation.validate_array, pure.validate_array, array,
                dtype_out=dtype_out, **checks, **output,
            )  # fmt: skip


@pytest.mark.parametrize('dtype_out', [np.dtype('f8', metadata={'unit': 's'}), float, int])
@pytest.mark.parametrize('values', [[1, 2, 3], [1.0, 2.0, 3.0]])
def test_dtype_out_cast_keeps_the_dtype_given(dtype_out, values, pure):
    array = np.array(values)
    expected = pure.validate_array(array, dtype_out=dtype_out)
    actual = pyvista_validation.validate_array(array, dtype_out=dtype_out)
    assert actual.dtype.metadata == expected.dtype.metadata
    assert (actual is array) == (expected is array)


def test_abstract_dtype_out_agrees(pure):
    # NumPy before 2.3 warns each time it reads an abstract scalar type as a dtype
    for array in (np.array([1.0, 2.0]), np.array([1, 2]), np.array([1.5, 2.0])):
        for dtype_out in (np.floating, np.integer, np.number):
            for checks in ({}, {'must_be_integer': True}, {'must_be_finite': True}):
                kwargs = {'dtype_out': dtype_out, **checks}
                fast = outcome(pyvista_validation.validate_array, array, **kwargs)
                slow = outcome(pure.validate_array, array, **kwargs)
                assert fast[0] == slow[0]
                if slow[0] == 'returned':
                    assert {w[0] for w in fast[-1]} == {w[0] for w in slow[-1]}


SORTED_SMALL = [
    (0, 1), [0, 1], (0.0, 1.0), (1, 0), (1.0, 0.0), (1, 1), (1.0, 1.0), (0, 1.0), (0.5, 1),
    (float('nan'), 1.0), (0.0, float('nan')), (float('-inf'), float('inf')), (-0.0, 0.0),
    (0.0, -0.0), (1, 2, 3), (3, 2, 1), (1, 2, 2), (1.0, 3.0, 2.0), (5,), [5.0], 5, 5.0,
    (2**53, 2**53 + 1), (2**62, 2**62 + 1), (-(2**63), 2**63 - 1), (2**31, 2**31 + 1),
    (0, 2**63), (0, 2**70), (True, False), (0, True), (DEFAULT_INT(0), 1), (DEFAULT_INT(1), 0),
    DEFAULT_INT(5), tuple(range(16)), tuple(range(15, -1, -1)), tuple(range(17)),
]  # fmt: skip
SORTED_SPECS = [
    True, {'strict': True}, {'ascending': False}, {'ascending': False, 'strict': True},
    {'axis': 0}, {'axis': -1}, {'axis': None}, {'axis': 1}, {'strict': 1}, {'bogus': True}, {},
]  # fmt: skip
SMALL_DTYPES = [
    None, int, float, np.integer, np.floating, (np.integer, np.floating), [float, int],
    np.number, DEFAULT_INT, np.float64, 'float64', 'int64', np.dtype('f8'), bool, 'bogus',
]  # fmt: skip


EXTRAS = [{}, {'dtype_out': float}, {'dtype_out': int}, {'must_be_in_range': [0, 5]}]


@pytest.mark.parametrize('value', SORTED_SMALL, ids=repr)
@pytest.mark.parametrize('output', [{'to_list': True}, {'to_tuple': True}])
def test_small_input_sorted_and_dtype_agree(value, output, pure):
    for must_be_sorted in (None, *SORTED_SPECS):
        for must_have_dtype in SMALL_DTYPES:
            for extra in EXTRAS:
                kwargs = {'must_be_sorted': must_be_sorted, 'must_have_dtype': must_have_dtype}
                assert_identical(
                    pyvista_validation.validate_array, pure.validate_array, value,
                    **kwargs, **extra, **output,
                )  # fmt: skip


@pytest.mark.parametrize('value', SORTED_SMALL, ids=repr)
def test_small_input_families_sorted_and_dtype_agree(value, pure):
    fast, slow = pyvista_validation.validate_data_range, pure.validate_data_range
    for kwargs in ({}, {'to_list': True}, {'dtype_out': float}, {'must_have_dtype': np.floating}):
        assert_identical(fast, slow, value, **kwargs)
    for must_have_dtype in (int, float, np.number):
        for extra in ({}, {'must_be_in_range': [1, float('inf')]}, {'must_be_sorted': True}):
            assert_identical(
                pyvista_validation.validate_number, pure.validate_number, value,
                must_have_dtype=must_have_dtype, **extra,
            )  # fmt: skip


INTEGER_SCALARS = [
    np.int8, np.int16, np.int32, np.int64, np.intc, np.longlong, np.intp, np.uint8, np.uint32,
    np.uint64, np.bool_, DEFAULT_INT,
]  # fmt: skip


class DefaultIntSubclass(DEFAULT_INT):
    """A subclass of the default integer scalar, which the small-input path leaves to NumPy."""


SCALAR_OPTIONS = [
    {}, {'to_list': True}, {'to_tuple': True}, {'dtype_out': float},
    {'dtype_out': int, 'must_be_integer': True}, {'must_be_in_range': [0, 5]},
    {'must_be_in_range': np.array([0, 5]), 'to_list': True},
    {'must_have_dtype': int, 'to_list': True}, {'must_be_sorted': True, 'to_tuple': True},
    {'must_have_length': np.int64(3), 'to_tuple': True}, {'must_be_finite': True},
    {'dtype_out': float, 'to_tuple': True}, {'must_be_nonnegative': True, 'to_list': True},
]  # fmt: skip
SCALAR_CHECKS = [
    'check_finite',
    'check_nonnegative',
    'check_integer',
    'check_real',
    'check_sorted',
]


@pytest.mark.parametrize(
    'scalar', [*INTEGER_SCALARS, DefaultIntSubclass], ids=lambda t: t.__name__
)
def test_integer_scalar_input_agrees(scalar, pure):
    one = scalar(1)
    values = [
        scalar(2), scalar(0), (one, scalar(2), scalar(3)), (one, 2, 3), [scalar(3), 2, 1],
        (one, 2.5, 3), (one, np.float64(2.0), 3), (scalar(0), 1), [scalar(2)], (one, True, 3),
        (one, 2**63, 3), (one, 2**70, 3), (one, None, 3), [one] * 16, [one] * 17,
    ]  # fmt: skip
    if np.dtype(scalar).kind == 'i':
        limits = np.iinfo(scalar)
        values += [scalar(-1), (scalar(-1), 0, 1), scalar(limits.max), scalar(limits.min)]
    for value in values:
        for name, _ in [('validate_array', {}), *FAMILIES]:
            fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
            accepted = inspect.signature(slow).parameters
            for kwargs in SCALAR_OPTIONS:
                if all(key in accepted for key in kwargs):
                    assert_identical(fast, slow, value, **kwargs)
        for name in SCALAR_CHECKS:
            assert_identical(getattr(pyvista_validation, name), getattr(pure, name), value)
        assert_identical(pyvista_validation.check_range, pure.check_range, value, [0, 5])
        assert_identical(pyvista_validation.check_greater_than, pure.check_greater_than, value, 0)


def long_sequences():
    """Return flat sequences longer than small input, and ones that only look flat."""
    big = 2**70
    floats = [float(i) for i in range(20)]
    ints = list(range(20))
    tails = [
        5, 2.5, big, -big, 2**63, 2**63 - 1, -(2**63), -(2**63) - 1, 2**31, -(2**31) - 1,
        float('nan'), float('inf'), -0.0, 1e300, True, None, 'a', np.float64(3.5), np.float32(3),
        DEFAULT_INT(3), np.int8(3), np.uint64(3), FloatSubclass(3.0), [1], (1.0,), np.array(1), 1j,
        2**53 + 1,
    ]  # fmt: skip
    sequences = [floats, ints, floats[::-1], [0.5] * 17, [7] * 17, [True] * 17, [floats, floats]]
    sequences += [[np.float64(x) for x in floats], [float('nan')] * 18, list(range(1000))]
    for tail in tails:
        sequences += [[*floats, tail], [*ints, tail], [tail, *ints], [tail, *floats]]
    return [*sequences, *map(tuple, sequences)]


@pytest.mark.parametrize(
    'kwargs',
    [
        {}, {'to_list': True}, {'to_tuple': True}, {'dtype_out': float}, {'dtype_out': int},
        {'dtype_out': float, 'to_tuple': True}, {'dtype_out': int, 'to_list': True},
        {'must_be_integer': True}, {'must_be_finite': True, 'must_be_sorted': True},
        {'must_have_dtype': int}, {'must_have_dtype': np.floating, 'to_tuple': True},
        {'copy': True}, {'as_any': False}, {'must_be_in_range': [0, 2**62], 'to_list': True},
        {'dtype_out': np.uint64}, {'dtype_out': np.int32, 'to_tuple': True},
    ],
    ids=repr,
)  # fmt: skip
def test_long_flat_sequence_agrees(kwargs, pure):
    for sequence in long_sequences():
        assert_identical(
            pyvista_validation.validate_array, pure.validate_array, sequence, **kwargs
        )
        assert_identical(
            pyvista_validation.validate_arrayN, pure.validate_arrayN, sequence, **kwargs
        )


RANGES = [
    [0.0, 100.0], [0, 100], [1, 50], [1.0, 50.0], [1, 50.0], [0.0, np.inf], [-np.inf, 100.0],
    [-np.inf, np.inf], [0, 2**63 - 1], [0, 2**64 - 1], [-(2**63), 0], [0.5, 50.5], [0, 255],
    [2, 49], [-1e300, 1e300], [0, 1e300], [np.nan, 1], [0, np.nan],
]  # fmt: skip
BAD_VALUES = [None, np.nan, np.inf, -np.inf, -1, 0.5, 101, 0, 256]


VALUE_DTYPES = ['f8', 'f4', 'f2', 'i8', 'i4', 'i1', 'u8', 'u2', 'u1', '?', '>f8', '>i4', 'g']


@pytest.mark.parametrize('dtype', VALUE_DTYPES)
@pytest.mark.parametrize('bad', BAD_VALUES, ids=repr)
def test_range_with_other_value_checks_agrees(dtype, bad, pure):
    rng = random.Random(f'{dtype}{bad}')
    for size in (3, 5000, 9000):
        array = (np.arange(size) % 50 + 1).astype(dtype)
        if bad is not None:
            try:
                array[rng.choice([0, size // 2, size - 1])] = bad
            except (ValueError, OverflowError, DeprecationWarning):
                continue
        for bounds in RANGES:
            lower, upper = rng.random() < 0.5, rng.random() < 0.5
            checks = {
                'must_be_finite': rng.random() < 0.7,
                'must_be_nonnegative': rng.random() < 0.3,
                'must_be_integer': rng.random() < 0.3,
            }
            assert_identical(
                pyvista_validation.validate_array, pure.validate_array, array,
                must_be_in_range=bounds, strict_lower_bound=lower, strict_upper_bound=upper,
                **checks,
            )  # fmt: skip
            assert_identical(
                pyvista_validation.check_range, pure.check_range, array, bounds,
                strict_lower=lower, strict_upper=upper,
            )  # fmt: skip


@pytest.mark.parametrize(
    'dtype', ['i1', 'i2', 'i4', 'i8', 'u1', 'u2', 'u4', 'u8', '?', '>i2', '>i8', '>u4', 'q', 'Q']
)
def test_integer_array_value_checks_agree(dtype, pure):
    for values in ([1, 2, 3], [0, 0, 0], [-1, 2, 3], [100] * 5000, list(range(-3, 70000))):
        with np.errstate(all='ignore'):
            whole = np.array(values).astype(dtype)
        views = (whole[::-1], whole[::2], whole.reshape(1, -1), np.array(whole[0]), whole[:0])
        for array in (whole, *views):
            for name in ('check_finite', 'check_integer', 'check_nonnegative'):
                assert_identical(getattr(pyvista_validation, name), getattr(pure, name), array)
            for checks in (
                {'must_be_finite': True}, {'must_be_integer': True}, {'must_be_nonnegative': True},
                {'must_be_finite': True, 'must_be_integer': True, 'must_be_nonnegative': True},
            ):  # fmt: skip
                assert_identical(
                    pyvista_validation.validate_array, pure.validate_array, array,
                    must_be_real=False, **checks,
                )  # fmt: skip


NUMBER_LISTS = [
    [0, 1], [1], (1,), [2, 3], (0, 1, 2), [3, 6, 12], [], (), [1, True], [True], [1.0], [1, 2.5],
    [1, 2**53], [1, 2**53 - 1], [1, -(2**53)], [1, 2**70], [1, -1], [[1]], [1, None], [1, 'a'],
    [np.int64(1)], [np.int64(3), 1], range(4), np.array([1, 3]), [1, 1, 1], [3.0, 1], [0],
]  # fmt: skip


@pytest.mark.parametrize('numbers', NUMBER_LISTS, ids=repr)
def test_ndim_and_length_sequences_agree(numbers, pure):
    arrays = [
        1.5, (1.0, 2.0, 3.0), [1, 2, 3], np.zeros(3), np.zeros((2, 3)), np.zeros(()), [],
        np.zeros((1, 3, 6)),
    ]  # fmt: skip
    fast, slow = pyvista_validation.check_length, pure.check_length
    for array in arrays:
        assert_identical(pyvista_validation.check_ndim, pure.check_ndim, array, numbers)
        assert_identical(fast, slow, array, exact_length=numbers)
        assert_identical(fast, slow, array, exact_length=numbers, allow_scalar=True)
        for output in ({}, {'to_list': True}, {'to_tuple': True, 'dtype_out': float}):
            assert_identical(
                pyvista_validation.validate_array, pure.validate_array, array,
                must_have_ndim=numbers, **output,
            )  # fmt: skip
            assert_identical(
                pyvista_validation.validate_array, pure.validate_array, array,
                must_have_length=numbers, **output,
            )  # fmt: skip


STRIDED_CHECKS = [
    {'must_be_finite': True}, {'must_be_nonnegative': True}, {'must_be_integer': True},
    {'must_be_in_range': [0, 100]}, {'must_be_finite': True, 'must_be_in_range': [1.0, 50.0]},
    {'must_be_finite': True, 'dtype_out': int}, {'must_be_integer': True, 'dtype_out': np.uint8},
]  # fmt: skip


def strided_views(array):
    """Return the views of an array that are neither contiguous nor simply strided."""
    views = [array[::-1], array[::2], array[..., ::-1], array.T, array.T[::2], array[1::3]]
    if array.ndim > 1:
        views += [array[:, :1], array[:, ::2], array.swapaxes(0, -1)[::2], array[::-1, ::-1]]
    else:
        views += [np.broadcast_to(array[:1], (4100,)), packed(array[:4200].tolist(), array.dtype)]
    return views


@pytest.mark.parametrize('dtype', ['f8', 'f4', 'f2', 'i8', 'i2', 'u8', 'u1', '?', '>f8', 'g'])
@pytest.mark.parametrize(
    'shape', [(9000, 3), (3, 9000), (70, 61, 2), (5000,), (70000,), (4097, 1), (2, 3, 4, 50)]
)
def test_value_checks_agree_on_strided_arrays(dtype, shape, pure):
    rng = random.Random(f'{dtype}{shape}')
    for bad in BAD_VALUES:
        array = (np.arange(int(np.prod(shape))) % 50 + 1).reshape(shape).astype(dtype)
        if bad is not None:
            try:
                array[tuple(rng.randrange(n) for n in shape)] = bad
            except (ValueError, OverflowError, DeprecationWarning):
                continue
        for view in strided_views(array):
            kwargs = rng.choice(STRIDED_CHECKS)
            assert_identical(
                pyvista_validation.validate_array, pure.validate_array, view, **kwargs
            )
            name = rng.choice(['check_finite', 'check_nonnegative', 'check_integer'])
            assert_identical(getattr(pyvista_validation, name), getattr(pure, name), view)
            assert_identical(pyvista_validation.check_range, pure.check_range, view, [1, 50])


AXES_VECTORS = [
    [1, 0, 0], (0, 1, 0), [0.0, 0.0, 1.0], (DEFAULT_INT(0), 0, 1), (np.float64(0.0), 1.0, 0.0),
    (1, 0.0, 0), [0, 2.5, 0], [0, 0, -1], [0, 0, 0], [1, 1, 0], (1.0, float('nan'), 0.0),
    (float('inf'), 0.0, 0.0), (2**62, 0, 0), (2**63, 0, 0), (2**70, 0, 0), (True, 0, 0), [1, 0],
    [[0, 1, 0]], (np.float32(1.0), 0.0, 0.0), np.array([1.0, 0.0, 0.0]), np.array([0, 1, 0]),
    np.array([0.0, 0.0, 1.0], dtype='>f8'), np.array([0.0, 9.0, 0.0, 9.0, 1.0])[::2],
    np.array([[0.0], [0.0], [1.0]]), np.array([0, 0, 1], dtype=np.uint8), 'x', None,
]  # fmt: skip


@pytest.mark.parametrize('first', AXES_VECTORS, ids=repr)
def test_validate_axes_agrees_on_separate_vectors(first, pure):
    fast, slow = pyvista_validation.validate_axes, pure.validate_axes
    loose = {'normalize': False, 'must_be_orthogonal': False, 'must_have_orientation': None}
    for second in AXES_VECTORS:
        for kwargs in ({}, {'normalize': False}, {'must_have_orientation': 'left'}):
            assert_identical(fast, slow, first, second, **kwargs)
        for third in ([0, 0, 1], (0.0, 0.0, -1.0), np.array([0, 0, 1])):
            for kwargs in ({}, loose):
                assert_identical(fast, slow, first, second, third, **kwargs)


@pytest.mark.parametrize('dtype', ['f8', 'f4', 'i8', '>f8', 'i1', 'g'])
def test_matrix_layouts_agree(dtype, pure):
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype)
    packed_rows = np.zeros(3, dtype=[('pad', 'u1'), ('row', dtype, 3)])
    packed_rows['row'] = rotation
    matrices = [
        rotation, np.asfortranarray(rotation), rotation[::-1], rotation.T, read_only(rotation),
        packed_rows['row'],
    ]  # fmt: skip
    for matrix in matrices:
        assert_same(pyvista_validation.validate_rotation, pure.validate_rotation, matrix)
        assert_same(pyvista_validation.validate_axes, pure.validate_axes, matrix)
        assert_same(pyvista_validation.validate_axes, pure.validate_axes, matrix, normalize=False)


@pytest.mark.parametrize(
    'dtype_out', [None, int, np.int64, np.uint8, np.uint64, 'i8', np.int32, float, bool, 'bogus']
)
def test_unsigned_range_agrees(dtype_out, pure):
    kwargs = {} if dtype_out is None else {'dtype_out': dtype_out}
    values = [
        2, (0, 1, 2), (0.0, 1.0, 2.0), [0, -1], [0, 1.5], [0, 255], [0, 256], [2**31], [2**63 - 1],
        [2**63], [2**64 - 1], [2**64], [2.0**63], np.array([0, 1, 2]), np.array([0, 300], 'u2'),
        np.array([2**63], 'u8'), np.array([1.0, np.nan]), DEFAULT_INT(3), [], 2**70,
    ]  # fmt: skip
    for value in values:
        for output in ({}, {'to_list': True}, {'to_tuple': True}):
            assert_identical(
                pyvista_validation.validate_arrayN_unsigned, pure.validate_arrayN_unsigned, value,
                **kwargs, **output,
            )  # fmt: skip


STRICT_SPECS = [
    True, {'strict': True}, {'strict': True, 'ascending': False}, {'strict': True, 'axis': 0},
    {'strict': True, 'axis': None}, {'strict': True, 'axis': -1},
]  # fmt: skip


@pytest.mark.parametrize('dtype', ['f8', 'f4', 'f2', 'i8', 'u1', '?', 'g', '>f8', '>i8'])
@pytest.mark.parametrize(
    'values', [[1, 2, 3, 4], [4, 3, 2, 1], [1, 2, 2, 3], [1, 3, 2, 4], [1], [], [0, 1]]
)
def test_sorted_then_unique_agrees(dtype, values, pure):
    array = np.array(values).astype(dtype)
    arrays = [
        array,
        array[::-1],
        array.reshape(1, -1),
        array.reshape(-1, 1),
        NdarraySubclass(array),
    ]
    if array.dtype.kind == 'f' and array.size > 1:
        nans = np.array([np.nan, np.nan], dtype=array.dtype)
        arrays += [np.concatenate([array, nans[:1]]), np.concatenate([array, nans])]
    for candidate in arrays:
        for must_be_sorted in STRICT_SPECS:
            assert_identical(
                pyvista_validation.validate_array, pure.validate_array, candidate,
                must_be_sorted=must_be_sorted, must_be_unique=True, must_be_real=False,
            )  # fmt: skip


FINITE_EXTRAS = [
    {}, {'must_be_integer': True}, {'must_be_sorted': True}, {'must_be_unique': True},
    {'must_be_sorted': {'ascending': False}}, {'must_be_nonnegative': True},
    {'must_be_in_range': [0, 100]}, {'to_list': True},
]  # fmt: skip


@pytest.mark.parametrize(
    'dtype_out', [int, np.int64, np.uint8, np.uint64, np.dtype('i8'), 'i4', np.int8]
)
@pytest.mark.parametrize('bad', [None, np.nan, np.inf, -np.inf, 0.5, -1.0, 300.0, 2.0**63])
def test_finite_check_with_integer_dtype_out_agrees(dtype_out, bad, pure):
    for dtype in ('f8', 'f4', 'f2', 'g', '>f8'):
        for size in (3, 5000):
            array = (np.arange(size) % 50 + 1).astype(dtype)
            if bad is not None:
                with np.errstate(all='ignore'):
                    array[size // 2] = bad
            for extra in FINITE_EXTRAS:
                if 'must_be_sorted' in extra and not array.dtype.isnative:
                    continue
                assert_identical(
                    pyvista_validation.validate_array, pure.validate_array, array,
                    must_be_finite=True, dtype_out=dtype_out, **extra,
                )  # fmt: skip


# One accepted call of every accelerated function.
ACCEPTED_CALLS = {
    'check_contains': ([1, 2], 1),
    'check_greater_than': ([1, 2], 0),
    'check_instance': (1, int),
    'check_iterable_items': ([1, 2], int),
    'check_length': ([1, 2],),
    'check_less_than': ([1, 2], 3),
    'check_ndim': ([1, 2], 1),
    'check_number': (1,),
    'check_range': ([1, 2], [0, 3]),
    'check_shape': ([1, 2], 2),
    'check_string': ('a',),
    'check_subdtype': (int, np.integer),
    'check_type': (1, int),
    'validate_array3': ([1, 2, 3],),
    'validate_arrayNx3': ([[1, 2, 3]],),
    'validate_axes': (np.eye(3),),
    'validate_dimensionality': (2,),
    'validate_number': (1,),
    'validate_rotation': (np.eye(3),),
    'validate_transform3x3': (np.eye(3),),
    'validate_transform4x4': (np.eye(4),),
}


class NoTruth:
    """An object without a truth value."""

    def __bool__(self):
        """Raise, as an array of several elements does."""
        msg = 'no truth value'
        raise ValueError(msg)


@pytest.mark.parametrize('name', ACCELERATED)
def test_wrong_arguments_agree(name, pure):
    fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
    args = ACCEPTED_CALLS.get(name, ([1, 2],))
    assert_same(fast, slow, *args)
    assert_same(fast, slow)
    assert_same(fast, slow, *args, *[None] * 9)
    assert_same(fast, slow, *args, unknown=1)
    # A keyword that is not interned
    assert_same(fast, slow, *args, **{''.join(reversed('eman')): 'x'})


def test_arguments_bind_to_their_own_parameter(pure):
    fast, slow = pyvista_validation, pure
    assert_same(fast.check_ndim, slow.check_ndim, [1, 2], 1, ndim=1)
    # A keyword that is not interned
    strict = ''.join(reversed('tcirts'))
    for array in ([2, 1], [1, 1], [1, 2]):
        for value in (True, False):
            assert_same(fast.check_sorted, slow.check_sorted, array, **{strict: value})


@pytest.mark.parametrize('name', ACCELERATED)
def test_options_without_a_truth_value_agree(name, pure):
    fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
    args = ACCEPTED_CALLS.get(name, ([1, 2],))
    parameters = inspect.signature(slow).parameters.values()
    options = [p.name for p in parameters if p.kind is p.KEYWORD_ONLY]
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        options += ['to_list', 'must_be_finite', 'broadcast', 'reshape_to']
    for option in options:
        assert_same(fast, slow, *args, **{option: NoTruth()})


@pytest.mark.parametrize('spec', [{'strict': NoTruth()}, {'ascending': NoTruth()}])
def test_sorted_options_without_a_truth_value_agree(spec, pure):
    for array in ([1, 2], np.arange(40)):
        assert_same(
            pyvista_validation.validate_array, pure.validate_array, array, must_be_sorted=spec
        )


@pytest.mark.parametrize('spec', ['ascending', ['strict'], {'by': 1}])
def test_sorted_options_that_are_not_keywords_raise(spec):
    for array in ([1, 2], np.arange(40)):
        with pytest.raises(TypeError):
            pyvista_validation.validate_array(array, must_be_sorted=spec)


def typed_bounds():
    """Return bounds of every numeric dtype, integers at the limits that tell dtypes apart."""
    bounds = [np.array(value, dtype) for dtype in 'efdg?F' for value in (0, 1, 100)]
    for dtype in 'bhilqBHILQ':
        info = np.iinfo(dtype)
        values = {0, 1, 100, 300, -1, info.min, info.max}
        bounds += [np.array(v, dtype) for v in sorted(values) if info.min <= v <= info.max]
    return bounds


@pytest.mark.parametrize('bound', typed_bounds(), ids=lambda b: f'{b.dtype.char}-{b}')
def test_bounds_of_any_dtype_agree(bound, pure):
    pair = np.sort(np.array([0, bound.item()], bound.dtype))
    # The low byte of 300 is 44, which 50 exceeds
    arrays = ([50], [0, 1, 50], np.array([0.5, 100.0]), np.array([0, 100], np.uint64), [-200, 400])
    for array in arrays:
        for strict in (True, False):
            for name in ('check_greater_than', 'check_less_than'):
                fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
                assert_same(fast, slow, array, bound, strict=strict)
                assert_same(fast, slow, array, bound[()], strict=strict)
            assert_same(
                pyvista_validation.check_range, pure.check_range, array, pair, strict_upper=strict
            )


@pytest.mark.parametrize(
    'rng',
    [
        [2**63 + 1, 2**63 + 5],
        [2**63 + 5, 2**63 + 1],
        np.array([2**63 + 1, 2**63 + 5], np.uint64),
        np.array([2**63 + 5, 1], np.uint64),
        np.array([1, 2**63 + 5], np.uint64),
        [-(10**30), 1],
        [0, 10**30],
        [[0], [1, 2]],
        [0, [1, 2]],
    ],
    ids=repr,
)
def test_ranges_of_huge_or_odd_bounds_agree(rng, pure):
    # Only an empty array passes whatever the bounds are, so it shows bounds in the wrong order
    for array in (np.array([2**63 + 3], np.uint64), np.array([1]), [0.5], np.array([], np.uint64)):
        assert_same(pyvista_validation.check_range, pure.check_range, array, rng)


@pytest.mark.parametrize('value', [-(10**30), 10**30, [[0], [1, 2]], [1, 2], 2**64 - 1])
def test_huge_or_odd_single_bounds_agree(value, pure):
    for name in ('check_greater_than', 'check_less_than'):
        fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
        for array in ([1, 2], np.array([1, 2**64 - 2], np.uint64), np.array([-(2**63)])):
            for strict in (True, False):
                assert_same(fast, slow, array, value, strict=strict)


@pytest.mark.parametrize('dtype', [np.int8, np.int16, np.int32, np.uint8, np.uint32])
def test_bounds_at_the_limits_of_an_integer_dtype_agree(dtype, pure):
    info = np.iinfo(dtype)
    array = np.array([info.min, info.max], dtype)
    for bound in (info.min - 1, info.min, info.max, info.max + 1):
        for strict in (True, False):
            for name in ('check_greater_than', 'check_less_than'):
                fast, slow = getattr(pyvista_validation, name), getattr(pure, name)
                assert_same(fast, slow, array, bound, strict=strict)


def test_every_half_value_compares_exactly(pure):
    halves = np.arange(2**16, dtype=np.uint16).view(np.float16)
    halves = np.sort(halves[np.isfinite(halves)])

    def decline(*args, **kwargs):
        """Fail, since the fast path answers by itself."""
        pytest.fail('the fast path declined')

    check = pyvista_validation.check_range
    fast = _accelerate._wrap(decline, 'check_range', '($module, array, rng, /)', 'm')
    # Subnormals from the smallest to the largest, and the smallest normal number
    for bits in (0x0001, 0x0002, 0x0200, 0x0300, 0x03FF, 0x0400, 0x8001, 0x8300, 0x83FF):
        value = np.array([bits], np.uint16).view(np.float16)
        fast(value, [float(value[0]), float(value[0])])
        assert_same(check, pure.check_range, halves, [float(value[0]), np.inf])
        assert_same(check, pure.check_range, value.astype(float), np.repeat(value, 2))
    pyvista_validation.check_sorted(halves)


@pytest.mark.parametrize(
    'number',
    [10**30, -(10**30), 10**400, 2**53 + 1, np.inf, np.nan, [[1], [1, 2]], ['a'], [10**30]],
    ids=repr,
)
def test_sizes_no_array_has_agree(number, pure):
    fast, slow = pyvista_validation, pure
    array = np.zeros((2, 2))
    assert_same(fast.check_ndim, slow.check_ndim, array, number)
    for option in ('exact_length', 'min_length', 'max_length'):
        assert_same(fast.check_length, slow.check_length, array, **{option: number})


@pytest.mark.parametrize(
    'shape', [10**30, (10**30, 2), (-5, 2), -5, (2, 'a'), (1,) * 65, [(1,) * 65, (2, 2)]], ids=repr
)
def test_shapes_no_array_has_agree(shape, pure):
    fast, slow = pyvista_validation, pure
    array = np.zeros((2, 2))
    assert_same(fast.check_shape, slow.check_shape, array, shape)
    for option in ('must_have_shape', 'reshape_to', 'broadcast_to'):
        assert_same(fast.validate_array, slow.validate_array, array, **{option: shape})


@pytest.mark.parametrize(
    'array', [np.array([1, 'a'], object), [[1], [1, 2]], {1, 2}, np.array(None)], ids=repr
)
def test_input_that_is_not_numeric_agrees(array, pure):
    for name in ACCELERATED:
        args = (array, *ACCEPTED_CALLS.get(name, (None,))[1:])
        assert_same(getattr(pyvista_validation, name), getattr(pure, name), *args)
    assert_same(pyvista_validation.check_integer, pure.check_integer, array, strict=True, name='x')


class BadIterable:
    """An iterable that raises when it is iterated or while it is."""

    def __init__(self, at):
        """Store how many items to give before raising, or None to raise at once."""
        self.at = at

    def __iter__(self):
        """Return the iterator, or raise."""
        if self.at is None:
            msg = 'no iterator'
            raise RuntimeError(msg)
        return self.items()

    def items(self):
        """Yield the items and raise."""
        yield from range(self.at)
        msg = 'no more items'
        raise RuntimeError(msg)


class BadList(list):
    """A list whose items cannot be read."""

    def __getitem__(self, index):
        """Raise for any index."""
        raise RuntimeError(index)

    __iter__ = __getitem__


class BadSet(set):
    """A set that raises after its first item."""

    def __iter__(self):
        """Yield an item and raise."""
        yield 1
        msg = 'no more items'
        raise RuntimeError(msg)


class OddClassInfo:
    """A class info that is neither a type, a tuple nor a union."""

    def __init__(self, members):
        """Store the members a union would have."""
        self.__args__ = members

    def __instancecheck__(self, instance):
        """Accept everything."""
        return True


def test_objects_that_misbehave_agree(pure):
    fast, slow = pyvista_validation, pure
    for items in (BadIterable(None), BadIterable(0), BadIterable(2), BadList([1]), BadSet([1])):
        assert_same(fast.check_iterable_items, slow.check_iterable_items, items, int)
        assert_same(fast.check_contains, slow.check_contains, items, 1)
    for classinfo in (OddClassInfo([int]), OddClassInfo(None), 1, (int, 1)):
        for allow in (True, False):
            assert_same(
                fast.check_instance, slow.check_instance, 1, classinfo, allow_subclass=allow
            )


class BadClass:
    """An object whose class cannot be read."""

    @property
    def __class__(self):
        """Raise instead of returning the class."""
        msg = 'no class'
        raise RuntimeError(msg)


class FakeMatrix:
    """A VTK matrix or SciPy rotation returning or raising what it is given."""

    def __init__(self, result):
        """Store the result."""
        self.result = result

    def GetData(self):  # noqa: N802
        """Return the result, or raise it."""
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    as_matrix = GetData

    def GetElement(self, row, column):  # noqa: N802
        """Return an element of a matrix counting from zero."""
        return 3.0 * row + column


@pytest.mark.parametrize(
    'result', [RuntimeError('no data'), list(range(9)), (1.0, 2.0), ('a',) * 9], ids=repr
)
@pytest.mark.parametrize('name', ['vtkMatrix3x3', 'Rotation'])
def test_matrix_objects_that_misbehave_agree(name, result, pure, monkeypatch):
    for other in ('vtkMatrix3x3', 'vtkMatrix4x4', 'vtkTransform', 'Rotation'):
        monkeypatch.setitem(vars(_lazy_import), other, type(other, (), {}))
    monkeypatch.setitem(vars(_lazy_import), name, FakeMatrix)
    for function in ('validate_transform3x3', 'validate_transform4x4', 'validate_rotation'):
        fast, slow = getattr(pyvista_validation, function), getattr(pure, function)
        assert_same(fast, slow, FakeMatrix(result))


def test_object_whose_class_cannot_be_read_agrees(pure):
    for name in ('validate_transform3x3', 'validate_transform4x4'):
        assert_same(getattr(pyvista_validation, name), getattr(pure, name), BadClass())


def test_arrays_too_large_to_copy_agree(pure):
    fast, slow = pyvista_validation, pure
    # Views of one element, whose copy no memory can hold
    huge = np.broadcast_to(0.0, (2**58,))
    assert_same(fast.validate_array, slow.validate_array, huge, copy=True)
    assert_same(fast.check_ndim, slow.check_ndim, [1, 2], np.broadcast_to(np.int8(1), (2**58,)))
    assert_same(fast.check_sorted, slow.check_sorted, huge)
    assert_same(fast.check_unique, slow.check_unique, huge)
    columns = np.broadcast_to(np.arange(2.0)[:, None], (2, 2**57))
    assert_same(fast.check_sorted, slow.check_sorted, columns, axis=None)
    for shape in ((2**40, 2**40), (2**62,)):
        assert_same(fast.validate_array, slow.validate_array, np.zeros(1), broadcast_to=shape)


class BadSubclassCheck(type):
    """A metaclass whose subclass check raises."""

    def __subclasscheck__(cls, subclass):
        """Raise for any class."""
        raise RuntimeError(subclass)


def test_dtype_whose_subclass_check_raises_agrees(pure):
    class Scalar(np.float64, metaclass=BadSubclassCheck):
        """A NumPy scalar type that cannot be compared."""

    assert_same(pyvista_validation.check_subdtype, pure.check_subdtype, np.float64, Scalar)


def documented(doc):
    """Return an object whose docstring is the one given, or raises it."""

    def read(self):
        """Return the docstring, or raise it."""
        if isinstance(doc, Exception):
            raise doc
        return doc

    return type('Documented', (), {'__doc__': property(read)})()


def test_wrap_rejects_what_it_cannot_wrap():
    wrap = _accelerate._wrap
    with pytest.raises(TypeError, match='takes 4 positional arguments'):
        wrap(len)
    for args in ((1, '()', 'm'), ('check_real', 1, 'm'), ('check_real', '()', 1)):
        with pytest.raises(TypeError, match='expects strings'):
            wrap(len, *args)
    assert wrap(len, 'no_fast_path', '()', 'm') is len
    with pytest.raises(TypeError):
        wrap(documented(1), 'check_real', '()', 'm')
    with pytest.raises(RuntimeError, match='no docstring'):
        wrap(documented(RuntimeError('no docstring')), 'check_real', '()', 'm')


def test_wrapped_function_is_released_with_its_builtin():
    def function(array, /, *, name='Array'):
        """Accept anything."""
        return array

    released = weakref.ref(function)
    builtin = _accelerate._wrap(function, 'check_real', '($module, array, /)', 'm')
    assert builtin([1]) == [1]
    del function, builtin
    gc.collect()
    assert released() is None


class FlippedArray(np.ndarray):
    """A subclass that turns a 2x3 array made from it into a 3x2 one."""

    def __array_finalize__(self, obj):
        """Change the shape, which NumPy deprecates."""
        if self.shape == (2, 3):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                self.shape = (3, 2)


def test_subclass_that_changes_the_shape_it_is_given_agrees(pure):
    fast, slow = pyvista_validation.validate_array, pure.validate_array
    assert_same(fast, slow, np.zeros(6).view(FlippedArray), reshape_to=(2, 3))
    assert_same(fast, slow, np.zeros(1).view(FlippedArray), broadcast_to=(2, 3))


def test_subclass_is_read_before_masked_arrays_are_imported():
    code = (
        'import sys, numpy as np, pyvista_validation as v\n'
        'before = "numpy.ma" in sys.modules\n'
        'array = np.zeros(2).view(type("Sub", (np.ndarray,), {}))\n'
        'assert v.check_finite(array) is array\n'
        'assert ("numpy.ma" in sys.modules) == before\n'
    )
    subprocess.run([sys.executable, '-c', code], check=True)
