"""The C fast paths present exactly like the Python functions they stand in for."""

from __future__ import annotations

import importlib.util
import inspect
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

import numpy as np
import pytest

import pyvista_validation
from pyvista_validation import _accelerate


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
