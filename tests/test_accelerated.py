"""The C fast paths present exactly like the Python functions they stand in for."""

from __future__ import annotations

import importlib.util
import inspect
import itertools
import math
import numbers
import random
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
