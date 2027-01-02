"""Tests for the input validation functions."""

from __future__ import annotations

import contextlib
from fractions import Fraction
import gc
import importlib.util
import itertools
import math
import os
import re
import struct
import subprocess
import sys
import types
import typing
from typing import NamedTuple
from typing import Optional
from typing import Union
from typing import get_args
import warnings
import weakref

import numpy as np
import pytest

from pyvista_validation import _lazy_import
from pyvista_validation import check_contains
from pyvista_validation import check_finite
from pyvista_validation import check_greater_than
from pyvista_validation import check_instance
from pyvista_validation import check_integer
from pyvista_validation import check_iterable
from pyvista_validation import check_iterable_items
from pyvista_validation import check_length
from pyvista_validation import check_less_than
from pyvista_validation import check_ndim
from pyvista_validation import check_nonnegative
from pyvista_validation import check_number
from pyvista_validation import check_range
from pyvista_validation import check_real
from pyvista_validation import check_sequence
from pyvista_validation import check_shape
from pyvista_validation import check_sorted
from pyvista_validation import check_string
from pyvista_validation import check_subdtype
from pyvista_validation import check_type
from pyvista_validation import check_unique
from pyvista_validation import validate_array
from pyvista_validation import validate_array3
from pyvista_validation import validate_arrayN
from pyvista_validation import validate_arrayN_unsigned
from pyvista_validation import validate_arrayNx3
from pyvista_validation import validate_axes
from pyvista_validation import validate_data_range
from pyvista_validation import validate_dimensionality
from pyvista_validation import validate_number
from pyvista_validation import validate_rotation
from pyvista_validation import validate_transform3x3
from pyvista_validation import validate_transform4x4
from pyvista_validation._cast_array import _cast_to_list
from pyvista_validation._cast_array import _cast_to_numpy
from pyvista_validation._cast_array import _cast_to_tuple
from pyvista_validation._messages import _bound_text
from pyvista_validation._messages import _got_first
from pyvista_validation._messages import _one_of
from pyvista_validation._messages import _shape_text
from pyvista_validation.check import _MIN_SIZE_TO_TEST_ORDER
from pyvista_validation.check import _is_floating
from pyvista_validation.check import _is_integer
from pyvista_validation.check import _is_ndim
from pyvista_validation.check import _is_real
from pyvista_validation.check import _validate_shape_value
from pyvista_validation.validate import _SAME_VALUE
from pyvista_validation.validate import _array_from_vtkmatrix
from pyvista_validation.validate import _set_default_kwarg_mandatory
from pyvista_validation.validate import _shape_option_error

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

needs_vtk = pytest.mark.skipif(not HAS_VTK, reason='VTK is not installed.')
needs_scipy = pytest.mark.skipif(not HAS_SCIPY, reason='SciPy is not installed.')

NUMPY_VERSION_INFO = tuple(int(part) for part in np.__version__.split('.')[:2])


class NdarraySubclass(np.ndarray):
    """Minimal ndarray subclass, standing in for PyVista's pyvista_ndarray."""

    def __new__(cls, array):
        """Create the subclass from any array-like input."""
        return np.asarray(array).view(cls)


def vtkmatrix_from_array(array):
    """Convert a 3x3 or 4x4 array into the matching VTK matrix."""
    array = np.asarray(array)
    matrix = vtkMatrix3x3() if array.shape == (3, 3) else vtkMatrix4x4()
    for i, j in itertools.product(range(array.shape[0]), range(array.shape[1])):
        matrix.SetElement(i, j, array[i, j])
    return matrix


@pytest.mark.parametrize(
    'transform_like',
    [
        lambda: np.eye(3),
        lambda: np.eye(4),
        lambda: np.eye(3).tolist(),
        lambda: np.eye(4).tolist(),
        pytest.param(lambda: vtkmatrix_from_array(np.eye(3)), marks=needs_vtk),
        pytest.param(lambda: vtkmatrix_from_array(np.eye(4)), marks=needs_vtk),
        pytest.param(vtkTransform if HAS_VTK else None, marks=needs_vtk),
    ],
    ids=['array3x3', 'array4x4', 'list3x3', 'list4x4', 'vtk3x3', 'vtk4x4', 'vtktransform'],
)
def test_validate_transform4x4(transform_like):
    result = validate_transform4x4(transform_like())
    assert type(result) is np.ndarray
    assert np.array_equal(result, np.eye(4))


def test_validate_transform4x4_raises():
    with pytest.raises(ValueError, match=re.escape('must have shape (3, 3) or (4, 4).')):
        validate_transform4x4(np.array([1, 2, 3]))
    with pytest.raises(TypeError, match='Input transform must be one of'):
        validate_transform4x4('abc')


@pytest.mark.parametrize(
    'transform_like',
    [
        lambda: np.eye(3),
        lambda: np.eye(3).tolist(),
        pytest.param(lambda: vtkmatrix_from_array(np.eye(3)), marks=needs_vtk),
        pytest.param(lambda: Rotation.from_matrix(np.eye(3)), marks=needs_scipy),
    ],
    ids=['numpy', 'list', 'vtk', 'scipy'],
)
def test_validate_transform3x3(transform_like):
    result = validate_transform3x3(transform_like())
    assert type(result) is np.ndarray
    assert np.array_equal(result, np.eye(3))


def test_validate_transform3x3_raises():
    match = 'Transform must have shape (3, 3). Got shape (3,) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_transform3x3(np.array([1, 2, 3]))
    match = (
        'Input transform must be one of:'
        '\n\tvtkMatrix3x3'
        '\n\t3x3 np.ndarray'
        '\n\tscipy.spatial.transform.Rotation'
        "\nGot 'abc' with type <class 'str'> instead."
    )
    with pytest.raises(TypeError, match=match):
        validate_transform3x3('abc')


def test_check_subdtype():
    check_subdtype(int, np.integer)
    check_subdtype(np.dtype(int), np.integer)
    check_subdtype(np.array([1, 2, 3]), np.integer)
    check_subdtype(np.array([1.0, 2, 3]), float)
    check_subdtype(np.array([1.0, 2, 3], dtype='uint8'), 'uint8')
    check_subdtype(np.array([1.0, 2, 3]), ('uint8', float))
    match = (
        "Input must have a dtype that is a subtype of <class 'float'>. Got dtype int32 instead."
    )
    with pytest.raises(TypeError, match=match):
        check_subdtype(np.array([1, 2, 3]).astype('int32'), float)
    match = (
        "Input must have a dtype that is a subtype of <class 'numpy.integer'> or "
        "<class 'numpy.floating'>. Got dtype complex128 instead."
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        check_subdtype(np.array([1 + 1j, 2, 3]), (np.integer, np.floating))


def test_validate_number():
    validate_number([2.0])
    num = validate_number(1)
    assert num == 1
    assert isinstance(num, int)

    num = validate_number(2.0, to_list=False, must_have_shape=(), reshape=False)
    assert num == 2.0
    assert type(num) is np.ndarray
    assert num.dtype.type is np.float64

    match = (
        "Parameter 'must_have_shape' cannot be set for function `validate_number`.\n"
        'Its value is automatically set to `()`.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_number(1, must_have_shape=2, reshape=False)


def test_validate_data_range():
    rng = validate_data_range([0, 1])
    assert rng == (0, 1)

    rng = validate_data_range((0, 2.5), to_list=True)
    assert rng == [0.0, 2.5]

    rng = validate_data_range((-10, -10), to_tuple=False, must_have_shape=2)
    assert type(rng) is np.ndarray

    match = 'Data Range with 2 elements must be sorted in ascending order. Got:\n    array([1, 0])'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_data_range((1, 0))

    match = (
        "Parameter 'must_have_shape' cannot be set for function `validate_data_range`.\n"
        'Its value is automatically set to `2`.'
    )
    with pytest.raises(ValueError, match=match):
        validate_data_range((0, 1), must_have_shape=3)


def test_set_default_kwarg_mandatory():
    default_value = 1
    default_key = 'k'

    # Test parameter unset
    kwargs = {}
    _set_default_kwarg_mandatory(kwargs, default_key, default_value)
    assert kwargs[default_key] == default_value

    # Test parameter already set to default
    kwargs = {}
    kwargs[default_key] = default_value
    _set_default_kwarg_mandatory(kwargs, default_key, default_value)
    assert kwargs[default_key] == default_value

    # Test parameter set to non-default
    kwargs = {}
    kwargs[default_key] = default_value * 2
    match = (
        "Parameter 'k' cannot be set for function `test_set_default_kwarg_mandatory`.\n"
        'Its value is automatically set to `1`.'
    )
    with pytest.raises(ValueError, match=match):
        _set_default_kwarg_mandatory(kwargs, default_key, default_value)


def test_check_shape():
    check_shape(0, ())
    check_shape(0, [(), 2])
    check_shape((1, 2, 3), [(), 3])
    check_shape((1, 2, 3), [-1])
    check_shape((1, 2, 3), -1)

    match = 'Input must have shape (0,). Got shape (3,) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check_shape((1, 2, 3), 0, name='Input')

    match = 'Array must have shape () or (4, 5). Got shape (3,) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check_shape((1, 2, 3), [(), (4, 5)])


def test_check_ndim():
    check_ndim(0, 0)
    check_ndim(np.array(0), 0)
    check_ndim((1, 2, 3), range(2))
    check_ndim([[1, 2, 3]], (0, 2))

    match = 'Input must have 0 dimensions. Got 1 instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check_ndim((1, 2, 3), 0, name='Input')

    match = 'Array must have 4 or 5 dimensions. Got 1 instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check_ndim((1, 2, 3), [4, 5])


def test_validate_shape_value():
    match = '`None` is not a valid shape. Use `()` instead.'
    with pytest.raises(TypeError, match=re.escape(match)):
        _validate_shape_value(None)
    shape = _validate_shape_value(())
    assert shape == ()
    shape = _validate_shape_value(1)
    assert shape == (1,)
    shape = _validate_shape_value(-1)
    assert shape == (-1,)
    shape = _validate_shape_value((1, 2, 3))
    assert shape == (
        1,
        2,
        3,
    )
    shape = _validate_shape_value((-1, 2, -1))
    assert shape == (-1, 2, -1)

    match = 'Shape must be an integer or a tuple of integers. Got 1.0 instead.'
    with pytest.raises(TypeError, match=re.escape(match)):
        _validate_shape_value(1.0)

    match = 'Shape values must all be greater than or equal to -1.'
    with pytest.raises(ValueError, match=match):
        _validate_shape_value(-2)

    match = 'Shape must be an integer or a tuple of integers. Got '
    with pytest.raises(TypeError, match=match):
        _validate_shape_value(((1, 2), (3, 4)))


@pytest.mark.parametrize('reshape', [True, False])
def test_validate_arrayNx3(reshape):  # noqa: N802
    arr = validate_arrayNx3((1, 2, 3))
    assert arr.shape == (1, 3)
    assert np.array_equal(arr, [[1, 2, 3]])

    if not reshape:
        match = 'Array must have shape (N, 3). Got shape (3,) instead.'
        with pytest.raises(ValueError, match=re.escape(match)):
            validate_arrayNx3((1, 2, 3), reshape=False)

    arr = validate_arrayNx3([(1, 2, 3), (4, 5, 6)], reshape=reshape)
    assert arr.shape == (2, 3)

    match = (
        "Parameter 'must_have_shape' cannot be set for function `validate_arrayNx3`.\n"
        'Its value is automatically set to `[3, (-1, 3)]`.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_arrayNx3((1, 2, 3), must_have_shape=1)
    match = 'Array must have shape (3,) or (N, 3). Got shape () instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_arrayNx3(0)
    with pytest.raises(ValueError, match='_input'):
        validate_arrayNx3([1, 2, 3, 4], name='_input')


@pytest.mark.parametrize('reshape', [True, False])
def test_validate_arrayN(reshape):  # noqa: N802
    # test 0D input is reshaped to 1D by default
    arr = validate_arrayN(0)
    assert arr.shape == (1,)
    assert np.array_equal(arr, [0])

    # test 2D input is reshaped to 1D by default
    arr = validate_arrayN([[1, 2, 3]])
    assert arr.shape == (3,)
    assert np.array_equal(arr, [1, 2, 3])

    if not reshape:
        match = 'Array must have shape (N,). Got shape () instead.'
        with pytest.raises(ValueError, match=re.escape(match)):
            validate_arrayN(0, reshape=False)

        match = 'Array must have shape (N,). Got shape (1, 3) instead.'
        with pytest.raises(ValueError, match=re.escape(match)):
            validate_arrayN([[1, 2, 3]], reshape=False)

    arr = validate_arrayN((1, 2, 3, 4, 5, 6), reshape=reshape)
    assert arr.shape == (6,)

    match = (
        "Parameter 'must_have_shape' cannot be set for function `validate_arrayN`.\n"
        'Its value is automatically set to `[(), -1, (1, -1)]`.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_arrayN((1, 2, 3), must_have_shape=1)

    match = 'Array must have shape (), (N,) or (1, N). Got shape (2, 2) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_arrayN(((1, 2), (3, 4)))
    with pytest.raises(ValueError, match='_input'):
        validate_arrayN(((1, 2), (3, 4)), name='_input')


def test_validate_arrayN_unsigned():  # noqa: N802
    # test 0D input is reshaped to 1D by default
    arr = validate_arrayN_unsigned(0.0)
    assert arr.shape == (1,)
    assert np.array_equal(arr, [0])
    assert arr.dtype.type is np.int32 or arr.dtype.type is np.int64

    arr = validate_arrayN_unsigned(0.0, dtype_out='uint8')
    assert arr.dtype.type is np.uint8

    with pytest.raises(ValueError, match=re.escape('must have shape (N,).')):
        validate_arrayN_unsigned(0.0, reshape=False)

    match = '_input values must all be greater than or equal to 0.'
    with pytest.raises(ValueError, match=match):
        validate_arrayN_unsigned([-1, 1], name='_input')


@pytest.mark.parametrize('reshape', [True, False])
def test_validate_array3(reshape):
    # test 0D input is reshaped to len-3 1D vector with broadcasting enabled
    arr = validate_array3(0, broadcast=True)
    assert arr.shape == (3,)
    assert np.array_equal(arr, [0, 0, 0])

    # test 2D input is reshaped to 1D by default
    arr = validate_array3([[1, 2, 3]])
    assert arr.shape == (3,)
    assert np.array_equal(arr, [1, 2, 3])

    arr = validate_array3([[1], [2], [3]])
    assert arr.shape == (3,)
    assert np.array_equal(arr, [1, 2, 3])

    if not reshape:
        # test check fails with 2D input and no reshape
        match = 'Array must have shape (3,). Got shape (1, 3) instead.'
        with pytest.raises(ValueError, match=re.escape(match)):
            validate_array3([[1, 2, 3]], reshape=reshape)

        # test correct shape with broadcast and no reshape
        match = 'must have shape (3,), () or (1,).'
        with pytest.raises(ValueError, match=re.escape(match)):
            validate_array3((1, 2, 3, 4, 5, 6), reshape=reshape, broadcast=True)
    else:
        # test error match shows correct shape with broadcast and with reshape
        match = 'must have shape (3,), (1, 3), (3, 1), () or (1,)'
        with pytest.raises(ValueError, match=re.escape(match)):
            validate_array3((1, 2, 3, 4, 5, 6), reshape=reshape, broadcast=True)

    # test shape cannot be overridden
    match = (
        "Parameter 'must_have_shape' cannot be set for function `validate_array3`.\n"
        'Its value is automatically set to `[(3,), (1, 3), (3, 1)]`.'
    )
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_array3((1, 2, 3), must_have_shape=3)


def test_check_range_accepts_values_within_the_range():
    check_range((1, 2, 3), [1, 3])


def test_check_range_accepts_a_degenerate_range():
    check_range([2, 2], [2, 2])


def test_check_range_rejects_values_above_the_upper_bound():
    with pytest.raises(
        ValueError, match=re.escape('Array values must all be less than or equal to 2.')
    ):
        check_range((1, 2, 3), [1, 2])


def test_check_range_rejects_values_below_the_lower_bound():
    with pytest.raises(
        ValueError, match=re.escape('Input values must all be greater than or equal to 2.')
    ):
        check_range((1, 2, 3), [2, 3], name='Input')


def test_check_range_strict_upper_excludes_the_bound():
    with pytest.raises(ValueError, match=re.escape('Array values must all be less than 3.')):
        check_range((1, 2, 3), [1, 3], strict_upper=True)


def test_check_range_strict_lower_excludes_the_bound():
    with pytest.raises(ValueError, match=re.escape('Array values must all be greater than 1.')):
        check_range((1, 2, 3), [1, 3], strict_lower=True)


@pytest.mark.parametrize('array', [(1,), [1], np.ndarray((1,))])
def test_check_length_accepts_a_length_one_container(array):
    check_length(array)


def test_check_length_accepts_every_constraint_at_once():
    check_length((1,), exact_length=1, min_length=1, max_length=1, must_be_1d=True)


def test_check_length_accepts_any_of_several_exact_lengths():
    check_length((1,), exact_length=[1, 2])
    check_length((1,), exact_length=(np.int64(1), 2))
    check_length((1,), exact_length=np.array([1, 2]))
    check_length((1,), exact_length=range(3))


def test_check_length_rejects_a_non_integer_exact_length():
    match = 'exact_length must be an integer or a sequence of integers'
    with pytest.raises(TypeError, match=match):
        check_length((1,), exact_length=(1, 2.4), name='_input')


def test_check_length_rejects_a_wrong_exact_length():
    match = '_input must have a length equal to 1. Got length 2 instead.'
    with pytest.raises(ValueError, match=match):
        check_length((1, 2), exact_length=1, name='_input')


def test_check_length_rejects_when_no_exact_length_matches():
    match = '_input must have a length equal to 3 or 4. Got length 2 instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check_length((1, 2), exact_length=[3, 4], name='_input')


def test_check_length_rejects_a_too_long_container():
    match = '_input must have a maximum length of 1. Got length 2 instead.'
    with pytest.raises(ValueError, match=match):
        check_length((1, 2), max_length=1, name='_input')


def test_check_length_rejects_a_too_short_container():
    match = '_input must have a minimum length of 2. Got length 1 instead.'
    with pytest.raises(ValueError, match=match):
        check_length((1,), min_length=2, name='_input')


def test_check_length_rejects_a_min_above_the_max():
    match = 'min_length=4 and max_length=2 cannot both be met.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check_length((1, 2, 3), min_length=4, max_length=2)


def test_check_length_rejects_a_multidimensional_array_when_1d_required():
    with pytest.raises(ValueError, match=re.escape('must have shape (N,).')):
        check_length(((1, 2), (3, 4)), must_be_1d=True)


class Constraint(NamedTuple):
    """A validate_array constraint, with an array that satisfies it and one that does not."""

    kwargs: dict
    valid: object
    invalid: object
    error_type: type
    error_match: str


CONSTRAINTS = (
    Constraint(
        {'must_be_finite': True, 'must_be_real': False},
        0,
        np.inf,
        ValueError,
        'must have finite values',
    ),
    Constraint({'must_be_real': True}, 0, 1 + 1j, TypeError, 'must have real numbers'),
    Constraint({'must_be_integer': True}, 0.0, 0.1, ValueError, 'must have integer-like values'),
    Constraint({'must_be_sorted': True}, [0, 1], [1, 0], ValueError, 'must be sorted'),
    Constraint(
        {'must_be_sorted': {'ascending': True, 'strict': False, 'axis': -1}},
        [0, 1],
        [1, 0],
        ValueError,
        'must be sorted',
    ),
)
CONSTRAINT_IDS = ('finite', 'real', 'integer', 'sorted', 'sorted-kwargs')

REPRESENTATIONS = ('tuple', 'list', 'ndarray', 'subclass')


def as_representation(array, representation, *, stacked=False):
    """Return ``array`` as the named container type, optionally stacked to 2D."""
    array = np.array(array)
    if stacked:
        array = np.stack((array, array), axis=0)
        array = np.stack((array, array), axis=1)
    if representation == 'tuple':
        return _cast_to_tuple(array)
    if representation == 'list':
        return array.tolist()
    if representation == 'ndarray':
        return array
    return NdarraySubclass(array)


@pytest.fixture(params=REPRESENTATIONS)
def representation(request):
    """Each container type validate_array accepts as input."""
    return request.param


@pytest.fixture(params=[False, True], ids=['scalar-or-1d', 'stacked'])
def stacked(request):
    """Whether the input is stacked into extra dimensions."""
    return request.param


def constraint_kwargs(array, constraint):
    """Return the constraint's kwargs plus every shape/length constraint ``array`` satisfies."""
    as_array = np.array(array)
    shape = as_array.shape
    return dict(
        **constraint.kwargs,
        must_have_dtype=np.number,
        must_have_length=range(as_array.size + 1),
        must_have_min_length=1,
        must_have_max_length=as_array.size,
        must_have_shape=shape,
        must_have_ndim=len(shape),
        reshape_to=shape,
        broadcast_to=shape,
        must_be_in_range=(np.min(as_array), np.max(as_array)),
        must_be_nonnegative=bool(np.all(as_array > 0)),
    )


@pytest.mark.parametrize('constraint', CONSTRAINTS, ids=CONSTRAINT_IDS)
def test_validate_array_accepts_valid(constraint, representation, stacked):
    array = as_representation(constraint.valid, representation, stacked=stacked)
    assert np.array_equal(validate_array(array, **constraint_kwargs(array, constraint)), array)


@pytest.mark.parametrize('constraint', CONSTRAINTS, ids=CONSTRAINT_IDS)
def test_validate_array_rejects_invalid(constraint, representation, stacked):
    valid = as_representation(constraint.valid, representation, stacked=stacked)
    invalid = as_representation(constraint.invalid, representation, stacked=stacked)
    with pytest.raises(constraint.error_type, match=constraint.error_match):
        validate_array(invalid, **constraint_kwargs(valid, constraint))


@pytest.mark.parametrize('name', ['_array', '_input'])
@pytest.mark.parametrize('constraint', CONSTRAINTS, ids=CONSTRAINT_IDS)
def test_validate_array_error_reports_name(constraint, name):
    kwargs = constraint_kwargs(constraint.valid, constraint)
    with pytest.raises(constraint.error_type, match=name):
        validate_array(constraint.invalid, name=name, **kwargs)


@pytest.mark.parametrize('dtype_out', [np.float32, np.float64])
def test_validate_array_casts_to_dtype_out(representation, dtype_out):
    array = as_representation([0, 1], representation)
    assert validate_array(array, dtype_out=dtype_out).dtype.type is dtype_out


def test_validate_array_to_list(representation):
    array = as_representation([0, 1], representation)
    out = validate_array(array, to_list=True)
    assert isinstance(out, list)
    assert out == [0, 1]


def test_validate_array_to_tuple(representation):
    array = as_representation([0, 1], representation)
    out = validate_array(array, to_tuple=True)
    assert type(out) is tuple
    assert out == (0, 1)


def test_validate_array_to_tuple_wins_over_to_list():
    assert type(validate_array([0, 1], to_tuple=True, to_list=True)) is tuple


@pytest.mark.parametrize(('to_list', 'to_tuple'), [(True, False), (False, True), (True, True)])
def test_validate_array_scalar_converts_to_scalar(to_list, to_tuple):
    out = validate_array(1.0, to_list=to_list, to_tuple=to_tuple)
    assert isinstance(out, (float, int))
    assert out == 1.0


def test_validate_array_scalar_stays_an_array_without_conversion():
    assert isinstance(validate_array(1.0), np.ndarray)


def test_validate_array_copy_returns_a_new_array():
    array = np.array([0.0, 1.0])
    assert validate_array(array, copy=True) is not array


def test_validate_array_no_copy_reuses_the_input():
    array = np.array([0.0, 1.0])
    assert validate_array(array, copy=False, as_any=True, dtype_out=array.dtype) is array


def test_validate_array_no_copy_still_copies_to_change_dtype():
    array = np.array([0.0, 1.0])
    assert validate_array(array, copy=False, as_any=True, dtype_out=np.float32) is not array


@pytest.mark.parametrize(
    ('representation', 'expected_type'),
    [('ndarray', np.ndarray), ('subclass', NdarraySubclass)],
)
def test_validate_array_as_any_preserves_the_input_type(representation, expected_type):
    array = as_representation([0, 1], representation)
    assert type(validate_array(array, as_any=True)) is expected_type


def test_validate_array_without_as_any_returns_a_base_ndarray_view():
    array = as_representation([0, 1], 'subclass')
    out = validate_array(array, as_any=False)
    assert type(out) is np.ndarray
    assert np.shares_memory(out, array)


@pytest.mark.parametrize('array', [(True,), 'abc'])
def test_validate_array_non_numeric(array):
    match = 'Array must have real numbers.'
    with pytest.raises(TypeError, match=match):
        assert validate_array(array)
    assert validate_array(array, must_be_real=False)


def test_validate_array_text():
    array = validate_array(['b', 'a'], must_be_real=False)
    assert array.dtype.type is np.str_
    assert validate_array(['a', 'b'], must_be_real=False, to_list=True) == ['a', 'b']
    kwargs = {'must_be_real': False, 'must_be_sorted': True, 'must_have_shape': 2}
    assert validate_array(['a', 'b'], to_tuple=True, **kwargs) == ('a', 'b')
    with pytest.raises(ValueError, match='must be sorted'):
        validate_array(['b', 'a'], **kwargs)
    # The value checks are for numbers
    with pytest.raises(TypeError):
        validate_array(['a'], must_be_real=False, must_be_nonnegative=True)


def test_validate_families_accept_text():
    assert validate_data_range(['a', 'b'], must_be_real=False) == ('a', 'b')
    assert validate_arrayN(['a', 'b'], must_be_real=False, to_list=True) == ['a', 'b']
    assert validate_array3(['a', 'b', 'c'], must_be_real=False, to_tuple=True) == ('a', 'b', 'c')
    array = validate_arrayNx3([['a', 'b', 'c']], must_be_real=False, to_list=True)
    assert array == [['a', 'b', 'c']]
    with pytest.raises(TypeError, match='must have real numbers'):
        validate_arrayN(['a', 'b'])


def test_check_functions_accept_text():
    text = np.array(['a', 'b'])
    assert check_shape(text, 2) is text
    assert check_ndim(text, 1) is text
    assert check_sorted(text) is text
    with pytest.raises(ValueError, match='must be sorted'):
        check_sorted(['b', 'a'])
    with pytest.raises(TypeError, match='must have real numbers'):
        check_real(text)


def test_check_instance_accepts_a_matching_instance():
    check_instance(0, int)
    check_instance(0.0, (int, float))


def test_check_instance_accepts_a_subclass():
    check_instance(True, int)  # bool subclasses int


def test_check_instance_rejects_a_non_instance():
    with pytest.raises(TypeError, match='Object must be an instance of'):
        check_instance('0', int)


@pytest.mark.parametrize('name', ['_input', '_object'])
def test_check_instance_non_instance_error_reports_the_name(name):
    with pytest.raises(TypeError, match=f'{name} must be an instance of'):
        check_instance('0', int, name=name)


def test_check_instance_rejects_a_list_of_types():
    # classinfo must be a type or tuple of types, never a list.
    with pytest.raises(TypeError):
        check_instance(0, [int, float])


def test_check_instance_rejects_a_non_string_name():
    match = "Name must be a string. Got <class 'int'> instead."
    with pytest.raises(TypeError, match=match):
        check_instance(0, int, name=0)


def test_check_type_accepts_an_exact_type():
    check_type(0, int)
    check_type(0, int, name='abc')


def test_check_type_rejects_a_subclass():
    # check_type is check_instance without subclass tolerance.
    with pytest.raises(TypeError, match='must have type'):
        check_type(True, int)


def test_check_type_rejects_a_wrong_type():
    with pytest.raises(TypeError, match='Object must have type'):
        check_type('0', int)


@pytest.mark.parametrize('name', ['_input', '_object'])
def test_check_type_wrong_type_error_reports_the_name(name):
    with pytest.raises(TypeError, match=f'{name} must have type'):
        check_type('0', int, name=name)


@pytest.mark.parametrize('classinfo', [(int, float), int | float])
def test_check_type_accepts_any_of_several_types(classinfo):
    check_type(0, classinfo)
    check_type(0.0, classinfo)


@pytest.mark.parametrize('classinfo', [(int, float), int | float])
@pytest.mark.parametrize('name', ['_input', '_object'])
def test_check_type_rejects_when_no_type_matches(classinfo, name):
    with pytest.raises(TypeError, match=r'Object must have type .* or '):
        check_type('0', classinfo)
    with pytest.raises(TypeError, match=f'{name} must have type .* or '):
        check_type('0', classinfo, name=name)


def test_check_type_rejects_a_non_string_name():
    with pytest.raises(TypeError, match='Name must be a string'):
        check_type(0, int, name=1)


def test_check_string():
    check_string('abc')
    check_string('abc', name='123')
    match = "Value must be an instance of <class 'str'>. Got <class 'int'> instead."
    with pytest.raises(TypeError, match=match):
        check_string(0, name='Value')
    match = "Object must be an instance of <class 'str'>. Got <class 'int'> instead."
    with pytest.raises(TypeError, match=match):
        check_string(0)
    match = "Name must be a string. Got <class 'float'> instead."
    with pytest.raises(TypeError, match=match):
        check_string('abc', name=0.0)

    class StrSubclass(str):
        pass

    check_string(StrSubclass(), allow_subclass=True)
    with pytest.raises(TypeError, match=r"Object must have type <class 'str'>."):
        check_string(StrSubclass(), allow_subclass=False)


def test_check_less_than():
    check_less_than([0], 1)
    check_less_than(np.eye(3), 1, strict=False)
    match = 'Array values must all be less than 0.'
    with pytest.raises(ValueError, match=match):
        check_less_than(0, 0, strict=True)
    match = '_input values must all be less than or equal to 0.'
    with pytest.raises(ValueError, match=match):
        check_less_than(1, 0, strict=False, name='_input')


def test_check_greater_than():
    check_greater_than([1], 0)
    check_greater_than(np.eye(3), 0, strict=False)
    match = 'Array values must all be greater than 0.'
    with pytest.raises(ValueError, match=match):
        check_greater_than(0, 0, strict=True)
    match = '_input values must all be greater than or equal to 0.'
    with pytest.raises(ValueError, match=match):
        check_greater_than(-1, 0, strict=False, name='_input')


def test_check_real():
    check_real(1)
    check_real(-2.0)
    check_real(np.array(2.0, dtype='uint8'))
    match = 'Array must have real numbers.'
    with pytest.raises(TypeError, match=match):
        check_real(1 + 1j)
    with pytest.raises(TypeError, match=match):
        check_real(True)
    match = '_input must have real numbers.'
    with pytest.raises(TypeError, match=match):
        check_real(1 + 1j, name='_input')


def test_check_finite():
    check_finite(0)
    match = '_input must have finite values.'
    with pytest.raises(ValueError, match=match):
        check_finite(np.nan, name='_input')


def test_check_integer():
    check_integer(1)
    check_integer([2, 3.0])
    match = (
        "must have a dtype that is a subtype of <class 'numpy.integer'>. "
        'Got dtype float64 instead.'
    )
    with pytest.raises(TypeError, match=match):
        check_integer([2, 3.0], strict=True)
    match = '_input must have integer-like values.'
    with pytest.raises(ValueError, match=match):
        check_integer([2, 3.4], strict=False, name='_input')


def test_check_sequence():
    check_sequence((1,), name='abc')
    check_sequence(range(3))
    check_sequence('abc')
    with pytest.raises(TypeError, match='_input'):
        check_sequence(np.array(1), name='_input')


def test_check_iterable():
    check_iterable((1,), name='abc')
    check_iterable(range(3))
    check_iterable('abc')
    check_iterable(np.array(1))
    with pytest.raises(TypeError, match='_input'):
        check_iterable(1, name='_input')


def test_check_nonnegative():
    check_nonnegative(0)
    check_nonnegative(np.eye(3))
    match = 'Array values must all be greater than or equal to 0.'
    with pytest.raises(ValueError, match=match):
        check_nonnegative(-1)


SORTED_SHAPES = ((8,), (4, 6), (2, 3, 4))


def sorted_axes(shape):
    """Return ``None`` plus every in-bounds axis for ``shape``."""
    ndim = len(shape)
    return [None, *range(-ndim, ndim)]


SHAPE_AXIS = [
    pytest.param(shape, axis, id=f'{"x".join(map(str, shape))}-axis{axis}')
    for shape in SORTED_SHAPES
    for axis in sorted_axes(shape)
]


def sorted_arrays(shape, axis):
    """Return ascending, strict-ascending, descending and strict-descending arrays."""
    strict_ascending = np.arange(int(np.prod(shape))).reshape(shape)
    ascending = np.repeat(strict_ascending, 2, axis=axis)
    return (
        ascending,
        strict_ascending,
        np.flip(ascending, axis=axis),
        np.flip(strict_ascending, axis=axis),
    )


@pytest.mark.parametrize('strict', [True, False])
@pytest.mark.parametrize('ascending', [True, False])
def test_check_sorted_accepts_a_scalar(ascending, strict):
    check_sorted(0, ascending=ascending, strict=strict)


@pytest.mark.parametrize(
    ('shape', 'axis'), [((8,), 1), ((8,), -2), ((4, 6), 2), ((4, 6), -3), ((2, 3, 4), 3)]
)
def test_check_sorted_axis_out_of_bounds_raises(shape, axis):
    array = np.arange(int(np.prod(shape))).reshape(shape)
    match = f'Axis {axis} is out of bounds for ndim {array.ndim}'
    with pytest.raises(ValueError, match=match):
        check_sorted(array, axis=axis)


def test_check_sorted_axis_none_flattens_the_array():
    # Every row ascends, but the flattened array does not.
    array = np.array([[0, 2, 4], [1, 3, 5]])
    check_sorted(array, axis=-1)
    with pytest.raises(ValueError, match='must be sorted'):
        check_sorted(array, axis=None)


@pytest.mark.parametrize(('shape', 'axis'), SHAPE_AXIS)
def test_check_sorted_accepts_ascending(shape, axis):
    ascending, strict_ascending, _, _ = sorted_arrays(shape, axis)
    check_sorted(ascending, axis=axis, ascending=True, strict=False)
    check_sorted(strict_ascending, axis=axis, ascending=True, strict=False)
    check_sorted(strict_ascending, axis=axis, ascending=True, strict=True)


@pytest.mark.parametrize(('shape', 'axis'), SHAPE_AXIS)
def test_check_sorted_accepts_descending(shape, axis):
    _, _, descending, strict_descending = sorted_arrays(shape, axis)
    check_sorted(descending, axis=axis, ascending=False, strict=False)
    check_sorted(strict_descending, axis=axis, ascending=False, strict=False)
    check_sorted(strict_descending, axis=axis, ascending=False, strict=True)


@pytest.mark.parametrize(('shape', 'axis'), SHAPE_AXIS)
def test_check_sorted_rejects_descending_when_ascending_expected(shape, axis):
    _, _, descending, strict_descending = sorted_arrays(shape, axis)
    for array in (descending, strict_descending):
        with pytest.raises(ValueError, match='must be sorted in ascending order'):
            check_sorted(array, axis=axis, ascending=True, strict=False)


@pytest.mark.parametrize(('shape', 'axis'), SHAPE_AXIS)
def test_check_sorted_rejects_ascending_when_descending_expected(shape, axis):
    ascending, strict_ascending, _, _ = sorted_arrays(shape, axis)
    for array in (ascending, strict_ascending):
        with pytest.raises(ValueError, match='must be sorted in descending order'):
            check_sorted(array, axis=axis, ascending=False, strict=False)


@pytest.mark.parametrize(('shape', 'axis'), SHAPE_AXIS)
def test_check_sorted_strict_rejects_duplicates(shape, axis):
    ascending, _, descending, _ = sorted_arrays(shape, axis)
    with pytest.raises(ValueError, match=re.escape('must be sorted in strict ascending order')):
        check_sorted(ascending, axis=axis, ascending=True, strict=True)
    with pytest.raises(ValueError, match='must be sorted in strict descending order'):
        check_sorted(descending, axis=axis, ascending=False, strict=True)


def test_check_iterable_items():
    check_iterable_items([1, 2, 3], int)
    check_iterable_items(('a', 'b', 'c'), str)
    check_iterable_items('abc', str)
    check_iterable_items(range(10), int)
    match = (
        "All items of Iterable must be an instance of <class 'str'>. Got <class 'int'> instead."
    )
    with pytest.raises(TypeError, match=re.escape(match)):
        check_iterable_items(['abc', 1], str)
    with pytest.raises(TypeError, match='All items of _input'):
        check_iterable_items(['abc', 1], str, name='_input')


def test_check_number():
    check_number(1)
    check_number(1 + 1j)
    match = (
        "_input must be an instance of <class 'numbers.Number'>. "
        "Got <class 'numpy.ndarray'> instead."
    )
    with pytest.raises(TypeError, match=match):
        check_number(np.array(0), name='_input')
    match = 'Object must be'
    with pytest.raises(TypeError, match=match):
        check_number(np.array(0))


def test_check_contains():
    check_contains(['foo', 'bar'], must_contain='foo')
    match = "Input must be 'cat' or 'bar'. Got 'foo' instead."
    with pytest.raises(ValueError, match=re.escape(match)):
        check_contains(['cat', 'bar'], must_contain='foo')
    match = '_input must be in range(0, 4). Got 5 instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check_contains(range(4), must_contain=5, name='_input')


RIGHT_HANDED_AXES = np.eye(3)
LEFT_HANDED_AXES = np.array([[1, 0.0, 0], [0, 1, 0], [0, 0, -1]])


@pytest.mark.parametrize(
    'axes',
    [
        (RIGHT_HANDED_AXES,),
        ([1, 0, 0], [[0, 1, 0]], (0, 0, 1)),
    ],
    ids=['matrix', 'three-vectors'],
)
def test_validate_axes_accepts_right_handed_axes(axes):
    assert np.array_equal(validate_axes(*axes), RIGHT_HANDED_AXES)


@pytest.mark.parametrize(
    ('orientation', 'expected_third'), [('right', [0, 0, 1]), ('left', [0, 0, -1])]
)
def test_validate_axes_computes_the_third_vector_from_the_orientation(orientation, expected_third):
    axes = validate_axes(
        [[1], [0], [0]], [[0, 1, 0]], must_have_orientation=orientation, must_be_orthogonal=True
    )
    assert np.array_equal(axes[:2], [[1, 0, 0], [0, 1, 0]])
    assert np.array_equal(axes[2], expected_third)


@pytest.mark.parametrize('name', ['_input', '_axes'])
def test_validate_axes_rejects_parallel_vectors(name):
    with pytest.raises(ValueError, match=f'{name} cannot be parallel.'):
        validate_axes([[1, 0, 0], [1, 0, 0], [0, 1, 0]], name=name)
    with pytest.raises(ValueError, match=re.escape('Axes cannot be parallel.')):
        validate_axes([[0, 1, 0], [1, 0, 0], [0, 1, 0]])


@pytest.mark.parametrize('zero_row', [0, 1, 2])
def test_validate_axes_rejects_a_zero_vector(zero_row):
    axes = np.eye(3)
    axes[zero_row] = 0
    with pytest.raises(ValueError, match=re.escape('Axes cannot be zeros.')):
        validate_axes(axes)


def test_validate_axes_zero_vector_error_reports_the_name():
    axes = np.eye(3)
    axes[2] = 0
    with pytest.raises(ValueError, match=re.escape('_input cannot be zeros.')):
        validate_axes(axes, name='_input')


def test_validate_axes_keeps_the_scale_without_normalize():
    scaled = RIGHT_HANDED_AXES * 2
    assert np.array_equal(validate_axes(scaled, normalize=False), scaled)


def test_validate_axes_normalize_returns_unit_vectors():
    assert np.array_equal(validate_axes(RIGHT_HANDED_AXES * 2, normalize=True), RIGHT_HANDED_AXES)


@pytest.mark.parametrize(
    ('axes', 'orientation'),
    [
        (LEFT_HANDED_AXES, None),
        (LEFT_HANDED_AXES, 'left'),
        (RIGHT_HANDED_AXES, None),
        (RIGHT_HANDED_AXES, 'right'),
    ],
    ids=['left-any', 'left-left', 'right-any', 'right-right'],
)
def test_validate_axes_accepts_a_matching_orientation(axes, orientation):
    validate_axes(axes, must_have_orientation=orientation)


@pytest.mark.parametrize(
    ('axes', 'orientation', 'expected'),
    [
        (LEFT_HANDED_AXES, 'right', 'right-handed'),
        (RIGHT_HANDED_AXES, 'left', 'left-handed'),
    ],
)
def test_validate_axes_rejects_a_mismatched_orientation(axes, orientation, expected):
    match = f'_input do not have a {expected} orientation.'
    with pytest.raises(ValueError, match=match):
        validate_axes(axes, must_have_orientation=orientation, name='_input')


def test_validate_axes_two_vectors_require_an_orientation():
    # The third vector cannot be computed without one.
    match = '_input orientation must be specified when only two vectors are given.'
    with pytest.raises(ValueError, match=match):
        validate_axes([1, 0, 0], [0, 1, 0], must_have_orientation=None, name='_input')


@pytest.mark.parametrize('bias_index', [(0, 1), (1, 0), (2, 0)])
def test_validate_axes_orthogonal(bias_index):
    axes_right = np.eye(3)
    axes_right[bias_index[0], bias_index[1]] = 0.1
    axes_left = np.array([[1, 0.0, 0], [0, 1, 0], [0, 0, -1]])
    axes_left[bias_index[0], bias_index[1]] = 0.1

    match = 'Axes are not orthogonal.'
    axes = validate_axes(
        axes_right,
        must_be_orthogonal=False,
        normalize=False,
        must_have_orientation='right',
    )
    assert np.array_equal(axes, axes_right)
    with pytest.raises(ValueError, match=match):
        validate_axes(axes_right, must_be_orthogonal=True)

    axes = validate_axes(
        axes_left,
        must_be_orthogonal=False,
        normalize=False,
        must_have_orientation='left',
    )
    assert np.array_equal(axes, axes_left)
    with pytest.raises(ValueError, match=match):
        validate_axes(axes_left, must_be_orthogonal=True)


def test_validate_rotation():
    identity3 = np.eye(3)
    validated = validate_rotation(identity3)
    assert np.array_equal(validated, identity3)
    validated = validate_rotation(identity3, must_have_handedness='right')
    assert np.array_equal(validated, identity3)
    match = (
        'Rotation has incorrect handedness. Expected a left-handed rotation, '
        'but got a right-handed rotation instead.'
    )
    with pytest.raises(ValueError, match=match):
        validate_rotation(identity3, must_have_handedness='left')

    validated = validate_rotation(-identity3)
    assert np.array_equal(validated, -identity3)
    validated = validate_rotation(-identity3, must_have_handedness='left')
    assert np.array_equal(validated, -identity3)
    match = (
        'Rotation has incorrect handedness. Expected a right-handed rotation, '
        'but got a left-handed rotation instead.'
    )
    with pytest.raises(ValueError, match=match):
        validate_rotation(-identity3, must_have_handedness='right')

    match = 'Rotation is not valid. Rotation must be orthogonal.'
    with pytest.raises(ValueError, match=match):
        validate_rotation(identity3 * 2)


def test_validate_rotation_tolerance():
    # Define valid rotation matrix which fails the check if the tolerance is too low
    # Matrix values come directly from a CI test failure
    # See https://github.com/pyvista/pyvista/pull/7053#issuecomment-2571663768
    rotation = np.array(
        [
            [6.1753786e-01, 4.8325321e-01, -6.2057501e-01],
            [-2.1952267e-04, 7.8909826e-01, 6.1426693e-01],
            [7.8654110e-01, -3.7919688e-01, 4.8740414e-01],
        ]
    )
    validate_rotation(rotation)


@pytest.mark.parametrize('as_any', [True, False])
@pytest.mark.parametrize('copy', [True, False])
@pytest.mark.parametrize('dtype', [None, float])
def test_cast_to_numpy(as_any, copy, dtype):
    array_in = NdarraySubclass([1, 2])
    array_out = _cast_to_numpy(array_in, copy=copy, as_any=as_any, dtype=dtype)
    assert np.array_equal(array_out, array_in)
    if as_any:
        assert type(array_out) is NdarraySubclass
    else:
        assert type(array_out) is np.ndarray

    if copy:
        assert not np.shares_memory(array_out, array_in)

    if dtype is None:
        assert array_out.dtype.type is array_in.dtype.type
    else:
        assert array_out.dtype.type is np.dtype(dtype).type


@pytest.mark.filterwarnings('ignore:Creating an ndarray from ragged nested sequences:UserWarning')
def test_cast_to_numpy_raises():
    if NUMPY_VERSION_INFO < (1, 26) and sys.platform == 'linux':
        err = TypeError
        match = 'Object arrays are not supported.'
    else:
        err = ValueError
        match = "Input cannot be cast as <class 'numpy.ndarray'>."
    with pytest.raises(err, match=match):
        _cast_to_numpy([[1], [2, 3]])

    match = 'Object arrays are not supported.'
    with pytest.raises(TypeError, match=match):
        _cast_to_numpy(list)


def test_cast_to_numpy_must_be_real():
    _ = _cast_to_numpy([0, 1], must_be_real=True)
    _ = _cast_to_numpy('abc', must_be_real=False)

    match = 'Array must have real numbers. Got dtype complex128 instead.'
    with pytest.raises(TypeError, match=match):
        _ = _cast_to_numpy([0, 1 + 1j], must_be_real=True)
    match = 'Array must have real numbers. Got dtype str instead.'
    with pytest.raises(TypeError, match=match):
        _ = _cast_to_numpy('abc', must_be_real=True)


def test_cast_to_tuple():
    array_in = np.zeros(shape=(2, 2, 3))
    array_tuple = _cast_to_tuple(array_in)
    assert array_tuple == (
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    )
    array_list = array_in.tolist()
    assert np.array_equal(array_tuple, array_list)


def test_cast_to_list():
    array_in = np.zeros(shape=(3, 4, 5))
    array_list = _cast_to_list(array_in)
    assert np.array_equal(array_in, array_list)


@needs_vtk
@pytest.mark.parametrize('shape', [(3, 3), (4, 4)])
def test_array_from_vtkmatrix(shape):
    expected = np.random.default_rng().random(shape)
    mat = vtkMatrix3x3() if shape == (3, 3) else vtkMatrix4x4()
    for i, j in itertools.product(range(shape[0]), range(shape[1])):
        mat.SetElement(i, j, expected[i, j])
    actual = _array_from_vtkmatrix(mat, shape=shape)
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    ('dimensionality', 'reshape', 'expected_dimensionality'),
    [
        (0, True, 0),
        (0, False, 0),
        (1, True, 1),
        (2, True, 2),
        (3, True, 3),
        ('0D', True, 0),
        ('1D', True, 1),
        ('2D', True, 2),
        ('3D', True, 3),
        (('1D',), True, 1),
    ],
)
def test_validate_dimensionality(dimensionality, reshape, expected_dimensionality):
    assert validate_dimensionality(dimensionality, reshape=reshape) == expected_dimensionality


@pytest.mark.parametrize(
    ('dimensionality', 'message'),
    [
        (-1, "Dimensionality must be 0, 1, 2, 3, '0D', '1D', '2D' or '3D'. Got -1 instead."),
        (5, "Dimensionality must be 0, 1, 2, 3, '0D', '1D', '2D' or '3D'. Got 5 instead."),
        (
            [1, 1],
            'Dimensionality must have shape () or (1,). Got shape (2,) instead.',
        ),
        (
            'invalid',
            "Dimensionality must be 0, 1, 2, 3, '0D', '1D', '2D' or '3D'. Got 'invalid' instead.",
        ),
    ],
)
def test_validate_dimensionality_errors(dimensionality, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        validate_dimensionality(dimensionality)


def test_lazy_import_rejects_unknown_names():
    with pytest.raises(AttributeError, match="has no attribute 'not_a_real_name'"):
        _ = _lazy_import.not_a_real_name


@needs_vtk
def test_lazy_import_returns_the_real_vtk_classes():
    assert _lazy_import.vtkMatrix3x3 is vtkMatrix3x3
    assert _lazy_import.vtkMatrix4x4 is vtkMatrix4x4
    assert _lazy_import.vtkTransform is vtkTransform


@pytest.mark.parametrize('package', ['scipy', 'vtkmodules'])
@pytest.mark.parametrize(
    'module', ['pyvista_validation', 'pyvista_validation._typing', 'pyvista_validation.typing']
)
def test_optional_dependencies_not_imported(module, package):
    """Importing the package or its type aliases loads neither SciPy nor VTK."""
    code = f'import sys, {module}; assert {package!r} not in sys.modules'
    assert subprocess.run([sys.executable, '-c', code], check=False).returncode == 0


@needs_scipy
def test_lazy_import_returns_the_real_rotation():
    assert _lazy_import.Rotation is Rotation


def test_lazy_import_caches_in_module_globals():
    """A resolved name is stored as a global so __getattr__ runs only once."""
    _lazy_import.__dict__.pop('vtkMatrix3x3', None)
    assert _lazy_import.vtkMatrix3x3 is not None
    assert 'vtkMatrix3x3' in vars(_lazy_import)


def test_lazy_import_follows_the_vtk_backend(monkeypatch):
    """PYVISTA_VTK_BACKEND selects a flat backend, matching PyVista."""
    backend = types.ModuleType('fake_flat_vtk')
    for name in ('vtkMatrix3x3', 'vtkMatrix4x4', 'vtkTransform'):
        setattr(backend, name, type(name, (), {}))
    monkeypatch.setitem(sys.modules, 'fake_flat_vtk', backend)
    monkeypatch.setenv('PYVISTA_VTK_BACKEND', 'fake_flat_vtk')
    for name in ('vtkMatrix3x3', 'vtkMatrix4x4', 'vtkTransform'):
        _lazy_import.__dict__.pop(name, None)
    try:
        assert _lazy_import.vtkMatrix4x4 is backend.vtkMatrix4x4
        assert _lazy_import.vtkTransform is backend.vtkTransform
        assert isinstance(backend.vtkMatrix4x4(), _lazy_import.vtkMatrix4x4)
    finally:
        for name in ('vtkMatrix3x3', 'vtkMatrix4x4', 'vtkTransform'):
            _lazy_import.__dict__.pop(name, None)


def test_lazy_import_falls_back_to_backend_submodules(monkeypatch):
    """A backend laid out like stock VTK resolves through its submodules."""
    root = types.ModuleType('fake_stock_vtk')
    root.__path__ = []  # mark as a package so submodules resolve
    submodule = types.ModuleType('fake_stock_vtk.vtkCommonMath')
    submodule.vtkMatrix4x4 = type('vtkMatrix4x4', (), {})
    monkeypatch.setitem(sys.modules, 'fake_stock_vtk', root)
    monkeypatch.setitem(sys.modules, 'fake_stock_vtk.vtkCommonMath', submodule)
    monkeypatch.setenv('PYVISTA_VTK_BACKEND', 'fake_stock_vtk')
    _lazy_import.__dict__.pop('vtkMatrix4x4', None)
    try:
        assert _lazy_import.vtkMatrix4x4 is submodule.vtkMatrix4x4
    finally:
        _lazy_import.__dict__.pop('vtkMatrix4x4', None)


@needs_vtk
def test_lazy_import_backend_vtk_means_vtkmodules(monkeypatch):
    monkeypatch.setenv('PYVISTA_VTK_BACKEND', 'vtk')
    _lazy_import.__dict__.pop('vtkMatrix3x3', None)
    try:
        assert _lazy_import.vtkMatrix3x3 is vtkMatrix3x3
    finally:
        _lazy_import.__dict__.pop('vtkMatrix3x3', None)


def test_lazy_import_placeholder_when_unavailable(monkeypatch):
    """An unimportable name resolves to a placeholder with no instances."""
    monkeypatch.setitem(_lazy_import._SCIPY_MODULES, 'Missing', 'a_package_that_is_not_installed')
    try:
        placeholder = _lazy_import.Missing
        assert placeholder.__name__ == 'Missing'
        assert not isinstance(np.eye(4), placeholder)
    finally:
        _lazy_import.__dict__.pop('Missing', None)


# Edge cases: empty and degenerate input, and boundary values.


@pytest.mark.parametrize(
    'function', [validate_array, validate_arrayN], ids=['validate_array', 'validate_arrayN']
)
def test_empty_array_is_valid(function):
    assert function([]).shape == (0,)


@pytest.mark.parametrize('kwargs', [{'must_be_sorted': True}, {'must_be_finite': True}])
def test_empty_array_satisfies_elementwise_constraints(kwargs):
    # There is no element to violate them.
    assert validate_array(np.array([]), **kwargs).size == 0


@pytest.mark.parametrize('array', [[], [5]], ids=['empty', 'single'])
@pytest.mark.parametrize('strict', [True, False])
@pytest.mark.parametrize('ascending', [True, False])
def test_check_sorted_accepts_fewer_than_two_elements(array, ascending, strict):
    check_sorted(array, ascending=ascending, strict=strict)


def test_check_sorted_accepts_equal_values_when_not_strict():
    check_sorted([1, 1, 1], strict=False)


def test_check_sorted_rejects_equal_values_when_strict():
    with pytest.raises(ValueError, match=re.escape('must be sorted in strict ascending order')):
        check_sorted([1, 1, 1], strict=True)


def test_check_range_rejects_a_value_equal_to_a_strict_bound():
    with pytest.raises(ValueError, match=re.escape('Array values must all be greater than 2.')):
        check_range([2], [2, 2], strict_lower=True)


def test_check_integer_accepts_infinity():
    # The check compares against np.floor, which leaves infinity unchanged.
    check_integer(np.inf)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_check_finite_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match='must have finite values'):
        check_finite(value)


def test_validate_array_negative_zero_is_nonnegative():
    assert validate_array(-0.0, must_be_nonnegative=True) == 0.0


def test_validate_array_broadcasts_a_scalar():
    assert np.array_equal(validate_array(1, broadcast_to=(3,)), [1, 1, 1])


def test_validate_array_reshapes_to_the_requested_shape():
    assert validate_array([1, 2, 3], reshape_to=(3, 1)).shape == (3, 1)


def test_check_shape_accepts_any_of_several_shapes():
    check_shape([1, 2], [(2,), (3,)])


def test_check_shape_rejects_when_no_shape_matches():
    with pytest.raises(ValueError, match=r'must have shape .* or '):
        check_shape([1, 2], [(1,), (3,)])


def test_check_ndim_accepts_any_of_several_dimensions():
    check_ndim([[1]], [1, 2])


@pytest.mark.parametrize('array', [1, [1], [[1]]], ids=['0d', '1d', '2d'])
def test_check_ndim_rejects_a_wrong_number_of_dimensions(array):
    ndim = np.array(array).ndim
    match = f'Array must have {ndim + 1} dimension{"s" * (ndim > 0)}. Got {ndim} instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check_ndim(array, ndim + 1)


def test_check_iterable_items_accepts_an_empty_iterable():
    check_iterable_items([], int)


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        (None, False), ('', False), ('1', False), ('true', False), ('yes', False), ('on', False),
        ('0', True), ('false', True), ('off', True), ('no', True), ('FALSE', True), ('Off', True),
        (' no ', True),
    ],
    ids=repr,
)  # fmt: skip
def test_accelerate_reads_the_environment_value(value, expected):
    from pyvista_validation._accelerate import disabled

    assert disabled(value) is expected


@pytest.mark.parametrize('name', ['Array0D', 'Array1D', 'Array2D', 'Array3D'])
def test_rank_aliases_are_subscriptable(name):
    """Each rank alias takes a dtype at runtime."""
    from pyvista_validation import typing

    alias = getattr(typing, name)
    shape, dtype = get_args(alias[np.float32])
    assert (0 if shape == tuple[()] else len(get_args(shape))) == int(name[5])
    assert dtype == np.dtype[np.float32]


@pytest.mark.parametrize(
    ('check', 'args', 'kwargs'),
    [
        (check_subdtype, (np.floating,), {}),
        (check_real, (), {}),
        (check_sorted, (), {}),
        (check_finite, (), {}),
        (check_integer, (), {}),
        (check_nonnegative, (), {}),
        (check_greater_than, (-1,), {}),
        (check_less_than, (10,), {}),
        (check_range, ([0, 10],), {}),
        (check_shape, (2,), {}),
        (check_ndim, (1,), {}),
        (check_sequence, (), {}),
        (check_iterable, (), {}),
        (check_instance, (list,), {}),
        (check_type, (list,), {}),
        (check_iterable_items, (float,), {}),
        (check_length, (), {'exact_length': 2}),
    ],
)
def test_check_functions_return_their_input(check, args, kwargs):
    array = [1.0, 2.0]
    assert check(array, *args, **kwargs) is array


def test_scalar_check_functions_return_their_input():
    number = 1.5
    assert check_number(number) is number
    assert check_string('abc') == 'abc'
    assert check_contains([1, 2], must_contain=2) == 2


# Behaviour the API documents that the tests above do not pin down.


@pytest.mark.parametrize(
    ('kwargs', 'invalid', 'error_type'),
    [
        ({'must_have_shape': (2,)}, [1, 2, 3], ValueError),
        ({'must_have_ndim': 2}, [1, 2, 3], ValueError),
        ({'must_have_dtype': np.floating}, [1, 2, 3], TypeError),
        ({'must_have_length': 2}, [1, 2, 3], ValueError),
        ({'must_have_min_length': 4}, [1, 2, 3], ValueError),
        ({'must_have_max_length': 2}, [1, 2, 3], ValueError),
        ({'must_be_nonnegative': True}, [-1, 2, 3], ValueError),
        ({'must_be_in_range': [0, 2]}, [1, 2, 3], ValueError),
        ({'must_be_real': True}, ['a'], TypeError),
    ],
    ids=[
        'shape',
        'ndim',
        'dtype',
        'length',
        'min-length',
        'max-length',
        'nonneg',
        'range',
        'real',
    ],
)
def test_validate_array_every_constraint_error_starts_with_the_name(kwargs, invalid, error_type):
    with pytest.raises(error_type, match=r'^_input '):
        validate_array(invalid, name='_input', **kwargs)


def test_validate_array_shape_is_checked_before_reshaping():
    match = 'Array must have shape (3, 1). Got shape (3,) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_array([1, 2, 3], must_have_shape=(3, 1), reshape_to=(3, 1))
    assert validate_array([1, 2, 3], must_have_shape=3, reshape_to=(3, 1)).shape == (3, 1)


def test_validate_array_length_is_checked_after_reshaping():
    assert validate_array([[1, 2, 3]], reshape_to=(3,), must_have_length=3).shape == (3,)


def test_validate_array_length_is_checked_after_broadcasting():
    assert validate_array(1, broadcast_to=(3,), must_have_length=3).shape == (3,)


def test_validate_array3_broadcast_satisfies_a_length_constraint():
    assert validate_array3(1, broadcast=True, must_have_length=3).shape == (3,)


def test_validate_array_reshape_accepts_an_integer():
    assert validate_array([[1, 2], [3, 4]], reshape_to=4).shape == (4,)


def test_validate_array_broadcasts_after_reshaping():
    out = validate_array([1, 2, 3], reshape_to=(3, 1), broadcast_to=(3, 2))
    assert out.tolist() == [[1, 1], [2, 2], [3, 3]]


def test_validate_array_broadcast_returns_a_read_only_view():
    out = validate_array([1, 2, 3], broadcast_to=(2, 3))
    assert out.shape == (2, 3)
    assert not out.flags.writeable


@pytest.mark.parametrize(
    'kwargs', [{'reshape_to': (2, 2)}, {'broadcast_to': (2,)}], ids=['reshape', 'broadcast']
)
def test_validate_array_rejects_an_incompatible_new_shape(kwargs):
    with pytest.raises(ValueError, match=r'reshape|broadcast'):
        validate_array([1, 2, 3], **kwargs)


def test_validate_array_accepts_any_of_several_dtypes():
    validate_array([1, 2], must_have_dtype=[np.floating, np.integer])
    validate_array([1.5], must_have_dtype='float64')
    with pytest.raises(TypeError, match=r'subtype of .* or '):
        validate_array([1, 2], must_have_dtype=[np.floating, np.bool_])


def test_validate_array_accepts_any_of_several_ndims():
    validate_array([1], must_have_ndim=[1, 2])
    with pytest.raises(ValueError, match=re.escape('must have 0 or 2 dimensions. Got 1 instead.')):
        validate_array([1], must_have_ndim=[0, 2])


def test_validate_array_strict_bounds_exclude_the_range_endpoints():
    validate_array([1, 2], must_be_in_range=[1, 2])
    with pytest.raises(ValueError, match=re.escape('Array values must all be greater than 1.')):
        validate_array([1, 2], must_be_in_range=[1, 2], strict_lower_bound=True)
    with pytest.raises(ValueError, match=re.escape('Array values must all be less than 2.')):
        validate_array([1, 2], must_be_in_range=[1, 2], strict_upper_bound=True)


def test_validate_array_rejects_an_unsorted_range():
    with pytest.raises(ValueError, match='must_be_in_range with 2 elements must be sorted'):
        validate_array([1], must_be_in_range=[1, 0])


def test_validate_array_forwards_the_sorting_options():
    validate_array([2, 1], must_be_sorted={'ascending': False})
    validate_array([[1, 3], [2, 4]], must_be_sorted={'axis': 0})
    with pytest.raises(ValueError, match='must be sorted in strict ascending order'):
        validate_array([1, 1], must_be_sorted={'strict': True})
    with pytest.raises(ValueError, match='must be sorted in descending order'):
        validate_array([1, 2], must_be_sorted={'ascending': False})


def test_validate_array_checks_finite_before_casting():
    # An infinite value would otherwise be cast to an arbitrary integer
    with pytest.raises(ValueError, match='Array must have finite values'):
        validate_array(np.inf, must_be_finite=True, dtype_out=int)


def test_validate_array_dtype_out_applies_to_list_and_tuple_output():
    assert validate_array([1, 2], dtype_out=float, to_list=True) == [1.0, 2.0]
    out = validate_array([1, 2], dtype_out=float, to_tuple=True)
    assert out == (1.0, 2.0)
    assert all(type(item) is float for item in out)


def test_validate_array_nested_output_keeps_the_shape():
    assert validate_array([[1, 2], [3, 4]], to_list=True) == [[1, 2], [3, 4]]
    assert validate_array([[1, 2], [3, 4]], to_tuple=True) == ((1, 2), (3, 4))


def test_validate_array_min_length_above_max_length_is_an_error():
    with pytest.raises(
        ValueError, match='min_length=2 and must_have_max_length=1 cannot both be met'
    ):
        validate_array([1], must_have_min_length=2, must_have_max_length=1)


def test_validate_array_accepts_a_range():
    assert validate_array(range(3)).tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    'array', [None, {1, 2}, [None], object()], ids=['none', 'set', 'list-of-none', 'object']
)
def test_validate_array_rejects_input_that_is_not_array_like(array):
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        validate_array(array)


def test_validate_array_copy_does_not_alias_the_input():
    array = np.array([0.0, 1.0])
    out = validate_array(array, copy=True)
    out[0] = 5
    assert array[0] == 0.0


def test_validate_array_copy_with_as_any_false_does_not_share_memory():
    array = NdarraySubclass([0.0, 1.0])
    assert not np.shares_memory(validate_array(array, as_any=False, copy=True), array)


def test_validate_array_length_of_a_numpy_scalar():
    assert validate_array(np.int64(1), must_have_length=1) == 1


# --- validate_number ---


def test_validate_number_rejects_non_finite_values_by_default():
    with pytest.raises(ValueError, match='Number must have finite values'):
        validate_number(np.inf)
    assert validate_number(np.inf, must_be_finite=False) == np.inf


@pytest.mark.parametrize('num', [[[1]], [1, 2], np.ones((1, 1))], ids=['nested', 'two', '1x1'])
def test_validate_number_rejects_more_than_a_single_reshapeable_element(num):
    with pytest.raises(ValueError, match=re.escape('must have shape () or (1,).')):
        validate_number(num)


def test_validate_number_without_reshape_rejects_a_1d_array():
    match = 'Number must have shape (). Got shape (1,) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_number([1], reshape=False)


@pytest.mark.parametrize(
    ('num', 'expected_type'),
    [
        (1, int),
        (1.5, float),
        (np.float32(1.5), float),
        (np.int8(1), int),
        (np.array(2.5), float),
        ([2], int),
    ],
    ids=['int', 'float', 'float32', 'int8', '0d-array', 'list'],
)
def test_validate_number_returns_a_python_scalar(num, expected_type):
    out = validate_number(num)
    assert type(out) is expected_type
    assert out == np.asarray(num).item()


def test_validate_number_to_tuple_still_returns_a_scalar():
    out = validate_number(1, to_tuple=True)
    assert type(out) is int
    assert out == 1


def test_validate_number_forwards_constraints():
    with pytest.raises(ValueError, match='Number must have integer-like values'):
        validate_number(1.5, must_be_integer=True)
    with pytest.raises(ValueError, match='Number values must all be less than or equal to 1'):
        validate_number(2, must_be_in_range=[0, 1])


def test_validate_number_treats_a_boolean_as_not_real():
    with pytest.raises(TypeError, match='Number must have real numbers'):
        validate_number(True)
    assert validate_number(True, must_be_real=False) is True


# --- validate_data_range ---


def test_validate_data_range_accepts_equal_bounds():
    assert validate_data_range((1, 1)) == (1, 1)


def test_validate_data_range_rejects_a_wrong_number_of_bounds():
    match = 'Data Range must have shape (2,). Got shape (3,) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_data_range([0, 1, 2])


def test_validate_data_range_sorting_cannot_be_disabled():
    with pytest.raises(ValueError, match="Parameter 'must_be_sorted' cannot be set"):
        validate_data_range([0, 1], must_be_sorted=False)


def test_validate_data_range_forwards_constraints():
    with pytest.raises(ValueError, match='Data Range values must all be greater than or equal'):
        validate_data_range([-1, 1], must_be_nonnegative=True)
    out = validate_data_range([0, 1], dtype_out=float)
    assert out == (0.0, 1.0)
    assert all(type(bound) is float for bound in out)


def test_validate_data_range_returns_a_tuple_when_to_list_is_false():
    assert type(validate_data_range([0, 1], to_list=False)) is tuple


# --- validate_arrayNx3 / validate_arrayN / validate_array3 ---


def test_validate_arrayNx3_rejects_a_flat_array_of_six():  # noqa: N802
    match = 'Array must have shape (3,) or (N, 3). Got shape (6,) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_arrayNx3([1, 2, 3, 4, 5, 6])


def test_validate_arrayNx3_accepts_an_empty_nx3():  # noqa: N802
    assert validate_arrayNx3(np.zeros((0, 3))).shape == (0, 3)
    with pytest.raises(ValueError, match=re.escape('Got shape (0,) instead.')):
        validate_arrayNx3([])


def test_validate_arrayNx3_nested_output():  # noqa: N802
    assert validate_arrayNx3([1, 2, 3], to_list=True) == [[1, 2, 3]]
    assert validate_arrayNx3([[1, 2, 3], [4, 5, 6]], to_tuple=True) == ((1, 2, 3), (4, 5, 6))


def test_validate_arrayNx3_forwards_constraints():  # noqa: N802
    with pytest.raises(
        ValueError, match=re.escape('Array values must all be less than or equal to 10.')
    ):
        validate_arrayNx3(((1, 2, 3), (4, 5, 60)), must_be_in_range=[0, 10])


def test_validate_arrayNx3_reshape_cannot_be_overridden():  # noqa: N802
    match = "Parameter 'reshape_to' cannot be set for function `validate_arrayNx3`."
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_arrayNx3([1, 2, 3], reshape_to=(3,))


def test_validate_arrayN_rejects_a_column_vector():  # noqa: N802
    match = 'Array must have shape (), (N,) or (1, N). Got shape (2, 1) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_arrayN([[1], [2]])


def test_validate_arrayN_reshape_cannot_be_overridden():  # noqa: N802
    validate_arrayN(1, reshape_to=-1)  # the value it is set to anyway
    match = "Parameter 'reshape_to' cannot be set for function `validate_arrayN`."
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_arrayN(1, reshape_to=(1,))


def test_validate_arrayN_forwards_constraints():  # noqa: N802
    validate_arrayN((1, 2, 3), must_have_length=3)
    with pytest.raises(ValueError, match='Array must have a length equal to 4'):
        validate_arrayN((1, 2, 3), must_have_length=4)


def test_validate_arrayN_output_modes():  # noqa: N802
    assert validate_arrayN([[1, 2]], to_list=True) == [1, 2]
    assert validate_arrayN(1, to_tuple=True) == (1,)


def test_validate_arrayN_unsigned_casts_whole_floats_to_integers():  # noqa: N802
    out = validate_arrayN_unsigned((1.0, 2.0))
    assert np.issubdtype(out.dtype, np.integer)
    assert out.tolist() == [1, 2]
    assert validate_arrayN_unsigned([1.0, 2.0], to_list=True) == [1, 2]


def test_validate_arrayN_unsigned_rejects_fractions():  # noqa: N802
    with pytest.raises(ValueError, match=re.escape('Array must have integer-like values.')):
        validate_arrayN_unsigned([1.5])


def test_validate_arrayN_unsigned_dtype_out_must_be_integral():  # noqa: N802
    assert validate_arrayN_unsigned([1], dtype_out=np.uint8).dtype == np.uint8
    match = "dtype_out must be an integer dtype. Got <class 'float'> instead."
    with pytest.raises(TypeError, match=match):
        validate_arrayN_unsigned([1], dtype_out=float)


@pytest.mark.parametrize('kwarg', ['must_be_integer', 'must_be_nonnegative'])
def test_validate_arrayN_unsigned_constraints_cannot_be_disabled(kwarg):  # noqa: N802
    with pytest.raises(ValueError, match=f"Parameter '{kwarg}' cannot be set"):
        validate_arrayN_unsigned([1], **{kwarg: False})


def test_validate_arrayN_unsigned_rejects_values_the_dtype_cannot_hold():  # noqa: N802
    # The default output dtype is the platform's int, which is not 64 bits everywhere
    limit = np.iinfo(np.dtype(int)).max
    with pytest.raises(ValueError, match=f'less than or equal to {limit}'):
        validate_arrayN_unsigned([limit + 1])
    with pytest.raises(ValueError, match='less than or equal to 255'):
        validate_arrayN_unsigned([300], dtype_out='uint8')
    assert validate_arrayN_unsigned([255], dtype_out='uint8').tolist() == [255]


def test_validate_arrayN_unsigned_keeps_a_narrower_user_range():  # noqa: N802
    validate_arrayN_unsigned((1, 2, 3), must_be_in_range=[1, 3])
    with pytest.raises(ValueError, match='less than or equal to 3'):
        validate_arrayN_unsigned((1, 2, 4), must_be_in_range=[1, 3])


def test_validate_array3_broadcasts_a_single_element_vector():
    assert validate_array3([5], broadcast=True).tolist() == [5, 5, 5]


def test_validate_array3_without_broadcast_rejects_a_scalar():
    match = 'Array must have shape (3,), (1, 3) or (3, 1). Got shape () instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_array3(5)


def test_validate_array3_broadcast_rejects_a_1x1_array():
    with pytest.raises(ValueError, match=re.escape('Got shape (1, 1) instead.')):
        validate_array3([[5]], broadcast=True)


def test_validate_array3_output_modes():
    assert validate_array3([[1, 2, 3]], to_list=True) == [1, 2, 3]
    assert validate_array3(1, broadcast=True, to_tuple=True) == (1, 1, 1)


def test_validate_array3_forwards_constraints():
    with pytest.raises(
        ValueError, match=re.escape('Array values must all be greater than or equal to 0.')
    ):
        validate_array3((1, -2, 3), must_be_nonnegative=True)


# --- validate_axes ---


def test_validate_axes_rejects_a_wrong_number_of_vectors():
    match = 'Axes arguments must have a length equal to 1, 2 or 3. Got length 4 instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_axes([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1])


def test_validate_axes_single_argument_must_be_3x3():
    match = 'Axes must have shape (3, 3). Got shape (2, 3) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_axes(np.eye(3)[:2])


def test_validate_axes_rejects_an_unknown_orientation():
    with pytest.raises(
        ValueError, match=re.escape("Axes orientation must be 'right' or 'left'. Got 'up'")
    ):
        validate_axes(np.eye(3), must_have_orientation='up')


def test_validate_axes_rejects_non_finite_values():
    with pytest.raises(ValueError, match=re.escape('Axes must have finite values.')):
        validate_axes(np.full((3, 3), np.nan))


def test_validate_axes_normalize_returns_unit_float_vectors():
    axes = validate_axes(np.diag([2, 3, 4]))
    assert axes.dtype == np.float64
    assert np.array_equal(axes, np.eye(3))
    assert validate_axes(np.eye(3, dtype=int), normalize=False).dtype == np.dtype(int)


@pytest.mark.parametrize(
    'axes',
    [
        ([2, 0, 0], [1, 0, 0], [0, 0, 1]),
        ([1, 0, 0], [0, 1, 0], [0, 1, 0]),
        ([1, 0, 0], [-1, 0, 0], [0, 0, 1]),
        ([1, 0, 0], [2, 0, 0]),
    ],
    ids=['scaled', 'rows-1-and-2', 'antiparallel', 'two-vectors'],
)
def test_validate_axes_rejects_parallel_vectors_in_any_position(axes):
    with pytest.raises(ValueError, match='cannot be parallel'):
        validate_axes(*axes, must_be_orthogonal=False)


ROTATED_AXES = np.array([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
SKEWED_AXES = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
PARALLEL_AXES = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]])
AXES_SCALES = [5e-324, 1e-300, 1e-200, 1e-155, 1e-100, 1e-8, 1e-4, 1e100, 1e155, 1e200, 1e300]


def axes_forms(axes):
    """Return the one-, two- and three-argument forms of right-handed orthogonal axes."""
    return [(axes,), (axes[0], axes[1]), (axes[0], axes[1], axes[2]), (axes.tolist(),)]


@pytest.mark.parametrize('exponent', [-1000, -600, -27, 27, 600, 1000, 1021])
@pytest.mark.parametrize('form', [0, 1, 2, 3], ids=['matrix', 'two', 'three', 'list'])
def test_validate_axes_normalizes_a_power_of_two_scale_exactly(exponent, form):
    expected = validate_axes(*axes_forms(ROTATED_AXES)[form])
    assert np.allclose(expected, ROTATED_AXES, rtol=0, atol=1e-15)
    actual = validate_axes(*axes_forms(ROTATED_AXES * 2.0**exponent)[form])
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('scale', AXES_SCALES)
@pytest.mark.parametrize('form', [0, 1, 2, 3], ids=['matrix', 'two', 'three', 'list'])
@pytest.mark.parametrize('orientation', ['right', 'left'])
def test_validate_axes_normalizes_any_finite_scale(scale, form, orientation):
    base = RIGHT_HANDED_AXES if orientation == 'right' else LEFT_HANDED_AXES
    actual = validate_axes(*axes_forms(base * scale)[form], must_have_orientation=orientation)
    assert np.array_equal(actual, base)


@pytest.mark.parametrize('scale', [1e-300, 1e-150, 1e150, 1e300])
def test_validate_axes_normalizes_rows_of_different_scales(scale):
    rows = ROTATED_AXES * [[scale], [1.0], [1 / scale]]
    assert np.allclose(validate_axes(rows), ROTATED_AXES, rtol=0, atol=1e-15)
    assert np.allclose(validate_axes(rows[0], rows[1]), ROTATED_AXES, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    'axes',
    [
        (np.eye(3) * 1e200,),
        ([1e160, 0, 0], [0, 1e160, 0], [0, 0, 1e160]),
        (np.eye(3) * 1e-8,),
        ([1e-4, 0, 0], [0, 1e-4, 0]),
        ([1e-9, 0, 0], [0, 1, 0]),
        ([1e200, 0, 0], [0, 1e-200, 0]),
    ],
    ids=['1e200', '1e160-vectors', '1e-8', '1e-4-pair', '1e-9-and-1', 'mixed-pair'],
)
def test_validate_axes_accepts_large_and_small_axes(axes):
    assert np.array_equal(validate_axes(*axes), RIGHT_HANDED_AXES)


@pytest.mark.parametrize('scale', [*AXES_SCALES, 1.0])
@pytest.mark.parametrize('form', [0, 2], ids=['matrix', 'three'])
def test_validate_axes_checks_hold_at_any_finite_scale(scale, form):
    def call(axes, **kwargs):
        """Validate axes at this scale in this form."""
        return validate_axes(*axes_forms(axes * scale)[form], **kwargs)

    with pytest.raises(ValueError, match=re.escape('Axes are not orthogonal.')):
        call(SKEWED_AXES)
    assert np.allclose(call(SKEWED_AXES, must_be_orthogonal=False)[1], [0.5**0.5, 0.5**0.5, 0])
    with pytest.raises(ValueError, match='Axes do not have a right-handed orientation'):
        call(LEFT_HANDED_AXES)
    with pytest.raises(ValueError, match='Axes do not have a left-handed orientation'):
        call(RIGHT_HANDED_AXES, must_have_orientation='left')
    for kwargs in ({}, {'must_be_orthogonal': False}):
        with pytest.raises(ValueError, match=re.escape('Axes cannot be parallel.')):
            call(PARALLEL_AXES, **kwargs)
    kept = call(ROTATED_AXES, normalize=False)
    assert np.array_equal(kept, ROTATED_AXES * scale)
    with pytest.raises(ValueError, match=re.escape('Axes are not orthogonal.')):
        call(SKEWED_AXES, normalize=False)


@pytest.mark.parametrize('scale', [*AXES_SCALES, 1.0])
def test_validate_axes_two_vector_checks_hold_at_any_finite_scale(scale):
    with pytest.raises(ValueError, match=re.escape('Axes cannot be parallel.')):
        validate_axes(PARALLEL_AXES[0] * scale, PARALLEL_AXES[1] * scale)
    with pytest.raises(ValueError, match=re.escape('Axes cannot be parallel.')):
        validate_axes(PARALLEL_AXES[0] * scale, PARALLEL_AXES[1], must_be_orthogonal=False)
    with pytest.raises(ValueError, match=re.escape('Axes are not orthogonal.')):
        validate_axes(SKEWED_AXES[0] * scale, SKEWED_AXES[1] * scale)
    with pytest.raises(ValueError, match=re.escape('Axes cannot be zeros.')):
        validate_axes([0, 0, 0], [0, scale, 0])
    with pytest.raises(ValueError, match=re.escape('Axes cannot be zeros.')):
        validate_axes([scale, 0, 0], [0, 0, 0])


@pytest.mark.parametrize('zero_row', [0, 1, 2])
@pytest.mark.parametrize('scale', [1e-300, 1.0, 1e300])
def test_validate_axes_rejects_a_zero_vector_among_scaled_axes(zero_row, scale):
    axes = np.eye(3) * scale
    axes[zero_row] = 0
    with pytest.raises(ValueError, match=re.escape('Axes cannot be zeros.')):
        validate_axes(axes)


def test_validate_axes_two_vectors_without_normalize_return_the_cross_product():
    axes = validate_axes([2, 0, 0], [0, 3, 0], normalize=False)
    assert np.array_equal(axes, [[2, 0, 0], [0, 3, 0], [0, 0, 6]])
    axes = validate_axes([2, 0, 0], [0, 3, 0], normalize=False, must_have_orientation='left')
    assert np.array_equal(axes, [[2, 0, 0], [0, 3, 0], [0, 0, -6]])


def test_validate_axes_two_vectors_without_normalize_reject_an_unrepresentable_cross_product():
    with pytest.raises(ValueError, match=re.escape('Axes must have finite values.')):
        validate_axes([1e200, 0, 0], [0, 1e200, 0], normalize=False)
    with pytest.raises(ValueError, match=re.escape('Axes cannot be zeros.')):
        validate_axes([1e-200, 0, 0], [0, 1e-200, 0], normalize=False)


@pytest.mark.parametrize('bad', [np.inf, -np.inf, np.nan])
def test_validate_axes_rejects_non_finite_vectors(bad):
    for axes, name in (
        ([[bad, 0, 0], [0, 1, 0]], 'Axes Vector[0]'),
        ([[bad, 0, 0], [bad, 0, 0]], 'Axes Vector[0]'),
        ([[1, 0, 0], [0, bad, 0], [0, 0, 1]], 'Axes Vector[1]'),
        ([[[1, 0, 0], [0, bad, 0], [0, 0, 1]]], 'Axes'),
        ([np.ma.masked_array([1, bad, 0], [0, 1, 0]), [0, 1, 0], [0, 0, 1]], 'Axes'),
    ):
        with pytest.raises(ValueError, match=f'^{re.escape(name)} must have finite values'):
            validate_axes(*axes)


# --- validate_rotation ---


def test_validate_rotation_rejects_an_unknown_handedness():
    with pytest.raises(
        ValueError,
        match=re.escape("must_have_handedness must be 'right', 'left' or None. Got 'up'"),
    ):
        validate_rotation(np.eye(3), must_have_handedness='up')


def test_validate_rotation_tolerance_bounds_the_orthogonality_check():
    nearly = np.eye(3)
    nearly[0, 0] += 1e-4
    validate_rotation(nearly, tolerance=1e-3)
    with pytest.raises(ValueError, match='Rotation must be orthogonal'):
        validate_rotation(nearly, tolerance=1e-6)


def test_validate_rotation_keeps_the_input_dtype():
    out = validate_rotation(np.eye(3, dtype=int))
    assert np.issubdtype(out.dtype, np.integer)
    assert np.array_equal(out, np.eye(3))


def test_validate_rotation_rejects_a_4x4():
    match = 'Rotation must have shape (3, 3). Got shape (4, 4) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_rotation(np.eye(4))


@needs_scipy
def test_validate_rotation_accepts_a_scipy_rotation():
    rotation = Rotation.from_euler('z', 90, degrees=True)
    out = validate_rotation(rotation, must_have_handedness='right')
    assert np.allclose(out, rotation.as_matrix())
    with pytest.raises(ValueError, match='Expected a left-handed rotation'):
        validate_rotation(rotation, must_have_handedness='left')


@needs_vtk
def test_validate_rotation_accepts_a_vtk_matrix():
    assert np.array_equal(validate_rotation(vtkMatrix3x3()), np.eye(3))


# --- validate_transform4x4 / validate_transform3x3 ---


@needs_vtk
def test_validate_transform4x4_reads_the_vtk_transform_matrix():
    transform = vtkTransform()
    transform.Translate(1, 2, 3)
    transform.RotateZ(90)
    expected = [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
    assert np.allclose(validate_transform4x4(transform), expected)


@needs_vtk
def test_validate_transform_reads_vtk_matrix_values():
    matrix = vtkMatrix3x3()
    matrix.SetElement(0, 1, 5.0)
    assert validate_transform3x3(matrix)[0].tolist() == [1, 5, 0]
    assert validate_transform4x4(matrix)[0].tolist() == [1, 5, 0, 0]


@needs_scipy
def test_validate_transform_accepts_a_scipy_rotation():
    rotation = Rotation.from_euler('z', 90, degrees=True)
    assert np.allclose(validate_transform3x3(rotation), rotation.as_matrix())
    padded = validate_transform4x4(rotation)
    assert np.allclose(padded[:3, :3], rotation.as_matrix())
    assert padded[3].tolist() == [0, 0, 0, 1]
    assert padded[:3, 3].tolist() == [0, 0, 0]


def test_validate_transform4x4_pads_a_3x3_with_the_identity():
    matrix = np.arange(1.0, 10.0).reshape(3, 3)
    padded = validate_transform4x4(matrix)
    assert np.array_equal(padded[:3, :3], matrix)
    assert padded[3].tolist() == [0, 0, 0, 1]
    assert padded[:3, 3].tolist() == [0, 0, 0]
    assert validate_transform4x4(np.eye(3, dtype=int)).dtype == np.float64


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
@pytest.mark.parametrize('size', [3, 4])
def test_validate_transform4x4_keeps_a_floating_dtype(dtype, size):
    matrix = np.arange(size * size, dtype=dtype).reshape(size, size)
    result = validate_transform4x4(matrix)
    assert result.dtype == dtype
    assert np.array_equal(result[:size, :size], matrix)
    assert result[3, 3] == (1 if size == 3 else matrix[3, 3])


@pytest.mark.parametrize('dtype', [np.int8, np.int32, np.int64, np.uint8])
def test_validate_transform4x4_returns_float64_for_a_4x4_integer_array(dtype):
    matrix = np.arange(16, dtype=dtype).reshape(4, 4)
    result = validate_transform4x4(matrix)
    assert result.dtype == np.float64
    assert np.array_equal(result, matrix)
    assert validate_transform4x4(matrix.tolist()).dtype == np.float64


def non_finite_transforms():
    """Return (maker, functions) pairs of VTK and SciPy objects holding a non-finite value."""

    def matrix3x3():
        """Return a vtkMatrix3x3 holding NaN."""
        matrix = vtkMatrix3x3()
        matrix.SetElement(0, 1, np.nan)
        return matrix

    def matrix4x4():
        """Return a vtkMatrix4x4 holding infinity."""
        matrix = vtkMatrix4x4()
        matrix.SetElement(1, 1, np.inf)
        return matrix

    def transform():
        """Return a vtkTransform scaled by infinity."""
        transform = vtkTransform()
        transform.Scale(np.inf, 1, 1)
        return transform

    def rotation():
        """Return a SciPy Rotation whose matrix is NaN."""
        return Rotation.from_rotvec([np.inf, 0, 0])

    both = (validate_transform3x3, validate_transform4x4)
    return [
        pytest.param(matrix3x3, both, marks=needs_vtk, id='vtkMatrix3x3'),
        pytest.param(matrix4x4, both[1:], marks=needs_vtk, id='vtkMatrix4x4'),
        pytest.param(transform, both[1:], marks=needs_vtk, id='vtkTransform'),
        pytest.param(rotation, both, marks=needs_scipy, id='Rotation'),
    ]


@pytest.mark.parametrize(('make', 'functions'), non_finite_transforms())
def test_validate_transform_checks_finite_values_of_objects(make, functions):
    for function in functions:
        with pytest.raises(ValueError, match=re.escape('Transform must have finite values.')):
            function(make())
        with pytest.raises(ValueError, match=re.escape('_input must have finite values.')):
            function(make(), must_be_finite=True, name='_input')
        result = function(make(), must_be_finite=False)
        assert not np.isfinite(result).all()


@needs_vtk
def test_validate_rotation_rejects_a_non_finite_vtk_matrix():
    matrix = vtkMatrix3x3()
    matrix.SetElement(0, 1, np.nan)
    with pytest.raises(ValueError, match=re.escape('Rotation must have finite values.')):
        validate_rotation(matrix)


@pytest.mark.parametrize('function', [validate_transform3x3, validate_transform4x4])
@pytest.mark.parametrize('size', [3, 4])
def test_validate_transform_reports_the_dtype_of_an_array(function, size):
    real = re.escape('Transform must have real numbers.')
    for array in (np.eye(size, dtype=bool), np.eye(size, dtype=complex), np.eye(size).astype(str)):
        with pytest.raises(TypeError, match=real):
            function(array)
        with pytest.raises(TypeError, match=real):
            function(array.tolist())
    huge = np.eye(size, dtype=int).tolist()
    huge[0][0] = 2**64
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        function(huge)


class ArrayRaises:
    """Object whose conversion to an array fails."""

    def __array__(self, dtype=None, copy=None):
        """Refuse to convert."""
        msg = 'no array'
        raise TypeError(msg)


@pytest.mark.parametrize('function', [validate_transform3x3, validate_transform4x4])
@pytest.mark.parametrize(
    'transform', ['abc', b'abc', None, True, 1j, object(), {}, {1, 2}, len, ArrayRaises()]
)
def test_validate_transform_rejects_what_is_not_array_like(function, transform):
    with pytest.raises(TypeError, match='Input transform must be one of:'):
        function(transform)


def test_validate_transform4x4_rejects_non_finite_values():
    with pytest.raises(ValueError, match=re.escape('Transform must have finite values.')):
        validate_transform4x4(np.full((4, 4), np.nan))
    assert np.isnan(validate_transform4x4(np.full((4, 4), np.nan), must_be_finite=False)).all()


def test_validate_transform3x3_reports_non_finite_values():
    with pytest.raises(ValueError, match=re.escape('Transform must have finite values.')):
        validate_transform3x3(np.full((3, 3), np.nan))


def test_validate_transform3x3_accepts_non_finite_values_when_allowed():
    assert np.isnan(validate_transform3x3(np.full((3, 3), np.nan), must_be_finite=False)).all()


def test_validate_transform_error_reports_the_name():
    with pytest.raises(
        ValueError, match=re.escape('_input must have shape (3, 3) or (4, 4). Got shape (2, 2)')
    ):
        validate_transform4x4(np.eye(2), name='_input')
    with pytest.raises(ValueError, match='_input must have finite values'):
        validate_transform4x4(np.full((4, 4), np.nan), name='_input')


@pytest.mark.parametrize('function', [validate_transform3x3, validate_transform4x4])
def test_validate_transform_rejects_a_non_string_name(function):
    with pytest.raises(TypeError, match="Name must be an instance of <class 'str'>"):
        function(np.eye(3), name=1)


# --- validate_dimensionality ---


@pytest.mark.parametrize(
    'dimensionality',
    [2, 2.0, np.int64(2), '2D', [2], np.array(2)],
    ids=['int', 'float', 'int64', 'alias', 'list', '0d-array'],
)
def test_validate_dimensionality_returns_a_python_int(dimensionality):
    out = validate_dimensionality(dimensionality)
    assert type(out) is int
    assert out == 2


def test_validate_dimensionality_without_reshape_rejects_a_1d_array():
    with pytest.raises(ValueError, match=re.escape('must have shape ().')):
        validate_dimensionality([1], reshape=False)


def test_validate_dimensionality_rejects_a_lowercase_alias():
    with pytest.raises(ValueError, match=r"Dimensionality must be 0, .* or '3D'. Got '1d'"):
        validate_dimensionality('1d')


def test_validate_dimensionality_rejects_an_out_of_range_alias():
    with pytest.raises(ValueError, match=r"Dimensionality must be 0, .* or '3D'. Got '4D'"):
        validate_dimensionality('4D')


@pytest.mark.parametrize(
    ('dimensionality', 'match'),
    [
        (2.5, "Dimensionality must be 0, .* or '3D'. Got 2.5"),
        (-0.5, "Dimensionality must be 0, .* or '3D'. Got -0.5"),
        (np.nan, "Dimensionality must be 0, .* or '3D'. Got nan"),
    ],
)
def test_validate_dimensionality_rejects_non_integers(dimensionality, match):
    with pytest.raises(ValueError, match=match):
        validate_dimensionality(dimensionality)


def test_validate_dimensionality_rejects_a_boolean():
    with pytest.raises(TypeError, match='Dimensionality must have real numbers'):
        validate_dimensionality(True)


# --- check functions ---


def test_check_subdtype_accepts_dtype_names_and_objects():
    check_subdtype('uint8', np.integer)
    check_subdtype(np.dtype('float32'), 'float32')
    with pytest.raises(
        TypeError, match=r'_input must have a dtype that is a subtype of .* Got dtype uint8'
    ):
        check_subdtype('uint8', np.floating, name='_input')


@pytest.mark.parametrize('dtype', [np.uint8, np.int16, np.float16, np.longlong])
def test_check_real_accepts_every_integer_and_floating_dtype(dtype):
    array = np.zeros(2, dtype=dtype)
    assert check_real(array) is array


@pytest.mark.parametrize(
    ('dtype', 'floating', 'integer', 'real'),
    [
        (np.float64, True, False, True),
        (np.float32, True, False, True),
        (np.float16, True, False, True),
        (np.longdouble, False, False, False),
        (np.int8, False, True, True),
        (np.uint64, False, True, True),
        (np.longlong, False, True, True),
        (np.bool_, False, False, False),
        (np.complex64, False, False, False),
        (np.complex128, False, False, False),
        ('m8[s]', False, False, False),
        (np.str_, False, False, False),
        (object, False, False, False),
    ],
)
def test_dtype_predicates(dtype, floating, integer, real):
    """Each dtype predicate accepts exactly the dtypes of the type it narrows to."""
    array = np.zeros(2, dtype=dtype)
    assert _is_floating(array) is floating
    assert _is_integer(array) is integer
    assert _is_real(array) is real


@pytest.mark.parametrize('shape', [(), (2,), (2, 2), (2, 2, 2)])
def test_rank_predicate(shape):
    """The rank predicate accepts exactly the array's number of dimensions."""
    array = np.zeros(shape)
    for ndim in range(4):
        assert _is_ndim(array, ndim) is (ndim == len(shape))


def test_check_finite_rejects_a_single_non_finite_element():
    with pytest.raises(ValueError, match='_input must have finite values'):
        check_finite([1, np.nan, 2], name='_input')


def test_check_integer_strict_requires_an_integer_dtype():
    check_integer(np.array([1, 2]), strict=True)
    with pytest.raises(TypeError, match='must have a dtype that is a subtype of'):
        check_integer([1.0], strict=True)


def test_check_integer_strict_error_reports_the_name():
    with pytest.raises(TypeError, match='_input must have a dtype that is a subtype of'):
        check_integer([1.0], strict=True, name='_input')


def test_check_nonnegative_error_reports_the_name():
    with pytest.raises(ValueError, match='_input values must all be greater than or equal to 0'):
        check_nonnegative(-1, name='_input')


@pytest.mark.parametrize('check', [check_greater_than, check_less_than])
def test_check_comparison_rejects_an_invalid_value(check):
    with pytest.raises(ValueError, match=re.escape('Value must have shape (). Got shape (1,)')):
        check([1], [1])
    with pytest.raises(TypeError, match=re.escape('Value must have real numbers.')):
        check([1], 'a')


def test_check_range_rejects_an_unsorted_range():
    with pytest.raises(ValueError, match='Range with 2 elements must be sorted in ascending'):
        check_range([1], rng=[1, 0])


@pytest.mark.parametrize('rng', [[1], [1, 2, 3]])
def test_check_range_rejects_a_range_without_two_elements(rng):
    with pytest.raises(ValueError, match=r'Range must have shape \(2,\)\. Got shape .* instead\.'):
        check_range([1], rng=rng)


def test_check_range_accepts_open_intervals():
    check_range([1e300], [0, np.inf])
    check_range([-1e300], [-np.inf, 0])


def test_check_shape_wildcard_matches_any_size():
    check_shape(np.zeros((4, 3)), (-1, 3))
    check_shape(np.zeros((0, 3)), (-1, 3))
    match = 'Array must have shape (N, 2). Got shape (4, 3) instead.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check_shape(np.zeros((4, 3)), (-1, 2))


@pytest.mark.parametrize(
    ('shape', 'error_type', 'match'),
    [
        ((1.5,), TypeError, 'Shape must be an integer or a tuple'),
        ((-2,), ValueError, 'Shape values must all be greater than or equal to -1'),
        ('abc', TypeError, 'Shape must be an integer or a tuple'),
        (None, TypeError, '`None` is not a valid shape'),
    ],
    ids=['float', 'negative', 'string', 'none'],
)
def test_check_shape_rejects_an_invalid_shape(shape, error_type, match):
    with pytest.raises(error_type, match=match):
        check_shape([1], shape)


def test_check_ndim_rejects_a_non_integer_ndim():
    with pytest.raises(TypeError, match='ndim must be an integer or a sequence of integers'):
        check_ndim([[1]], 1.5)


def test_check_sorted_validates_the_axis():
    check_sorted([[1, 2]], axis=0.0)
    with pytest.raises(ValueError, match=re.escape('Axis must have integer-like values.')):
        check_sorted([[1, 2]], axis=1.5)
    with pytest.raises(TypeError, match='Axis must be an instance of'):
        check_sorted([[1, 2]], axis='a')


@pytest.mark.parametrize('num', [np.float64(1), np.int8(1), True, 1 + 1j])
def test_check_number_accepts_every_number(num):
    assert check_number(num) is num


def test_check_number_rejects_a_string():
    with pytest.raises(
        TypeError, match=re.escape("must be an instance of <class 'numbers.Number'>")
    ):
        check_number('1')


def test_check_sequence_rejects_a_generator():
    with pytest.raises(
        TypeError, match=re.escape("must be an instance of <class 'collections.abc.Sequence'>")
    ):
        check_sequence(x for x in [1])


@pytest.mark.parametrize(
    ('obj', 'classinfo'),
    [(None, int | None), (1, Optional[int]), ('a', Union[int, str])],  # noqa: UP007, UP045
    ids=['pep604-none', 'optional', 'union'],
)
def test_check_instance_accepts_union_types(obj, classinfo):
    assert check_instance(obj, classinfo) is obj


def test_check_instance_rejects_when_no_type_in_the_tuple_matches():
    with pytest.raises(TypeError, match=r'Object must be an instance of .* or '):
        check_instance(0.0, (int, str))


def test_check_instance_exact_type_from_a_tuple():
    check_instance(0, (int, str), allow_subclass=False)
    with pytest.raises(TypeError, match=r'must have type .* or '):
        check_instance(True, (int, str), allow_subclass=False)


def test_check_iterable_items_rejects_a_non_iterable():
    match = "_input must be an instance of <class 'collections.abc.Iterable'>"
    with pytest.raises(TypeError, match=match):
        check_iterable_items(1, int, name='_input')


def test_check_iterable_items_exact_type():
    match = "All items of Iterable must have type <class 'int'>. Got <class 'bool'> instead."
    with pytest.raises(TypeError, match=re.escape(match)):
        check_iterable_items([True], int, allow_subclass=False)


def test_check_contains_qualifier_depends_on_the_container():
    with pytest.raises(ValueError, match=re.escape('Input must be 1 or 2. Got 3 instead.')):
        check_contains((1, 2), must_contain=3)
    with pytest.raises(ValueError, match=re.escape('Input must be in {1, 2}. Got 3 instead.')):
        check_contains({1, 2}, must_contain=3)


@pytest.mark.parametrize(
    'scalar', [1, 1.5, np.float64(1), np.int64(1), np.float32(1.0), np.True_, np.array(5)]
)
def test_check_length_allow_scalar_counts_a_scalar_as_length_one(scalar):
    check_length(scalar, allow_scalar=True, exact_length=1)
    with pytest.raises(ValueError, match='must have a length equal to 2'):
        check_length(scalar, allow_scalar=True, exact_length=2)


def test_check_length_rejects_a_scalar_without_allow_scalar():
    with pytest.raises(TypeError, match=r"Array must have a length. Got <class 'int'> instead."):
        check_length(1)
    with pytest.raises(TypeError, match='Array must have a length'):
        check_length(np.array(1), exact_length=1)


def test_check_length_keeps_an_error_of_the_length_itself():
    class Broken:
        """An object whose length raises."""

        def __len__(self):
            msg = 'the length is broken'
            raise TypeError(msg)

    with pytest.raises(TypeError, match='the length is broken'):
        check_length(Broken(), exact_length=1)


def test_check_length_must_be_1d_accepts_any_1d_length():
    check_length([1, 2, 3], must_be_1d=True)


def test_check_length_of_a_multidimensional_array_is_its_first_dimension():
    check_length(np.zeros((2, 5)), exact_length=2)
    with pytest.raises(ValueError, match='Got length 2 instead'):
        check_length(np.zeros((2, 5)), exact_length=5)


# --- optional dependencies ---

LAZY_NAMES = ('vtkMatrix3x3', 'vtkMatrix4x4', 'vtkTransform', 'Rotation')


@pytest.fixture
def unresolved_lazy_names():
    """Drop the cached optional names so that the next access resolves them again."""
    for name in LAZY_NAMES:
        _lazy_import.__dict__.pop(name, None)
    yield
    for name in LAZY_NAMES:
        _lazy_import.__dict__.pop(name, None)


def test_lazy_import_prefers_cvista_when_installed(monkeypatch):
    monkeypatch.delenv('PYVISTA_VTK_BACKEND', raising=False)
    monkeypatch.setattr(
        importlib.util, 'find_spec', lambda name: object() if name == 'cvista' else None
    )
    assert _lazy_import._vtk_root() == 'cvista'
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: None)
    assert _lazy_import._vtk_root() == 'vtkmodules'


def test_lazy_import_placeholder_when_the_vtk_backend_is_missing(
    monkeypatch, unresolved_lazy_names
):
    monkeypatch.setenv('PYVISTA_VTK_BACKEND', 'a_backend_that_is_not_installed')
    placeholder = _lazy_import.vtkMatrix4x4
    assert placeholder.__name__ == 'vtkMatrix4x4'
    assert not isinstance(np.eye(4), placeholder)
    # Arrays still validate without VTK, and anything else gets the usual error
    assert np.array_equal(validate_transform4x4(np.eye(4)), np.eye(4))
    with pytest.raises(TypeError, match='Input transform must be one of'):
        validate_transform4x4('abc')


class ArrayLike:
    """An object NumPy converts through the array protocol, of no type this package knows."""

    def __array__(self, dtype=None, copy=None):
        """Return the identity matrix this object stands for."""
        return np.eye(3)


@pytest.mark.parametrize(
    'make',
    [lambda: np.eye(3), lambda: np.eye(3).tolist(), ArrayLike, lambda: memoryview(np.eye(3))],
    ids=['ndarray', 'list', 'array-protocol', 'memoryview'],
)
@pytest.mark.parametrize(
    'function', [validate_transform4x4, validate_transform3x3, validate_rotation]
)
def test_array_input_does_not_resolve_optional_dependencies(function, make, unresolved_lazy_names):
    function(make())
    assert not any(name in vars(_lazy_import) for name in LAZY_NAMES)


@pytest.mark.parametrize(
    'array',
    [
        [3, 1, 2],
        (0.5, 1.5),
        np.array([[1, 2], [3, 4]]),
        ['a', 'b'],
        [0.0, np.nan],
        [1, 1.5],
        [0.1 + 0.2, 0.3],
        [],
        [7],
        5,
        np.array(5.0),
    ],
    ids=repr,
)
def test_check_unique(array):
    assert check_unique(array) is array


@pytest.mark.parametrize(
    'array',
    [
        [1, 2, 1],
        [0.5, 0.5],
        np.array([[1, 2], [3, 1]]),
        ['a', 'b', 'a'],
        [1, 1.0],
        [0.0, -0.0],
        [np.inf, np.inf],
        [True, True],
        [0.0, np.nan, np.nan],
        np.array([np.nan, 1.0, np.nan], dtype=np.float32),
        [complex(np.nan, 0), complex(np.nan, 0)],
    ],
    ids=repr,
)
def test_check_unique_raises(array):
    with pytest.raises(
        ValueError, match=r'^Array must not contain duplicate values\. Got .* more than once\.$'
    ):
        check_unique(array)
    with pytest.raises(
        ValueError,
        match=r'^Coordinates must not contain duplicate values\. Got .* more than once\.$',
    ):
        check_unique(array, name='Coordinates')


@pytest.mark.parametrize(
    'array',
    [
        [0.0, np.nan, np.nan],
        np.array([np.nan, 1.0, np.nan], dtype=np.float32),
        np.array([np.nan, np.nan], dtype=np.float16),
        [complex(np.nan, 0), complex(np.nan, 0)],
    ],
    ids=repr,
)
def test_check_unique_equal_nan(array):
    assert check_unique(array, equal_nan=False) is array
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        check_unique(array, equal_nan=True)


def test_check_unique_equal_nan_keeps_other_duplicates():
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        check_unique([1.0, np.nan, 1.0], equal_nan=False)


def _unique_cases():
    """Return arrays of many dtypes, with and without duplicates and NaN."""
    rng = np.random.default_rng(0)
    distinct = rng.permutation(12)
    repeated = rng.integers(0, 4, 12)
    cases = {}
    for label, values in (('distinct', distinct), ('repeated', repeated)):
        for dtype in ('int8', 'uint64', 'float16', 'float64', 'complex128', 'U3', 'S3', '>i4'):
            cases[f'{label}-{dtype}'] = values.astype(dtype)
        cases[f'{label}-bool'] = values[:2].astype(bool)
        cases[f'{label}-2d'] = values.reshape(3, 4).astype(float)
        if hasattr(np.dtypes, 'StringDType'):
            cases[f'{label}-StringDType'] = values.astype(str).astype(np.dtypes.StringDType())
        for dtype in ('float32', 'complex64'):
            one_nan = values.astype(dtype)
            one_nan[0] = np.nan
            two_nan = one_nan.copy()
            two_nan[-1] = np.nan
            cases[f'{label}-{dtype}-one-nan'] = one_nan
            cases[f'{label}-{dtype}-two-nan'] = two_nan
    cases['distinct-words'] = np.array(['ab', 'a', 'b', 'abc', ''])
    cases['repeated-words'] = np.array(['ab', 'a', 'b', 'abc', 'a'])
    cases['signed-zeros'] = np.array([0.0, -0.0])
    cases['infinities'] = np.array([np.inf, -np.inf, np.inf])
    cases['empty'] = np.array([])
    cases['empty-str'] = np.array([], dtype='U1')
    cases['scalar'] = np.array(1.5)
    return cases


_UNIQUE_CASES = _unique_cases()


@pytest.mark.parametrize('equal_nan', [True, False])
@pytest.mark.parametrize('array', _UNIQUE_CASES.values(), ids=_UNIQUE_CASES)
def test_check_unique_matches_numpy_unique(array, equal_nan):
    duplicated = np.unique(array, equal_nan=equal_nan).size != array.size
    if duplicated:
        with pytest.raises(ValueError, match='must not contain duplicate values'):
            check_unique(array, equal_nan=equal_nan)
    else:
        assert check_unique(array, equal_nan=equal_nan) is array


@pytest.mark.parametrize(
    ('validator', 'value', 'kwargs'),
    [
        (validate_array, (1, 2, 2), {'to_tuple': True}),
        (validate_array, [0.5, 0.5], {'to_list': True}),
        (validate_array3, 2.5, {'broadcast': True, 'to_tuple': True}),
        (validate_array, 2.5, {'broadcast_to': (2,), 'dtype_out': int, 'to_list': True}),
    ],
)
def test_must_be_unique_small_input(validator, value, kwargs):
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        validator(value, must_be_unique=True, **kwargs)


def test_must_be_unique_small_input_passes():
    assert validate_array((1, 2, 3), must_be_unique=True, to_tuple=True) == (1, 2, 3)


def test_validate_array_must_be_unique():
    assert validate_array([3.0, 1.0, 2.0], must_be_unique=True).tolist() == [3.0, 1.0, 2.0]
    assert validate_arrayN((0, 1, 2), must_be_unique=True, to_tuple=True) == (0, 1, 2)
    assert validate_array([1, 1], must_be_unique=False).tolist() == [1, 1]
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        validate_array([np.nan, np.nan], must_be_unique=True, must_be_finite=False)
    with pytest.raises(
        ValueError, match=r'^x must not contain duplicate values\. Got 1\.0 more than once\.$'
    ):
        validate_array([1.0, 2.0, 1.0], must_be_unique=True, name='x')
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        validate_arrayN([0, 1, 1], must_be_unique=True)
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        validate_array3(1.0, broadcast=True, must_be_unique=True)


HUGE = 2**70


@pytest.mark.parametrize('number', [HUGE, -HUGE, 2**64, -(2**63) - 1])
def test_huge_int_passes_checks_unchanged(number):
    assert check_finite(number) is number
    assert check_integer(number) is number
    assert check_real(number) is number
    assert check_range(number, [-np.inf, np.inf]) is number
    assert validate_number(number) == number
    assert type(validate_number(number)) is int
    assert validate_array(number, to_tuple=True) == number
    assert validate_array3(number, broadcast=True, to_tuple=True) == (number,) * 3
    assert validate_array3(number, broadcast=True, to_list=True) == [number] * 3
    assert validate_number(number, dtype_out=float) == float(number)


def test_huge_int_fails_value_checks_with_value_error():
    with pytest.raises(ValueError, match='must all be greater than 1'):
        check_greater_than(-HUGE, 1)
    with pytest.raises(ValueError, match='must all be less than 1'):
        check_less_than(HUGE, 1)
    with pytest.raises(ValueError, match='must all be greater than or equal to 0'):
        check_nonnegative(-HUGE)
    with pytest.raises(ValueError, match='must all be greater than or equal to 1'):
        validate_number(-HUGE, must_be_in_range=[1, np.inf])
    with pytest.raises(ValueError, match='must all be less than or equal to'):
        validate_arrayN_unsigned(HUGE)
    with pytest.raises(ValueError, match='must all be greater than 1'):
        check_greater_than(1, HUGE)
    with pytest.raises(ValueError, match=f"Dimensionality must be 0, .* or '3D'. Got {HUGE}"):
        validate_dimensionality(HUGE)


@pytest.mark.parametrize(
    'kwargs',
    [{}, {'dtype_out': int}, {'dtype_out': np.uint8}, {'to_list': True, 'dtype_out': np.int64}],
)
def test_huge_int_cannot_be_an_integer_array(kwargs):
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        validate_array(HUGE, **kwargs)


@pytest.mark.parametrize('number', [2**63, 2**64 - 1, 2**64, 10**30, -(10**30), -(2**63) - 1])
@pytest.mark.parametrize('kwargs', [{}, {'must_be_integer': True}, {'must_be_finite': False}])
def test_int_beyond_int64_keeps_its_value_as_python_int(number, kwargs):
    assert validate_number(number, dtype_out=int, **kwargs) == number
    assert validate_array(number, dtype_out=int, to_list=True, **kwargs) == number
    assert validate_array3(number, broadcast=True, dtype_out=int, to_tuple=True) == (number,) * 3


@pytest.mark.parametrize(('number', 'passes'), [(2**63, True), (10**30, True), (-(10**30), False)])
def test_int_beyond_int64_is_range_checked_with_dtype_out_int(number, passes):
    kwargs = {'dtype_out': int, 'must_be_integer': True, 'must_be_in_range': [1, np.inf]}
    if passes:
        assert validate_number(number, **kwargs) == number
    else:
        with pytest.raises(ValueError, match='must all be greater than or equal to 1'):
            validate_number(number, **kwargs)


@pytest.mark.parametrize('array', [[2**63], np.array([1, 2**64 - 1], dtype=np.uint64)])
@pytest.mark.parametrize('dtype_out', [int, np.int64, np.int8])
def test_unsigned_beyond_signed_dtype_out_raises(array, dtype_out):
    match = 'x values must all be less than or equal to .* to have dtype int'
    with pytest.raises(ValueError, match=match):
        validate_array(array, dtype_out=dtype_out, name='x')


@pytest.mark.parametrize(
    ('unsigned', 'signed', 'limit'),
    [(np.uint8, np.int8, 127), (np.uint16, np.int16, 32767), (np.uint64, np.int64, 2**63 - 1)],
)
def test_unsigned_to_signed_dtype_out_at_the_limit(unsigned, signed, limit):
    out = validate_array(np.array([1, limit], dtype=unsigned), dtype_out=signed)
    assert out.dtype == np.dtype(signed)
    assert out.tolist() == [1, limit]
    match = f'x values must all be less than or equal to {limit} to have dtype {signed.__name__}.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_array(np.array([1, limit + 1], dtype=unsigned), dtype_out=signed, name='x')


def test_unsigned_to_signed_dtype_out_without_values():
    empty = validate_array(np.array([], dtype=np.uint8), dtype_out=np.int8)
    assert empty.dtype == np.int8
    assert empty.size == 0
    masked = np.ma.masked_array(np.array([1, 200], dtype=np.uint8), mask=[True, True])
    assert validate_array(masked, dtype_out=np.int8).dtype == np.int8


@pytest.mark.parametrize('dtype_out', [float, np.uint8, np.uint64])
def test_unsigned_to_other_dtype_out_is_cast(dtype_out):
    out = validate_array(np.array([1, 2], dtype=np.uint8), dtype_out=dtype_out)
    assert out.dtype == np.dtype(dtype_out)
    assert out.tolist() == [1, 2]


@pytest.mark.parametrize(
    'dtype_out', [np.int64, np.dtype(np.int64), np.dtype(int), 'int64', 'int']
)
def test_only_builtin_int_keeps_an_int_beyond_int64(dtype_out):
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        validate_array(HUGE, dtype_out=dtype_out, to_list=True)
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        validate_number(HUGE, dtype_out=dtype_out)


@pytest.mark.parametrize('value', [2**63, 2**64 - 1])
def test_sequence_of_unsigned_beyond_int64_keeps_its_values(value):
    assert validate_array([value], dtype_out=int, to_list=True) == [value]
    assert validate_array([value, value], dtype_out=int, to_tuple=True) == (value, value)


def test_unsigned_within_signed_dtype_out_is_cast():
    out = validate_array(np.array([1, 2], dtype=np.uint64), dtype_out=int)
    assert out.dtype == np.dtype(int)
    assert out.tolist() == [1, 2]
    assert validate_array(np.uint64(2**63), dtype_out=int, to_list=True) == 2**63
    as_float = validate_array(np.array([2**63], dtype=np.uint64), dtype_out=float)
    assert as_float.tolist() == [2.0**63]


@pytest.mark.parametrize('value', [10**400, [HUGE, 1], (HUGE,)])
def test_huge_int_beyond_float_or_in_a_sequence_is_rejected(value):
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        validate_array(value, to_list=True)


@pytest.mark.parametrize(
    ('shape', 'reshape_to'),
    [
        ((3,), -1),
        ((3,), 3),
        ((3,), (3,)),
        ((3,), (-1,)),
        ((2, 3), (-1, 3)),
        ((2, 3), (2, -1)),
        ((2, 3), (2, 3)),
        ((0,), -1),
        ((0, 3), (-1, 3)),
        ((), ()),
    ],
)
def test_reshape_to_the_same_shape_returns_the_input(shape, reshape_to):
    array = np.zeros(shape)
    assert validate_array(array, reshape_to=reshape_to) is array


@pytest.mark.parametrize(
    ('shape', 'reshape_to', 'expected'),
    [
        ((3,), (1, 3), (1, 3)),
        ((1, 3), -1, (3,)),
        ((2, 3), (3, -1), (3, 2)),
        ((2, 3), (-1, 2), (3, 2)),
        ((6,), (2, -1), (2, 3)),
        ((1,), (), ()),
    ],
)
def test_reshape_to_another_shape_returns_a_view(shape, reshape_to, expected):
    array = np.zeros(shape)
    result = validate_array(array, reshape_to=reshape_to)
    assert result.shape == expected
    assert result is not array
    assert np.shares_memory(result, array)


@pytest.mark.parametrize(('shape', 'reshape_to'), [((2, 0), (-1, 0)), ((2, 3), (-1, -1))])
def test_reshape_to_an_ambiguous_shape_raises(shape, reshape_to):
    with pytest.raises(ValueError, match=r'reshape|unknown dimension'):
        validate_array(np.zeros(shape), reshape_to=reshape_to)


def test_family_validators_return_an_array_of_the_right_shape_itself():
    vector, points, number = np.zeros(3), np.zeros((4, 3)), np.array(1.5)
    assert validate_array3(vector) is vector
    assert validate_arrayN(vector) is vector
    assert validate_arrayNx3(points) is points
    assert validate_number(number, to_list=False) is number
    assert validate_array3((1.0, 2.0, 3.0)).base is None


INTEGER_DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]


@pytest.mark.parametrize('dtype_out', INTEGER_DTYPES)
@pytest.mark.parametrize('as_array', [False, True])
def test_dtype_out_keeps_the_limits_of_an_integer_dtype(dtype_out, as_array):
    info = np.iinfo(dtype_out)
    limits = [info.min, info.max]
    out = validate_array(
        np.array(limits, dtype=dtype_out) if as_array else limits, dtype_out=dtype_out
    )
    assert out.dtype == dtype_out
    assert out.tolist() == limits


BEYOND = [
    (np.int8, [128], 'less than or equal to 127'),
    (np.int8, [-129], 'greater than or equal to -128'),
    (np.int8, np.array([128.0]), 'less than or equal to 127'),
    (np.int8, np.array([-129.0], dtype=np.float32), 'greater than or equal to -128'),
    (np.uint8, [-1], 'greater than or equal to 0'),
    (np.uint8, [256.5], 'less than or equal to 255'),
    (np.uint8, np.array([-1], dtype=np.int8), 'greater than or equal to 0'),
    (np.int16, np.array([40000], dtype=np.uint16), 'less than or equal to 32767'),
    (np.int32, [2**31], 'less than or equal to 2147483647'),
    (np.int32, [-(2.0**31) - 1], 'greater than or equal to -2147483648'),
    (np.uint32, np.array([2**32]), 'less than or equal to 4294967295'),
    (np.int64, [2.0**63], 'less than or equal to 9223372036854775807'),
    (np.int64, [-(2.0**64)], 'greater than or equal to -9223372036854775808'),
    (np.int64, np.array([2**63], dtype=np.uint64), 'less than or equal to 9223372036854775807'),
    (np.uint64, [2.0**64], 'less than or equal to 18446744073709551615'),
    (np.uint64, [-1], 'greater than or equal to 0'),
    (int, [1e300], f'less than or equal to {np.iinfo(int).max}'),
]


@pytest.mark.parametrize(('dtype_out', 'values', 'limit'), BEYOND)
def test_dtype_out_rejects_values_beyond_an_integer_dtype(dtype_out, values, limit):
    match = f'x values must all be {limit} to have dtype {np.dtype(dtype_out).name}.'
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_array(values, dtype_out=dtype_out, name='x')
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_array(values, dtype_out=dtype_out, to_list=True, name='x')


@pytest.mark.parametrize('dtype_out', [int, np.int8, np.uint64])
def test_dtype_out_integer_rejects_fractions_and_nan(dtype_out):
    assert validate_array([0.0, 1.0, 127.0], dtype_out=dtype_out).tolist() == [0, 1, 127]
    match = 'x values must all be integers to have dtype'
    for values in ([0.0, 1.9], np.array([127.5]), np.ma.masked_array([1.5, 2.0])):
        with pytest.raises(ValueError, match=match):
            validate_array(values, dtype_out=dtype_out, name='x')
        with pytest.raises(ValueError, match=match):
            validate_array(values, dtype_out=dtype_out, to_tuple=True, name='x')
    with pytest.raises(ValueError, match=match):
        validate_number(1.5, dtype_out=dtype_out, name='x')
    masked = np.ma.masked_array([1.5, 2.0], mask=[True, False])
    assert validate_array(masked, dtype_out=dtype_out)[1] == 2
    match = 'x values must not be NaN to have dtype'
    with pytest.raises(ValueError, match=match):
        validate_array([1.0, np.nan], dtype_out=dtype_out, must_be_finite=False, name='x')
    with pytest.raises(ValueError, match='x values must all be less than or equal to'):
        validate_array([np.inf], dtype_out=dtype_out, must_be_finite=False, name='x')


CHANGED_BY_THE_CAST = [
    (np.int8, np.array([1.5]), 'x values must all be integers to have dtype int8.'),
    (np.int8, np.array([300.0]), 'less than or equal to 127 to have dtype int8.'),
    (np.uint64, np.array([-1]), 'greater than or equal to 0 to have dtype uint64.'),
    (np.int64, np.array([np.nan]), 'x values must not be NaN to have dtype int64.'),
    (np.int64, np.array([2.0**63]), 'less than or equal to 9223372036854775807'),
    (np.uint64, np.array([2.0**64]), 'less than or equal to 18446744073709551615'),
    (np.int64, np.ma.masked_array([2.0**63, 1.0]), 'less than or equal to 9223372036854775807'),
    (int, np.array([1.5, 2.0], dtype='>f8'), 'x values must all be integers to have dtype'),
    (np.int8, np.array([300, 1], dtype='>u2'), 'less than or equal to 127 to have dtype int8.'),
    ('>i4', [1.5, 2.0], 'x values must all be integers to have dtype int32.'),
    ('>i2', [70000], 'less than or equal to 32767 to have dtype int16.'),
    (np.int8, np.array([-128.5], dtype=np.float16), 'x values must all be integers'),
]


@pytest.fixture(params=[True, False])
def same_value_module(request, monkeypatch):
    from pyvista_validation import validate as module

    monkeypatch.setattr(module, '_SAME_VALUE', request.param and module._SAME_VALUE)
    return module


@pytest.mark.parametrize(('dtype_out', 'values', 'message'), CHANGED_BY_THE_CAST)
def test_dtype_out_rejects_any_value_the_cast_would_change(
    dtype_out, values, message, same_value_module
):
    with pytest.raises(ValueError, match=re.escape(message)):
        same_value_module.validate_array(
            values, dtype_out=dtype_out, must_be_finite=False, name='x'
        )


UNCHANGED_BY_THE_CAST = [
    (np.int8, np.array([1.0, 2.0])),
    (np.uint16, np.array([300])),
    (np.int32, np.array([40000.0], dtype=np.float16)),
    ('>i2', np.array([1.0, 2.0], dtype='>f8')),
    (np.int64, np.array([-(2.0**63), -0.0])),
    (np.uint8, np.ma.masked_array([1.5, 2.0], mask=[True, False])),
    (np.int8, np.ma.masked_array([1.5], mask=[True])),
    (np.int8, np.array([])),
]


@pytest.mark.parametrize(('dtype_out', 'values'), UNCHANGED_BY_THE_CAST)
def test_dtype_out_keeps_values_the_cast_does_not_change(dtype_out, values, same_value_module):
    out = same_value_module.validate_array(values, dtype_out=dtype_out)
    assert out.dtype == np.dtype(dtype_out)
    assert np.ma.allequal(out, values)


def test_must_be_integer_checks_masked_values_with_an_integer_dtype_out():
    masked = np.ma.masked_array([1.5, 2.0], mask=[True, False])
    for dtype_out in (None, int):
        with pytest.raises(ValueError, match=re.escape('x must have integer-like values.')):
            validate_array(masked, must_be_integer=True, dtype_out=dtype_out, name='x')


def test_must_be_integer_with_an_integer_dtype_out(same_value_module):
    module = same_value_module
    kwargs = {'must_be_integer': True, 'name': 'x'}
    out = module.validate_array(np.array([1.0, 2.0]), dtype_out=np.int8, **kwargs)
    assert out.dtype == np.int8
    assert out.tolist() == [1, 2]
    assert module.validate_array((1.0, 2.0), dtype_out=int, to_tuple=True, **kwargs) == (1, 2)
    exact = module.validate_array([2**63 + 1, 5], dtype_out=np.uint64, **kwargs)
    assert exact.tolist() == [2**63 + 1, 5]
    match = 'x must have integer-like values.'
    with pytest.raises(ValueError, match=match):
        module.validate_array([1.5, 2.0], dtype_out=int, **kwargs)
    with pytest.raises(ValueError, match=match):
        module.validate_array([1.5, 2.0], dtype_out=int, must_be_in_range=[5, 6], **kwargs)
    with pytest.raises(ValueError, match=match):
        module.validate_array(np.array([1.5, 2.0], dtype='>f8'), dtype_out=int, **kwargs)
    with pytest.raises(ValueError, match=match):
        module.validate_array([1.5, 2.0], dtype_out='>i4', **kwargs)
    with pytest.raises(ValueError, match='less than or equal to 127 to have dtype int8'):
        module.validate_array([300.0], dtype_out=np.int8, **kwargs)
    with pytest.raises(
        ValueError, match=re.escape('x values must all be less than or equal to 6.')
    ):
        module.validate_array([300.0], dtype_out=np.int8, must_be_in_range=[5, 6], **kwargs)


ROUNDED_BY_FLOAT64 = [
    (np.int64, [2**53 + 1, 1.0], [2**53 + 1, 1]),
    (np.int64, (256, 1.0, 2**53 + 1), [256, 1, 2**53 + 1]),
    (np.int64, [-(2**53) - 1, -0.0, np.float32(2.0)], [-(2**53) - 1, 0, 2]),
    ('>u8', [[2**53 + 1], [2147483648], [2.0**63]], [[2**53 + 1], [2147483648], [2**63]]),
    ('i8', [[3.0, True], [2**63 - 1, 7]], [[3, 1], [2**63 - 1, 7]]),
    ('>i8', [2**63 - 1, 1.0], [2**63 - 1, 1]),
    ('u8', (2**64 - 1, 4294967295, 1.0), [2**64 - 1, 4294967295, 1]),
    (np.int64, [np.uint64(2**53 + 1), -1], [2**53 + 1, -1]),
    (np.int64, [2**53, 1.0], [2**53, 1]),
    (np.int64, [1, 2.0**60], [1, 2**60]),
    (np.int64, [1.0, 2**53 + 1], [1, 2**53 + 1]),
    (np.int64, (1.0, 2**63 - 1), [1, 2**63 - 1]),
    (np.int64, [np.array(2**53 + 1), np.array(1.0)], [2**53 + 1, 1]),
]


@pytest.mark.parametrize(('dtype_out', 'values', 'expected'), ROUNDED_BY_FLOAT64)
def test_integer_dtype_out_keeps_integers_float64_rounds(
    dtype_out, values, expected, same_value_module
):
    out = same_value_module.validate_array(values, dtype_out=dtype_out)
    assert out.dtype == np.dtype(dtype_out)
    assert out.tolist() == expected
    listed = same_value_module.validate_array(values, dtype_out=dtype_out, to_list=True)
    assert listed == expected
    assert all(type(item) is int for item in np.array(listed, dtype=object).flat)
    tupled = same_value_module.validate_array(values, dtype_out=dtype_out, to_tuple=True)
    assert np.array(tupled, dtype=object).tolist() == expected


REJECTED_BESIDE_ROUNDED_INTEGERS = [
    ('i8', [2**53 + 1, 1.5], 'x values must all be integers to have dtype int64.'),
    ('i8', [np.array(2.0**63), 1.0], 'less than or equal to 9223372036854775807 to have'),
    ('u8', [np.float64(2.0**64), 1.0], 'less than or equal to 18446744073709551615 to have'),
    ('>i8', [2**63 + 1, -1], 'less than or equal to 9223372036854775807 to have dtype int64.'),
    ('i8', [2**63 - 1, 1.5], 'to have dtype int64.'),
    ('i8', [2**63, 1.0], 'less than or equal to 9223372036854775807 to have dtype int64.'),
    ('i8', [[2**53 + 1], [-1e30]], 'greater than or equal to -9223372036854775808 to have'),
    ('i8', [2**63 - 1, np.inf], 'less than or equal to 9223372036854775807 to have'),
    ('i8', [2**63 - 1, -np.inf], 'greater than or equal to -9223372036854775808 to have'),
    ('i8', [2**53 + 1, np.nan], 'x values must not be NaN to have dtype int64.'),
    (np.int32, (2**53 + 1, 1.0), 'less than or equal to 2147483647 to have dtype int32.'),
]


@pytest.mark.parametrize(('dtype_out', 'values', 'message'), REJECTED_BESIDE_ROUNDED_INTEGERS)
@pytest.mark.parametrize('output', [{}, {'to_list': True}, {'to_tuple': True}])
def test_integer_dtype_out_rejects_values_beside_integers_float64_rounds(
    dtype_out, values, message, output, same_value_module
):
    with pytest.raises(ValueError, match=re.escape(message)):
        same_value_module.validate_array(
            values, dtype_out=dtype_out, must_be_finite=False, name='x', **output
        )


def test_integers_float64_rounds_stay_exact_in_the_wrappers(same_value_module):
    module = same_value_module
    exact = module.validate_arrayN_unsigned([2**53 + 1, 1.0], dtype_out=np.int64)
    assert exact.tolist() == [2**53 + 1, 1]
    assert exact.flags.writeable
    kwargs = {'dtype_out': np.int64, 'must_be_integer': True}
    assert module.validate_array([2**53 + 1, 1.0], **kwargs).tolist() == [2**53 + 1, 1]
    reshaped = module.validate_array([2**53 + 1, 1.0], reshape_to=(2, 1), **kwargs)
    assert reshaped.tolist() == [[2**53 + 1], [1]]
    broadcast = module.validate_array([1.0, 2**53 + 1], broadcast_to=(2, 2), **kwargs)
    assert broadcast.tolist() == [[1, 2**53 + 1]] * 2
    assert broadcast.flags.writeable
    listed = module.validate_array([np.uint64(2**53 + 1), -1], dtype_out=int, to_list=True)
    assert listed == [2**53 + 1, -1]
    assert module.validate_array([2**53 + 1, 1.0], to_list=True) == [2.0**53, 1.0]
    for output, kind in (('to_list', list), ('to_tuple', tuple)):
        out = module.validate_array([2**53 + 1, 1.0], dtype_out=int, **{output: True})
        assert out == kind([2**53 + 1, 1])
        assert all(type(item) is int for item in out)
        with pytest.raises(ValueError, match='values must all be'):
            module.validate_array([2**63, 1.5], dtype_out=int, **{output: True})


PARITY_DTYPES = [*INTEGER_DTYPES, int, '>i2', '>u8', np.float16, np.float32, float, '>f4', bool]
PARITY_VALUES = [
    [0, 1], [-1, 5], [300], [70000], [2**31], [2**53 + 1], [2**63 - 1], [2**63], [2**64 - 1],
    [1.0, 2.0], [-0.0], [1.5], [0.1], [-3.0, 4], [1e10], [1e-50], [1e300], [np.nan], [np.inf],
    [-np.inf, 1.0], [True, False], [2**53 + 1, 1.0], [1.0, 2**53 + 1], [2**63 - 1, 1.0],
    [1.0, 2**63 - 1], [2**63, 1.0], [2**63 + 1, -1], [2**63 + 1, 5], [2**53 + 1, 1.5],
    [[1, 2], [3, 4]], [[1.0, 2**53 + 1], [2, 3]], [],
]  # fmt: skip


def numpy_cast(values, dtype):
    """Return what NumPy makes of values as a dtype, or None if an integer dtype changes any."""
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            out = np.array(values, dtype=dtype)
        except (OverflowError, ValueError):
            return None
    if out.dtype.kind in 'iu' and out.tolist() != np.array(values, dtype=object).tolist():
        return None
    return out


@pytest.mark.parametrize('dtype_out', PARITY_DTYPES)
@pytest.mark.parametrize('container', [list, tuple, np.array])
@pytest.mark.parametrize('values', PARITY_VALUES, ids=repr)
@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_dtype_out_returns_what_numpy_does(values, container, dtype_out, same_value_module):
    given = container(values)
    expected = numpy_cast(given, dtype_out)
    kwargs = {'dtype_out': dtype_out, 'must_be_finite': False, 'must_be_real': False}
    if expected is None:
        with pytest.raises(ValueError, match='to have dtype'):
            same_value_module.validate_array(given, **kwargs)
        return
    out = same_value_module.validate_array(given, **kwargs)
    assert out.dtype == expected.dtype
    np.testing.assert_array_equal(out, expected, strict=True)
    listed = same_value_module.validate_array(given, to_list=True, **kwargs)
    np.testing.assert_array_equal(np.array(listed, dtype=expected.dtype), expected)


@pytest.mark.skipif(
    not _SAME_VALUE,
    reason="NumPy has no casting='same_value', or it accepts 2**63 as int64",
)
@pytest.mark.parametrize('dtype_out', [t for t in PARITY_DTYPES if t is not bool])
@pytest.mark.parametrize('source', ['i1', 'u1', 'i2', 'u2', 'i4', 'u4', 'i8', 'u8', 'f4', 'f8'])
@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_dtype_out_follows_the_casting_rules_of_numpy(source, dtype_out, same_value_module):
    # NumPy does not check values when it casts to another byte order
    native = np.dtype(dtype_out).newbyteorder('=')
    casting = 'same_value' if native.kind in 'iu' else 'same_kind'
    for values in PARITY_VALUES:
        with np.errstate(all='ignore'):
            array = np.array(values, dtype=float if not values else None).astype(source)
        kwargs = {'dtype_out': dtype_out, 'must_be_finite': False}
        try:
            expected = array.astype(native, casting=casting).astype(dtype_out)
        except ValueError:
            with pytest.raises(ValueError, match='to have dtype'):
                same_value_module.validate_array(array, **kwargs)
        else:
            out = same_value_module.validate_array(array, **kwargs)
            assert out.dtype == expected.dtype
            np.testing.assert_array_equal(out, expected, strict=True)


def test_dtype_out_that_equals_another_object_is_not_taken_for_it():
    with pytest.raises(
        TypeError, match=r'dtype_out must be a dtype that an array can have\. Got True'
    ):
        validate_array([1.5], dtype_out=True)
    match = re.escape('less than or equal to 127 to have dtype int8.')
    with pytest.raises(ValueError, match=match):
        validate_array([1.5, 300], dtype_out=np.int8(1))
    match = re.escape('greater than or equal to 0 to have dtype uint8.')
    with pytest.raises(ValueError, match=match):
        validate_array([-1, 300.7], dtype_out=np.uint8(1))
    assert validate_array([1.0, 2.0], dtype_out=np.int8(1)).dtype == np.int8


@pytest.mark.skipif(np.__version__ < '2', reason='needs StringDType')
def test_dtype_out_that_has_no_hash():
    dtype = np.dtypes.StringDType(na_object=[])
    assert validate_array([1, 2], dtype_out=dtype).tolist() == ['1', '2']


def test_dtype_out_float_is_not_range_checked():
    assert validate_array([2**62 + 1], dtype_out=float).tolist() == [float(2**62)]
    assert validate_array(np.array([300]), dtype_out=np.float16).tolist() == [300.0]


MIXED_INTEGERS = [
    [2**63 + 1, -1],
    (2**64 - 1, -5),
    [[2**63 + 1, -1], [0, 5]],
    [np.uint64(2**63 + 1), -1],
]


@pytest.mark.parametrize('values', MIXED_INTEGERS)
@pytest.mark.parametrize('dtype_out', [None, int])
def test_integers_beyond_one_integer_dtype_stay_exact_in_a_sequence(values, dtype_out):
    expected = np.array(values, dtype=object).tolist()
    listed = validate_array(values, to_list=True, dtype_out=dtype_out)
    assert listed == expected
    assert all(type(item) is int for item in np.array(listed, dtype=object).flat)
    tupled = validate_array(values, to_tuple=True, dtype_out=dtype_out)
    assert np.array(tupled, dtype=object).tolist() == expected
    assert isinstance(tupled, tuple)


@pytest.mark.parametrize('broadcast_to', [(2, 2), (2, 3)])
def test_integers_beyond_one_integer_dtype_reshaped_then_broadcast(broadcast_to):
    huge = 2**63 + 1
    kwargs = {'reshape_to': (2, 1), 'broadcast_to': broadcast_to}
    expected = [[huge] * broadcast_to[1], [-1] * broadcast_to[1]]
    assert validate_array([huge, -1], to_list=True, **kwargs) == expected
    assert validate_array([huge, -1], to_tuple=True, **kwargs) == tuple(map(tuple, expected))
    unsigned = validate_array([huge, 5], dtype_out=np.uint64, **kwargs)
    assert unsigned.dtype == np.uint64
    assert unsigned.tolist() == [[huge] * broadcast_to[1], [5] * broadcast_to[1]]


def test_dtype_out_that_is_no_dtype():
    with pytest.raises(TypeError, match='dtype_out must be a dtype that an array can have'):
        validate_array([2.0**63], dtype_out=[1, 2])


def test_dtype_out_that_cannot_be_hashed():
    fields = [('a', 'i4')]
    assert validate_array([1.0, 2.0], dtype_out=fields).dtype == np.dtype(fields)


def test_integers_beyond_one_integer_dtype_as_an_array():
    values = [2**63 + 1, -1]
    assert validate_array(values).dtype == np.float64
    assert validate_array(values, to_list=True, dtype_out=float) == [float(2**63), -1.0]
    assert validate_array(values, to_list=True, reshape_to=(2, 1)) == [[2**63 + 1], [-1]]
    assert validate_array(values, to_list=True, broadcast_to=(3, 2)) == [values] * 3
    assert validate_array([2**63 + 1, 1.5], to_list=True) == [float(2**63), 1.5]
    with pytest.raises(
        ValueError, match='less than or equal to 9223372036854775807 to have dtype int64'
    ):
        validate_array(values, dtype_out=np.int64)
    with pytest.raises(ValueError, match='greater than or equal to 0 to have dtype uint64'):
        validate_array(values, dtype_out=np.uint64)
    exact = validate_array([2**63 + 1, 5], dtype_out=np.uint64, reshape_to=(2, 1))
    assert exact.dtype == np.uint64
    assert exact.tolist() == [[2**63 + 1], [5]]


def test_integer_dtype_out_checks_arrays_of_any_size():
    many = np.arange(100.0)
    assert validate_array(many, dtype_out=np.int8).dtype == np.int8
    with pytest.raises(ValueError, match='less than or equal to 127 to have dtype int8'):
        validate_array(many + 100, dtype_out=np.int8)
    with pytest.raises(ValueError, match='must not be NaN to have dtype int8'):
        validate_array(np.append(many, np.nan), dtype_out=np.int8, must_be_finite=False)
    assert validate_array(np.arange(100), dtype_out=np.int8).dtype == np.int8


def test_empty_nested_sequence_as_a_list():
    assert validate_array([[]], to_list=True) == [[]]
    assert validate_array([[]], dtype_out=int).shape == (1, 0)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    'check',
    [
        {'must_be_nonnegative': True},
        {'must_be_in_range': [0, 1]},
        {'must_be_integer': True},
        {'must_be_nonnegative': True, 'must_be_in_range': [0, 1], 'must_be_integer': True},
    ],
)
def test_non_finite_values_are_reported_as_non_finite(value, check):
    match = 'x must have finite values.'
    with pytest.raises(ValueError, match=match):
        validate_number(value, must_be_finite=True, name='x', **check)
    with pytest.raises(ValueError, match=match):
        validate_array([1.0, value], must_be_finite=True, name='x', **check)
    with pytest.raises(ValueError, match=match):
        validate_array(
            np.array([value, 0.5]), must_be_finite=True, to_tuple=True, name='x', **check
        )


def test_nan_without_the_finite_check_is_reported_by_the_failing_check():
    match = 'x values must all be greater than or equal to 0.'
    with pytest.raises(ValueError, match=match):
        validate_number(np.nan, must_be_nonnegative=True, must_be_finite=False, name='x')


# Options are performed as given, or rejected with an error that names them.

FIXED_SHAPE_CALLS = {
    'number': (validate_number, 1, {}),
    'number no reshape': (validate_number, 1, {'reshape': False}),
    'data_range': (validate_data_range, [0, 1], {}),
    'arrayNx3': (validate_arrayNx3, [1, 2, 3], {}),
    'arrayNx3 no reshape': (validate_arrayNx3, [[1, 2, 3]], {'reshape': False}),
    'arrayN': (validate_arrayN, [1, 2, 3], {}),
    'arrayN no reshape': (validate_arrayN, [1, 2, 3], {'reshape': False}),
    'arrayN_unsigned': (validate_arrayN_unsigned, [1, 2, 3], {}),
    'array3': (validate_array3, [1, 2, 3], {}),
    'array3 no reshape': (validate_array3, [1, 2, 3], {'reshape': False}),
    'array3 broadcast': (validate_array3, [1, 2, 3], {'broadcast': True}),
    'dimensionality': (validate_dimensionality, 2, {}),
    'dimensionality no reshape': (validate_dimensionality, 2, {'reshape': False}),
}


@pytest.mark.parametrize('case', FIXED_SHAPE_CALLS)
@pytest.mark.parametrize(
    'option',
    [
        {'reshape_to': (3, 1)},
        {'broadcast_to': (2, 3)},
        {'broadcast_to': 6},
        {'reshape_to': 1},
        {'must_have_shape': (7,)},
        {'reshape_to': np.int64(3)},
        {'reshape_to': np.array([3, 1])},
        {'broadcast_to': np.array([2, 2])},
        {'broadcast_to': np.array([2])},
        {'must_have_shape': np.array([1, 3])},
        {'must_have_shape': [np.array([1, 3]), (1,), (2,)]},
    ],
    ids=repr,
)
def test_fixed_shape_functions_reject_another_new_shape(case, option):
    function, value, kwargs = FIXED_SHAPE_CALLS[case]
    (key,) = option
    match = f"Parameter '{key}' cannot be set for function `{function.__name__}`"
    with pytest.raises(ValueError, match=match):
        function(value, **kwargs, **option)


@pytest.mark.parametrize('case', FIXED_SHAPE_CALLS)
def test_fixed_shape_functions_accept_the_shape_options_they_set(case):
    function, value, kwargs = FIXED_SHAPE_CALLS[case]
    expected = function(value, **kwargs)
    given = {'broadcast_to': (3,) if kwargs.get('broadcast') else None}
    if not kwargs.get('reshape', function is not validate_data_range):
        given['reshape_to'] = None
    actual = function(value, **kwargs, **given)
    assert np.array_equal(actual, expected)
    assert type(actual) is type(expected)


def test_fixed_shape_functions_accept_a_numpy_form_of_the_shape_they_set():
    assert validate_arrayN([[1, 2]], reshape_to=np.int64(-1)).shape == (2,)
    assert validate_arrayNx3([1, 2, 3], reshape_to=np.array([-1, 3])).shape == (1, 3)
    assert validate_array3(1, broadcast=True, broadcast_to=np.array([3])).shape == (3,)


def test_validate_array3_flags_still_reshape_and_broadcast():
    assert validate_array3([[1], [2], [3]]).shape == (3,)
    assert validate_array3(1, broadcast=True).tolist() == [1, 1, 1]
    assert validate_array3([1], broadcast=True, broadcast_to=(3,)).tolist() == [1, 1, 1]
    assert validate_arrayN([[1, 2]], reshape_to=-1).shape == (2,)


def test_must_be_sorted_empty_dict_runs_the_check():
    assert validate_array([1, 3], must_be_sorted={}).tolist() == [1, 3]
    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        validate_array([3, 1], must_be_sorted={})
    assert validate_array([3, 1], must_be_sorted={'ascending': False}).tolist() == [3, 1]
    assert validate_array([3, 1], must_be_sorted=False).tolist() == [3, 1]
    assert validate_array([3, 1], must_be_sorted=np.False_).tolist() == [3, 1]
    assert validate_array([3, 1], must_be_sorted=None).tolist() == [3, 1]
    with pytest.raises(ValueError, match='must be sorted'):
        validate_array([3, 1], must_be_sorted=np.True_)


@pytest.mark.parametrize('value', ['descending', 1, 0, [], (), ['ascending'], 1.5], ids=repr)
def test_must_be_sorted_rejects_other_types(value):
    match = 'must_be_sorted must be a bool or a dict of keyword arguments for check_sorted'
    with pytest.raises(TypeError, match=match):
        validate_array([1, 2], must_be_sorted=value)


@pytest.mark.parametrize(
    'alias',
    ['0D3', '1D2', 'D2', '2DD', 'DDD3DDD', ' 2D', '2D ', '+2D', '2', '٣D', '2d', '4D', '9D', ''],
)
@pytest.mark.parametrize('wrap', [str, np.str_, lambda text: [text], np.array], ids=repr)
def test_validate_dimensionality_rejects_other_spellings(alias, wrap):
    with pytest.raises(ValueError, match=r"Dimensionality must be 0, .* or '3D'"):
        validate_dimensionality(wrap(alias), must_be_in_range=[0, 100])


def test_validate_dimensionality_rejects_a_long_number_alias():
    with pytest.raises(ValueError, match=r"Dimensionality must be 0, .* or '3D'"):
        validate_dimensionality('99999999999999999999D')


@pytest.mark.parametrize(('alias', 'expected'), [('0D', 0), ('1D', 1), ('2D', 2), ('3D', 3)])
def test_validate_dimensionality_accepts_each_alias_in_any_container(alias, expected):
    assert validate_dimensionality(alias) == expected
    assert validate_dimensionality(np.str_(alias)) == expected
    assert validate_dimensionality([alias]) == expected
    array = validate_dimensionality(np.array(alias), to_list=False)
    assert array.shape == ()
    assert array.dtype == np.dtype(int)
    assert array.base is None


TIME_VALUES = [
    np.timedelta64(5, 's'),
    np.array([1, 2], dtype='timedelta64[s]'),
    np.datetime64('2020-01-01'),
    np.array(['2020-01-01'], dtype='datetime64[D]'),
]


@pytest.mark.parametrize('value', TIME_VALUES, ids=repr)
def test_times_are_not_real_numbers(value):
    with pytest.raises(TypeError, match=r'Array must have real numbers.'):
        check_real(value)
    with pytest.raises(TypeError, match=r'Array must have real numbers.'):
        validate_array(value)
    with pytest.raises(TypeError, match=r'must have real numbers.'):
        _cast_to_numpy(value, must_be_real=True)
    match = "Array must have a dtype that is a subtype of <class 'numpy.integer'>. Got dtype .*64"
    with pytest.raises(TypeError, match=match):
        check_integer(value, strict=True)
    assert validate_array(value, must_be_real=False) is not None


def test_validate_number_rejects_a_timedelta():
    with pytest.raises(TypeError, match=r'Number must have real numbers.'):
        validate_number(np.timedelta64(5, 's'))


def test_check_real_keeps_rejecting_booleans_and_accepting_every_real_dtype():
    with pytest.raises(TypeError, match='must have real numbers'):
        check_real(True)
    for dtype in ('i1', 'u8', '>i4', 'f2', 'f4', '>f8', np.longdouble):
        check_real(np.ones(2, dtype=dtype))
        check_integer(np.ones(2, dtype=dtype), strict=np.dtype(dtype).kind in 'iu')


class _ArrayProtocol:
    """An object NumPy reads through ``__array__``, which returns the array it holds."""

    def __init__(self, array):
        self.array = array

    def __array__(self, dtype=None, copy=None):
        return self.array


class _ArrayInterface:
    """An object NumPy reads through ``__array_interface__``."""

    def __init__(self, array):
        self.array = array
        self.__array_interface__ = array.__array_interface__


COPY_INPUTS = {
    '__array__': lambda: _ArrayProtocol(np.arange(4.0)),
    '__array__ subclass': lambda: _ArrayProtocol(np.arange(4.0).view(np.matrix)),
    '__array__ empty': lambda: _ArrayProtocol(np.array([])),
    '__array_interface__': lambda: _ArrayInterface(np.arange(4.0)),
    'bytearray': lambda: bytearray(b'abcd'),
    'memoryview': lambda: memoryview(bytearray(b'abcd')),
    'array.array': lambda: __import__('array').array('d', [1.0, 2.0, 3.0]),
    'ndarray': lambda: np.arange(4.0),
    'ndarray view': lambda: np.arange(8.0)[::2],
    'matrix': lambda: np.matrix([[1.0, 2.0]]),
    'masked': lambda: np.ma.array([1.0, 2.0], mask=[False, True]),
    'structured scalar': lambda: np.ones(2, [('a', int)])[0],
}


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
@pytest.mark.parametrize('kind', COPY_INPUTS)
@pytest.mark.parametrize('as_any', [True, False])
def test_copy_never_shares_memory_with_the_input(kind, as_any):
    value = COPY_INPUTS[kind]()
    source = np.asarray(getattr(value, 'array', value))
    before = source.copy()
    out = validate_array(value, copy=True, as_any=as_any, must_be_real=False)
    assert out is not source
    assert not np.shares_memory(out, source)
    if out.size:
        out[...] = 0
    assert np.array_equal(source, before)
    shared = validate_array(value, copy=False, as_any=as_any, must_be_real=False)
    assert np.shares_memory(shared, source) or not source.size


def test_copy_does_not_share_memory_with_a_vtk_array():
    vtk = pytest.importorskip('vtkmodules.vtkCommonCore')
    data = vtk.vtkDoubleArray()
    data.SetNumberOfTuples(3)
    data.Fill(1.0)
    out = validate_array(data, copy=True)
    out[:] = 5.0
    assert data.GetValue(0) == 1.0
    assert not np.shares_memory(out, np.asarray(data))


class _CountingArray(np.ndarray):
    """An array that counts the copies made of it."""

    copies = 0

    def copy(self, order='C'):
        type(self).copies += 1
        return super().copy(order)


@pytest.mark.parametrize('as_any', [True, False])
def test_copy_copies_an_array_once(as_any, monkeypatch):
    monkeypatch.setattr(_CountingArray, 'copies', 0)
    validate_array(np.arange(5.0).view(_CountingArray), copy=True, as_any=as_any)
    assert _CountingArray.copies == (1 if as_any else 0)


@pytest.mark.parametrize(
    'value', [[1.0, 2.0], (1, 2), 2.0, 3, np.float64(2.0), [[1, 2], [3, 4]]], ids=repr
)
def test_copy_does_not_copy_a_new_array_again(value, monkeypatch):
    made = []
    real = np.asanyarray

    def counting(*args, **kwargs):
        out = real(*args, **kwargs).view(_CountingArray)
        made.append(out)
        return out

    monkeypatch.setattr(_CountingArray, 'copies', 0)
    monkeypatch.setattr(np, 'asanyarray', counting)
    out = _cast_to_numpy(value, copy=True)
    assert out is made[0]
    assert _CountingArray.copies == 0


def test_validate_arrayN_unsigned_applies_strict_bounds_to_the_given_range_only():  # noqa: N802
    kwargs = {'dtype_out': np.int8, 'must_be_in_range': [0, 1000], 'strict_upper_bound': True}
    out = validate_arrayN_unsigned([127], **kwargs)
    assert out.tolist() == [127]
    assert out.dtype == np.int8
    assert validate_arrayN_unsigned([0, 5], strict_lower_bound=True).tolist() == [0, 5]
    assert validate_arrayN_unsigned([127], dtype_out=np.int8, strict_upper_bound=True) == [127]
    with pytest.raises(ValueError, match='must all be less than 127'):
        validate_arrayN_unsigned([127], must_be_in_range=[0, 127], strict_upper_bound=True)
    with pytest.raises(ValueError, match='must all be greater than 1'):
        validate_arrayN_unsigned([1], must_be_in_range=[1, 5], strict_lower_bound=True)


@pytest.mark.parametrize('kwargs', [{}, {'must_be_in_range': [0, 1000]}], ids=['default', 'range'])
@pytest.mark.parametrize('strict', [{}, {'strict_upper_bound': True}], ids=['inclusive', 'strict'])
def test_validate_arrayN_unsigned_rejects_values_beyond_the_dtype(kwargs, strict):  # noqa: N802
    match = 'Array values must all be less than or equal to 127 to have dtype int8.'
    with pytest.raises(ValueError, match=match):
        validate_arrayN_unsigned([128], dtype_out=np.int8, **kwargs, **strict)


@pytest.mark.parametrize('output', ['to_list', 'to_tuple'])
@pytest.mark.parametrize(
    'value',
    [np.array([2**63], dtype=np.uint64), [2**63, 1.0], 2**70],
    ids=['uint64', 'sequence', 'number'],
)
def test_validate_arrayN_unsigned_rejects_a_list_beyond_the_builtin_int(value, output):  # noqa: N802
    limit = np.iinfo(int).max
    match = f'values must all be less than or equal to {limit} to have dtype'
    with pytest.raises(ValueError, match=match):
        validate_arrayN_unsigned(value, **{output: True})


@pytest.mark.parametrize(
    ('rng', 'shape'), [([0, 10, 20], '(3,)'), (5, '()'), ([], '(0,)'), ([[0, 10]], '(1, 2)')]
)
def test_validate_arrayN_unsigned_validates_the_range_like_check_range(rng, shape):  # noqa: N802
    match = re.escape(f'must have shape (2,). Got shape {shape} instead.')
    with pytest.raises(ValueError, match=f'^Range {match}'):
        check_range([5], rng)
    with pytest.raises(ValueError, match=f'^must_be_in_range {match}'):
        validate_arrayN_unsigned([5], must_be_in_range=rng)


@pytest.mark.parametrize(
    'dtype_out',
    [None, 'bad', 'timedelta64[s]', float, bool, complex, [1, 2], np.float32],
    ids=repr,
)
def test_validate_arrayN_unsigned_names_dtype_out_when_it_is_not_an_integer(dtype_out):  # noqa: N802
    with pytest.raises(TypeError, match=r'dtype_out must be an integer dtype. Got .* instead.'):
        validate_arrayN_unsigned([5], dtype_out=dtype_out)


@pytest.mark.parametrize('dtype_out', [int, np.uint8, 'uint16', np.dtype('>i2'), np.intp])
def test_validate_arrayN_unsigned_keeps_accepting_integer_dtypes(dtype_out):  # noqa: N802
    out = validate_arrayN_unsigned((1.0, 2.0, 3.0), dtype_out=dtype_out, must_be_in_range=[1, 3])
    assert out.tolist() == [1, 2, 3]
    assert out.dtype == np.dtype(dtype_out)


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
def test_matrix_that_cannot_be_reshaped_raises():
    matrix = np.matrix([[1.0, 2.0], [3.0, 4.0]])
    for reshape_to, shown in ((-1, '(N,)'), (4, '(4,)'), ((4,), '(4,)'), ((2, 1, 2), '(2, 1, 2)')):
        match = re.escape(f"Array of type <class 'numpy.matrix'> cannot be reshaped to {shown}.")
        with pytest.raises(ValueError, match=match):
            validate_array(matrix, reshape_to=reshape_to)
    assert validate_array(matrix, reshape_to=(1, 4)).shape == (1, 4)
    assert validate_array(matrix, reshape_to=(-1, 2)) is matrix
    assert validate_array(matrix, reshape_to=-1, as_any=False).shape == (4,)


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
def test_matrix_that_cannot_be_broadcast_raises():
    matrix = np.matrix([[1.0, 2.0]])
    match = re.escape("Array of type <class 'numpy.matrix'> cannot be broadcast to (2, 2, 2).")
    with pytest.raises(ValueError, match=match):
        validate_array(matrix, broadcast_to=(2, 2, 2))
    with pytest.raises(ValueError, match=re.escape('cannot be broadcast to (1, 2, 2).')):
        validate_array(np.matrix([[1, 2], [3, 4]]), broadcast_to=(1, 2, 2))
    assert validate_array(matrix, broadcast_to=(3, 2)).shape == (3, 2)
    with pytest.raises(ValueError, match=r'with shape .* cannot be broadcast to'):
        validate_array(matrix, broadcast_to=(3, 5))
    assert validate_array(matrix, broadcast_to=(2, 1, 2), as_any=False).shape == (2, 1, 2)


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
@pytest.mark.parametrize('function', [validate_arrayN, validate_array3, validate_arrayN_unsigned])
def test_one_dimensional_functions_reject_a_matrix(function):
    with pytest.raises(ValueError, match=r"of type <class 'numpy.matrix'> cannot be reshaped"):
        function(np.matrix([[1.0, 2.0, 3.0]]))
    assert function(np.matrix([[1.0, 2.0, 3.0]]), as_any=False).shape == (3,)


@pytest.mark.parametrize(
    'make', [lambda: (i for i in range(3)), lambda: iter([0, 1, 2]), lambda: map(int, '012')]
)
def test_checks_reject_an_iterator_without_consuming_it(make):
    iterator = make()
    match = 'must be a re-iterable container, not an iterator'
    with pytest.raises(TypeError, match=match):
        check_iterable_items(iterator, int)
    with pytest.raises(TypeError, match=match):
        check_contains(iterator, must_contain=1)
    assert list(iterator) == [0, 1, 2]


def test_checks_keep_accepting_containers():
    for container in ([0, 1], (0, 1), {0, 1}, {0: 'a', 1: 'b'}, range(2), np.array([0, 1])):
        assert check_iterable_items(container, (int, np.integer)) is container
        assert check_contains(container, must_contain=1) == 1
    assert check_contains(np.array([[1, 2], [3, 4]]), must_contain=[1, 4]) == [1, 4]


def test_check_subdtype_rejects_none():
    with pytest.raises(TypeError, match=r'Input must be a dtype or an array. Got None instead.'):
        check_subdtype(None, float)
    match = 'base_dtype must be a dtype or a sequence of dtypes. Got None instead.'
    for base in (None, [float, None], (None, float)):
        with pytest.raises(TypeError, match=match):
            check_subdtype(float, base)
    with pytest.raises(TypeError, match=match.replace('base_dtype', 'must_have_dtype')):
        validate_array([1.0], must_have_dtype=[float, None])


@pytest.mark.parametrize('value', [{1, 2}, {1: 2}, None, object()], ids=repr)
def test_check_shape_rejects_input_that_is_not_an_array(value):
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        check_shape(value, ())
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        check_ndim(value, 0)


def test_check_shape_keeps_accepting_scalars():
    for value in (1, 1.5, True, 1j, 'abc', np.float64(1), np.array(1)):
        assert check_shape(value, ()) is value


A23 = np.arange(6).reshape(2, 3)

# Each option that names sizes, with values equal to the plain integers of the first one
SIZE_OPTIONS = {
    'reshape_to': [(3, 2), [3, 2], np.array([3, 2]), (np.int64(3), 2), (np.uint8(3), np.int32(2))],
    'broadcast_to': [(4, 2, 3), [4, 2, 3], np.array([4, 2, 3]), (np.int64(4), 2, np.intp(3))],
    'must_have_shape': [(2, 3), np.array([2, 3]), (np.int64(2), 3), [(2, 3)], [np.array([2, 3])]],
    'must_have_ndim': [2, np.int64(2), np.array(2), [2], (1, 2), np.array([1, 2]), range(3)],
    'must_have_length': [2, np.int64(2), np.array(2), [2], (1, 2), np.array([2, 5]), range(3)],
    'must_have_min_length': [2, np.int64(2), np.uint8(1), np.array(2), 0],
    'must_have_max_length': [2, np.int64(2), np.uint8(5), np.array(2)],
}


@pytest.mark.parametrize(
    ('option', 'value'),
    [(option, value) for option, values in SIZE_OPTIONS.items() for value in values],
    ids=repr,
)
def test_size_options_accept_numpy_integers(option, value):
    expected = validate_array(A23, **{option: SIZE_OPTIONS[option][0]})
    actual = validate_array(A23, **{option: value})
    assert actual.shape == expected.shape
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize('value', [6, np.int64(6), np.array(6), (6,), [6], np.array([6]), -1])
def test_reshape_to_accepts_a_numpy_integer_for_one_dimension(value):
    assert validate_array(A23, reshape_to=value).shape == (6,)
    flat = np.arange(6)
    assert validate_array(flat, reshape_to=value) is flat


@pytest.mark.parametrize('option', SIZE_OPTIONS)
@pytest.mark.parametrize(
    'value',
    [True, False, np.True_, 2.0, 2.5, np.float64(2), 2 + 0j, '2', b'2', np.timedelta64(2, 's')],
    ids=repr,
)
def test_size_options_reject_other_types(option, value):
    with pytest.raises(TypeError, match=f'{option} must be an integer'):
        validate_array(A23, **{option: value})


@pytest.mark.parametrize('option', [o for o in SIZE_OPTIONS if 'length' not in o[10:]])
@pytest.mark.parametrize(
    'value',
    [(True, 3), (2.0, 3), ('2', 3), (2 + 0j, 3), np.array([2.0, 3.0]), np.array([True]), [[2, 3]]],
    ids=repr,
)
def test_size_options_reject_sequences_of_other_types(option, value):
    if option == 'must_have_shape' and isinstance(value, list):
        value = [tuple(value)]
    with pytest.raises(TypeError, match=r'must be an integer|must be an instance of'):
        validate_array(A23, **{option: value})


@pytest.mark.parametrize('option', ['must_have_min_length', 'must_have_max_length'])
@pytest.mark.parametrize('value', [[1], (1,), np.array([1]), np.array([1, 2])], ids=repr)
def test_length_limits_reject_sequences(option, value):
    with pytest.raises(TypeError, match=f'{option} must be an integer. Got .* instead.'):
        validate_array(A23, **{option: value})


@pytest.mark.parametrize(
    'value', [-2, -5, (-2, 3), (2, -3), np.int64(-2), np.array([-2, 3])], ids=repr
)
def test_reshape_to_rejects_a_negative_size_other_than_the_wildcard(value):
    match = 'reshape_to values must all be greater than or equal to -1.'
    with pytest.raises(ValueError, match=match):
        validate_array(A23, reshape_to=value)
    with pytest.raises(ValueError, match=r'Shape values must all be greater than or equal to -1.'):
        check_shape(A23, value)


@pytest.mark.parametrize(
    ('function', 'kwargs', 'parameter'),
    [
        (check_ndim, {'ndim': True}, 'ndim'),
        (check_ndim, {'ndim': 2.0}, 'ndim'),
        (check_ndim, {'ndim': [1.0, 2.5]}, 'ndim'),
        (check_ndim, {'ndim': [[2]]}, 'ndim'),
        (check_ndim, {'ndim': 2 + 0j}, 'ndim'),
        (check_length, {'exact_length': '2'}, 'exact_length'),
        (check_length, {'exact_length': 2.0}, 'exact_length'),
        (check_length, {'exact_length': True}, 'exact_length'),
        (check_length, {'exact_length': [[2]]}, 'exact_length'),
        (check_length, {'min_length': 2.5}, 'min_length'),
        (check_length, {'min_length': '1'}, 'min_length'),
        (check_length, {'min_length': [1]}, 'min_length'),
        (check_length, {'min_length': True}, 'min_length'),
        (check_length, {'max_length': np.inf}, 'max_length'),
        (check_length, {'max_length': 3.0}, 'max_length'),
        (check_shape, {'shape': True}, 'Shape'),
        (check_shape, {'shape': (True, 3)}, 'Shape'),
        (check_shape, {'shape': (np.True_, 3)}, 'Shape'),
    ],
    ids=repr,
)
def test_checks_reject_sizes_of_other_types(function, kwargs, parameter):
    with pytest.raises(TypeError, match=f'{parameter} must be an (integer|instance)'):
        function(A23, **kwargs)


def test_checks_accept_numpy_integer_sizes():
    assert check_shape([1, 2], np.int64(2)) == [1, 2]
    assert check_shape(A23, np.array([2, 3])) is A23
    assert check_shape(A23, (np.int64(2), -1)) is A23
    assert check_ndim(A23, np.int64(2)) is A23
    assert check_ndim(A23, np.array([1, 2])) is A23
    assert check_length(A23, np.int64(2)) is A23
    assert check_length(A23, min_length=np.int64(1), max_length=np.uint8(2)) is A23
    assert check_length(A23, min_length=np.array(2)) is A23
    with pytest.raises(ValueError, match=r'Array must have a length equal to 3. Got length 2'):
        check_length(A23, np.int64(3))
    with pytest.raises(ValueError, match=re.escape('must have 0 or 1 dimensions. Got 2 instead')):
        check_ndim(A23, [0, 1])
    with pytest.raises(ValueError, match=re.escape('must have 1 dimension. Got 2')):
        check_ndim(A23, np.int64(1))
    with pytest.raises(ValueError, match='Array must have a minimum length of 3'):
        check_length(A23, min_length=np.int64(3))


def test_dtype_out_sized_from_the_data_keeps_every_character():
    assert validate_array([300], dtype_out=str).tolist() == ['300']
    assert validate_array([1.5], dtype_out='U').tolist() == ['1.5']
    assert validate_array(np.int8(100), dtype_out=str).tolist() == '100'
    assert validate_array(0, dtype_out=bytes).tolist() == b'0'
    assert validate_number(2**31 - 1, dtype_out=str) == '2147483647'
    assert validate_arrayN([300, 4], dtype_out=np.str_, to_tuple=True) == ('300', '4')
    text = np.array(['abc', 'de'], dtype='>U3')
    assert validate_array(text, dtype_out=str, must_be_real=False) is text


@pytest.mark.parametrize('dtype_out', [object, 'O', np.object_, list, type(None)])
def test_object_dtype_out_as_a_tuple_is_rejected(dtype_out):
    match = 'Object arrays are not supported'
    with pytest.raises(TypeError, match=match):
        validate_array([1, 2], dtype_out=dtype_out, to_tuple=True)
    with pytest.raises(TypeError, match=match):
        validate_data_range([1.0, 1.0], dtype_out=dtype_out)


def test_masked_array_is_checked_with_its_mask():
    hidden = np.ma.masked_array([1, 0, 3], mask=[False, True, False])
    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        check_sorted(hidden)
    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        validate_array(hidden, must_be_sorted=True)
    with pytest.raises(ValueError, match='must have finite values'):
        check_finite(np.ma.masked_array([1.5, 2.0], mask=[True, True]))
    with pytest.raises(ValueError, match='must have finite values'):
        validate_number(np.ma.masked)
    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        validate_data_range(np.ma.masked_array([-1.0, 1.0], mask=[True, False]))
    with pytest.raises(ValueError, match='Axes cannot be zeros'):
        validate_axes(np.ma.masked_array(np.eye(3), mask=np.eye(3, dtype=bool)))


def test_masked_array_as_a_spec_is_read_with_its_mask():
    spec = np.ma.masked_array([1, 2], mask=[True, False])
    with pytest.raises(ValueError, match=re.escape('must have 2 dimensions. Got 1')):
        check_ndim([], spec)
    with pytest.raises(ValueError, match=re.escape('must have 2 dimensions. Got 1')):
        validate_array([], must_have_ndim=spec)
    with pytest.raises(ValueError, match='must have a length equal to'):
        check_length('abc', np.ma.masked_array([3, 2], mask=[True, False]))
    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        check_range(0, np.ma.masked_array([0, 1], mask=[True, False]))


def test_masked_array_is_copied_and_reshaped_by_its_own_methods():
    masked = np.ma.masked_array(np.array([0, 1, 2], 'int8'), mask=[False, True, False])
    copied = validate_array(masked, copy=True)
    assert type(copied) is np.ma.MaskedArray
    assert copied.mask.tolist() == [False, True, False]
    assert not np.shares_memory(copied, masked)
    assert copied.flags.owndata == masked.copy().flags.owndata
    reshaped = validate_array(masked, reshape_to=(1, 3))
    assert type(reshaped.base) is type(masked.reshape((1, 3)).base)
    assert validate_array(np.ma.masked, copy=True) is np.ma.masked


@pytest.mark.parametrize('dtype', ['>f8', '>f4', '>i8', '>i4', '>u2'])
def test_byte_swapped_array_is_sorted_by_value(dtype):
    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        check_sorted(np.array([2, 1, 1], dtype=dtype))
    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        validate_data_range(np.array([2, 1], dtype=dtype))
    increasing = np.array([1, 256], dtype=dtype)
    assert check_sorted(increasing) is increasing
    with pytest.raises(ValueError, match='must be sorted in descending order'):
        check_sorted(increasing, ascending=False)


@pytest.mark.parametrize('dtype', ['>f8', '>f4', '>i8', '>i4', '>u2'])
def test_byte_swapped_bound_is_read_by_value(dtype):
    with pytest.raises(ValueError, match='values must all be less than 1'):
        check_less_than(1, np.array(1, dtype=dtype))
    with pytest.raises(ValueError, match='values must all be greater than 1'):
        check_greater_than(1, np.array(1, dtype=dtype))
    rng = np.array([0, 1], dtype=dtype)
    with pytest.raises(ValueError, match='values must all be less than 1'):
        check_range(1, rng, strict_upper=True)
    with pytest.raises(ValueError, match='values must all be less than or equal to 1'):
        validate_array(3, must_be_in_range=rng)
    assert check_range(1, rng) == 1


def test_sorted_axis_must_be_a_number_that_is_not_a_numpy_bool():
    with pytest.raises(TypeError, match='Axis must be an instance of'):
        check_sorted([[1, 2]], axis=np.bool_(True))
    with pytest.raises(TypeError, match='Axis must be an instance of'):
        validate_array([[1, 2]], must_be_sorted={'axis': np.bool_(True)})
    assert check_sorted([[1, 2]], axis=np.int64(-1)) == [[1, 2]]


@pytest.mark.parametrize('key', ['reshape_to', 'broadcast_to'])
@pytest.mark.parametrize('dims', [True, (True,)])
def test_bool_is_not_a_dimension(key, dims):
    with pytest.raises(TypeError, match='integer'):
        validate_array(5, **{key: dims})


@pytest.mark.parametrize('normalize', [True, False])
def test_validate_axes_keeps_an_ndarray_subclass(normalize):
    axes = NdarraySubclass(np.eye(3))
    assert type(validate_axes(axes, normalize=normalize)) is NdarraySubclass


def test_validate_axes_rejects_a_matrix():
    with pytest.warns(PendingDeprecationWarning, match='matrix subclass'):
        matrix = np.matrix(np.eye(3))
    with pytest.raises(ValueError, match='matmul'):
        validate_axes(matrix)


def test_validate_axes_normalize_keeps_the_memory_layout():
    transposed = np.array([[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 2.0]]).T
    normalized = validate_axes(transposed)
    assert normalized.flags.f_contiguous
    assert not normalized.flags.c_contiguous
    assert np.array_equal(normalized, transposed / 2)


@pytest.mark.parametrize('key', ['name', 'nope'])
def test_unknown_key_of_must_be_sorted_is_named(key):
    match = f"must_be_sorted can only have the keys 'ascending', 'strict' and 'axis'. Got '{key}'"
    with pytest.raises(TypeError, match=re.escape(match)):
        validate_array(0, must_be_sorted={key: 'x'})


# Bound and range comparisons are exact for integers that float64 cannot hold.

UINT64_MAX = np.array([2**64 - 1], dtype=np.uint64)


@pytest.mark.parametrize(
    ('array', 'rng'),
    [
        (UINT64_MAX, [0, 2**64 - 2]),
        (np.array([2**53 + 1]), [0, float(2**53)]),
        (np.array([2**53 + 1]), [0.5, 2**53]),
        (np.array([2.0**64]), [-129, 2**64 - 1]),
    ],
)
def test_range_rejects_a_value_that_only_rounding_puts_inside(array, rng):
    match = 'must all be less than or equal to'
    with pytest.raises(ValueError, match=match):
        validate_array(array, must_be_in_range=rng)
    with pytest.raises(ValueError, match=match):
        check_range(array, rng)


def test_range_keeps_a_numpy_integer_beside_a_float_exact():
    with pytest.raises(ValueError, match=f'less than or equal to {2**64 - 2}'):
        check_range(np.array([2**64 - 1], np.uint64), [0.5, np.uint64(2**64 - 2)])


def test_unsigned_range_rejects_a_value_that_only_rounding_puts_inside():
    match = 'must all be less than or equal to 18446744073709551614.'
    with pytest.raises(ValueError, match=match):
        validate_arrayN_unsigned(UINT64_MAX, dtype_out=np.uint64, must_be_in_range=[0, 2**64 - 2])
    in_range = np.array([2**64 - 2], dtype=np.uint64)
    out = validate_arrayN_unsigned(in_range, dtype_out=np.uint64, must_be_in_range=[0, 2**64 - 2])
    assert out.tolist() == [2**64 - 2]


def test_bound_rejects_a_value_that_only_rounding_puts_inside():
    with pytest.raises(ValueError, match=re.escape('or equal to 9.223372036854776e+18')):
        check_greater_than(np.array([2**63 - 1]), float(2**63), strict=False)
    with pytest.raises(ValueError, match=re.escape('less than or equal to 9007199254740992.0')):
        check_less_than(np.array([2**53 + 1]), float(2**53), strict=False)


def test_bound_accepts_a_value_that_only_rounding_puts_outside():
    check_less_than(np.array([2**63 - 1]), float(2**63))
    check_less_than(np.array([2.0**53]), 2**53 + 1)
    check_less_than(UINT64_MAX, 2**64)
    check_greater_than(np.array([2**53 + 1]), 2.0**53)
    check_greater_than(np.array([2.0**63]), 2**63 - 1)
    below_max = np.array([2**64 - 2], dtype=np.uint64)
    validate_array(below_max, must_be_in_range=[-1, 2**64 - 1], strict_upper_bound=True)


@pytest.mark.parametrize('to_list', [False, True])
def test_number_beyond_64_bits_is_range_checked_exactly(to_list):
    with pytest.raises(
        ValueError, match=re.escape('must all be less than or equal to 1.1805916207174113e+21')
    ):
        validate_number(2**70 + 1, must_be_in_range=[0, 2.0**70], to_list=to_list)
    with pytest.raises(ValueError, match='must all be greater than 1180591620717411303424'):
        validate_number(2**70, must_be_in_range=[2**70, 2**71], strict_lower_bound=True)
    assert validate_number(2**70 + 1, must_be_in_range=[2**70 + 1, 2**70 + 1]) == 2**70 + 1
    assert validate_number(2**70 - 1, must_be_in_range=[0, 2.0**70], strict_upper_bound=True)
    with pytest.raises(ValueError, match=re.escape('all be less than 1.1805916207174113e+21')):
        check_less_than(2**70 + 1, 2.0**70)
    assert check_greater_than(2**70 + 1, 2.0**70) == 2**70 + 1


def test_range_error_shows_the_bound_given():
    match = re.escape('must all be less than or equal to 9007199254740993.')
    with pytest.raises(ValueError, match=match):
        validate_array([2**53 + 2], must_be_in_range=(0.5, 2**53 + 1))
    match = re.escape('must all be greater than or equal to 18446744073709551614.')
    with pytest.raises(ValueError, match=match):
        check_range([1], [2**64 - 2, 2**64 - 1])
    match = re.escape('must all be less than or equal to 1.0.')
    with pytest.raises(ValueError, match=match):
        check_range([5], (0.5, 1))
    match = re.escape('must all be less than or equal to 1.')
    with pytest.raises(ValueError, match=match):
        check_range([5], (-(2**70), 1))


@pytest.mark.parametrize('beyond', [2**64, 2**70 + 1, 2**2000])
def test_bound_beyond_64_bits(beyond):
    assert check_range([1], [0, beyond]) == [1]
    assert check_range([-1.5], [-beyond, 0.5]) == [-1.5]
    assert check_less_than(UINT64_MAX, beyond) is UINT64_MAX
    assert check_greater_than(np.array([-(2**63)]), -beyond).tolist() == [-(2**63)]
    assert validate_array([1], must_be_in_range=[0, beyond]).tolist() == [1]
    assert validate_arrayN_unsigned([1], must_be_in_range=[0, beyond]).tolist() == [1]
    with pytest.raises(
        ValueError, match=re.escape(f'must all be less than or equal to -{beyond}.')
    ):
        check_range(np.array([-1.0]), [-math.inf, -beyond])
    with pytest.raises(ValueError, match=re.escape(f'must all be greater than {beyond}.')):
        check_greater_than(UINT64_MAX, beyond)
    with pytest.raises(ValueError, match=re.escape(f'must all be less than {beyond}.')):
        check_less_than(np.array([1.0, np.nan]), beyond)
    infinite = np.array([np.inf])
    assert check_greater_than(infinite, beyond) is infinite
    with pytest.raises(ValueError, match=re.escape(f'must all be less than {beyond}.')):
        check_less_than(infinite, beyond)


def test_extended_precision_array_is_compared_with_a_bound_beyond_64_bits():
    extended = np.array([1.0, 2.0**63], dtype=np.longdouble)
    assert check_less_than(extended, 2**70) is extended
    with pytest.raises(
        ValueError,
        match=re.escape('must all be greater than 1180591620717411303424.'),
    ):
        check_greater_than(extended, 2**70)


def test_extended_precision_bound_is_compared_as_numpy_compares_it():
    assert check_less_than([1], np.longdouble(2.0**53)) == [1]
    with pytest.raises(ValueError, match='must all be greater than'):
        check_greater_than(np.array([1]), np.longdouble(2.0**53))


def test_range_given_as_an_array_or_a_range_is_compared_exactly():
    assert check_range(UINT64_MAX, np.array([0, 2**64 - 1], dtype=np.uint64)) is UINT64_MAX
    with pytest.raises(ValueError, match='must all be less than or equal to 18446744073709551614'):
        check_range(UINT64_MAX, np.array([0, 2**64 - 2], dtype=np.uint64))
    assert check_range([2**53 + 1], range(2**53, 2**53 + 2)) == [2**53 + 1]
    with pytest.raises(ValueError, match='must all be less than or equal to 9007199254740993'):
        check_range(np.array([2**53 + 2]), range(2**53, 2**53 + 2))


def test_range_with_an_object_beside_a_bound_beyond_64_bits_is_rejected():
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        check_range([1], [None, 2**70])


def test_range_whose_order_only_rounding_hides_is_rejected():
    match = 'with 2 elements must be sorted in ascending order'
    with pytest.raises(ValueError, match=f'^Range {match}'):
        check_range([1], [2**53 + 1, float(2**53)])
    with pytest.raises(ValueError, match=f'^must_be_in_range {match}'):
        validate_array([1], must_be_in_range=[2**53 + 1, float(2**53)])
    with pytest.raises(ValueError, match=match):
        check_range([1], [2**70, 2**70 - 1])
    with pytest.raises(ValueError, match=match):
        validate_array([1], must_be_in_range=(2**64 - 1, 2**64 - 2))


def test_masked_elements_are_not_compared_with_a_huge_bound():
    masked = np.ma.masked_array([1, 2**62], mask=[False, True])
    assert check_less_than(masked, 2**61 + 1) is masked
    assert check_less_than(masked, float(2**61)) is masked
    with pytest.raises(ValueError, match=re.escape('must all be less than 2305843009213693953.')):
        check_less_than(np.ma.masked_array([1, 2**62]), 2**61 + 1)


EDGES = [2**53, 2**53 + 1, 2**63 - 1, 2**63, 2**64 - 1, 2**64]
EDGE_INTS = sorted(
    {sign * edge + step for sign in (1, -1) for edge in EDGES for step in (-1, 0, 1)}
)
EDGE_FLOATS = sorted(
    {
        near
        for edge in [*EDGE_INTS, 0]
        for near in (
            math.nextafter(float(edge), -math.inf),
            float(edge),
            math.nextafter(float(edge), math.inf),
        )
    }
)
EDGE_BOUNDS = [*EDGE_INTS, 0, 2**70 + 1, -(2**70) - 1, *EDGE_FLOATS, math.inf, -math.inf, math.nan]


def _integers(dtype):
    """Return single-element arrays of every edge integer the dtype holds."""
    info = np.iinfo(dtype)
    return [np.array([i], dtype=dtype) for i in [*EDGE_INTS, 0] if info.min <= i <= info.max]


def _floats(dtype):
    """Return single-element arrays of every edge float, as the dtype rounds it."""
    return [np.array([f], dtype=dtype) for f in [*EDGE_FLOATS, math.inf, -math.inf, math.nan]]


EDGE_INPUTS = {
    'int64': _integers(np.int64),
    'uint64': _integers(np.uint64),
    'int32': _integers(np.int32),
    'float64': _floats(np.float64),
    'float32': _floats(np.float32),
    'int': [*EDGE_INTS, 0, 2**70 + 1, -(2**70) - 1],
    'float': EDGE_FLOATS,
}


def _exact(number):
    """Return a number as a fraction, or itself when it is infinite or NaN."""
    return Fraction(number) if math.isfinite(number) else number


def _is_beyond(value, bound, *, upper, strict):
    """Return whether a value is on the allowed side of a bound, by exact arithmetic."""
    value, bound = _exact(value), _exact(bound)
    if upper:
        return value < bound or (not strict and value == bound)
    return value > bound or (not strict and value == bound)


def _value_of(item):
    """Return the number a Python scalar or single-element array holds."""
    return item.item() if isinstance(item, np.ndarray) else item


def _compares_as_float32(item, bound):
    """Return whether NumPy 1 compares the two as float32, rounding the bound."""
    is_float32 = isinstance(item, np.ndarray) and item.dtype == np.float32
    return is_float32 and isinstance(bound, float) and float(np.float32(bound)) != bound


@pytest.mark.parametrize('kind', EDGE_INPUTS)
@pytest.mark.parametrize('strict', [True, False])
@pytest.mark.parametrize('check', [check_greater_than, check_less_than])
def test_bound_comparison_matches_exact_arithmetic(kind, strict, check):
    upper = check is check_less_than
    word = 'less than' if upper else 'greater than'
    qualifier = '' if strict else ' or equal to'
    for item, bound in itertools.product(EDGE_INPUTS[kind], EDGE_BOUNDS):
        if _compares_as_float32(item, bound):
            continue
        message = f'must all be {word}{qualifier} {bound}.'
        if _is_beyond(_value_of(item), bound, upper=upper, strict=strict):
            assert check(item, bound, strict=strict) is item, (item, bound)
        else:
            with pytest.raises(ValueError, match=re.escape(message)):
                check(item, bound, strict=strict)


RANGE_BOUNDS = [
    *[sign * edge for sign in (1, -1) for edge in EDGES],
    *[sign * float(edge) for sign in (1, -1) for edge in EDGES[::2]],
    0, 0.5, 2**70 + 1, math.inf, -math.inf,
]  # fmt: skip
RANGES = [
    sequence(pair)
    for pair in itertools.product(RANGE_BOUNDS, RANGE_BOUNDS)
    for sequence in (list, tuple)
    if _exact(pair[0]) <= _exact(pair[1])
]


@pytest.mark.parametrize('kind', EDGE_INPUTS)
@pytest.mark.parametrize('strict_lower', [True, False])
@pytest.mark.parametrize('strict_upper', [True, False])
def test_range_matches_exact_arithmetic(kind, strict_lower, strict_upper):
    bounds = {'strict_lower_bound': strict_lower, 'strict_upper_bound': strict_upper}
    kwargs = {**bounds, 'to_list': True}
    for item, rng in itertools.product(EDGE_INPUTS[kind][::2], RANGES):
        if _compares_as_float32(item, rng[0]) or _compares_as_float32(item, rng[1]):
            continue
        value = _value_of(item)
        if not _is_beyond(value, rng[0], upper=False, strict=strict_lower):
            match = 'must all be greater than'
        elif not _is_beyond(value, rng[1], upper=True, strict=strict_upper):
            match = 'must all be less than'
        else:
            match = None
        if match is None:
            assert (
                check_range(item, rng, strict_lower=strict_lower, strict_upper=strict_upper)
                is item
            )
            validate_array(item, must_be_in_range=rng, **kwargs)
            continue
        with pytest.raises(ValueError, match=match):
            check_range(item, rng, strict_lower=strict_lower, strict_upper=strict_upper)
        with pytest.raises(ValueError, match=match):
            validate_array(item, must_be_in_range=rng, **kwargs)


@pytest.mark.parametrize(
    ('check', 'word', 'bound', 'passing', 'equal', 'failing'),
    [
        (check_greater_than, 'greater', 1, [2, 3], [1, 2], [0, 2]),
        (check_less_than, 'less', 2, [0, 1], [1, 2], [2, 3]),
    ],
)
@pytest.mark.parametrize('dtype', [np.int8, np.uint64, np.float16, np.float64, np.longdouble])
def test_strict_and_inclusive_comparisons(check, word, bound, passing, equal, failing, dtype):
    strict = f'x values must all be {word} than {bound}.'
    inclusive = f'x values must all be {word} than or equal to {bound}.'
    array = np.array(passing, dtype=dtype)
    assert check(array, bound) is array
    assert check(array, bound, strict=False) is array
    array = np.array(equal, dtype=dtype)
    assert check(array, bound, strict=False) is array
    with pytest.raises(ValueError, match=re.escape(strict)):
        check(array, bound, name='x')
    array = np.array(failing, dtype=dtype)
    with pytest.raises(ValueError, match=re.escape(strict)):
        check(array, bound, name='x')
    with pytest.raises(ValueError, match=re.escape(inclusive)):
        check(array, bound, strict=False, name='x')


@pytest.mark.parametrize('check', [check_greater_than, check_less_than])
@pytest.mark.parametrize('strict', [True, False])
@pytest.mark.parametrize('array', [[1.0, np.nan], np.array([np.nan]), np.nan, (np.nan, -1.0)])
def test_comparisons_reject_nan(check, strict, array):
    word = 'greater' if check is check_greater_than else 'less'
    match = f'values must all be {word} than {"" if strict else "or equal to "}0.'
    with pytest.raises(ValueError, match=re.escape(match)):
        check(array, 0, strict=strict)


def test_comparisons_of_signed_zero_and_infinity():
    zeros = np.array([-0.0, 0.0])
    assert check_greater_than(zeros, 0, strict=False) is zeros
    assert check_less_than(zeros, -0.0, strict=False) is zeros
    with pytest.raises(ValueError, match='greater than 0'):
        check_greater_than(zeros, 0)
    with pytest.raises(ValueError, match=re.escape('less than -0.0.')):
        check_less_than(zeros, -0.0)
    infinite = np.array([np.inf])
    assert check_greater_than(infinite, 1e308) is infinite
    with pytest.raises(ValueError, match='greater than inf'):
        check_greater_than(infinite, np.inf)
    assert check_greater_than(infinite, np.inf, strict=False) is infinite


def test_comparisons_of_unsigned_values_with_a_negative_bound():
    array = np.array([0, 2**64 - 1], dtype=np.uint64)
    assert check_greater_than(array, -1) is array
    assert check_greater_than(array, -(2**63)) is array
    with pytest.raises(ValueError, match='less than -1'):
        check_less_than(array, -1)
    with pytest.raises(ValueError, match='less than or equal to -1'):
        check_less_than(array, -1, strict=False)


@pytest.mark.parametrize('value', [2**63 - 1, -(2**63), 2**63, 2**64, 2.5, np.float32(2)])
def test_comparison_bounds_of_every_kind(value):
    array = np.array([0.5])
    if value > 0:
        assert check_less_than(array, value) is array
        with pytest.raises(ValueError, match=re.escape(f'greater than {value}.')):
            check_greater_than(array, value)
    else:
        assert check_greater_than(array, value) is array
        with pytest.raises(ValueError, match=re.escape(f'less than {value}.')):
            check_less_than(array, value)


@pytest.mark.parametrize('value', ['a', None, [1, 2], 1j, np.array([1, 2])])
def test_comparison_bound_must_be_a_real_number(value):
    with pytest.raises((TypeError, ValueError)):
        check_greater_than([1, 2], value)
    with pytest.raises((TypeError, ValueError)):
        check_less_than([1, 2], value, strict=False)


def test_comparison_bound_must_not_be_a_boolean():
    with pytest.raises(TypeError, match='Value must have real numbers'):
        check_greater_than([5, 6], True)
    with pytest.raises(TypeError, match='Value must have real numbers'):
        check_less_than([0], True)


def test_exact_length_beyond_every_array_dtype_is_rejected():
    with pytest.raises(ValueError, match='must have a length equal to'):
        check_length([1, 2], exact_length=10**400)


def test_strict_comparison_of_objects():
    numbers = np.array([1, 2], dtype=object)
    assert check_greater_than(numbers, 0) is numbers
    assert check_less_than(numbers, 3) is numbers


@pytest.mark.parametrize('ndim', [1, 2, 3])
def test_check_sorted_on_each_axis(ndim):
    shape = (2, 3, 4)[:ndim]
    array = np.arange(np.prod(shape)).reshape(shape)
    for axis in [None, *range(-ndim, ndim)]:
        assert check_sorted(array, axis=axis, strict=True) is array
        swapped = np.flip(array, axis=axis)
        assert check_sorted(swapped, axis=axis, ascending=False, strict=True) is swapped
        with pytest.raises(ValueError, match='must be sorted in ascending order'):
            check_sorted(swapped, axis=axis)
        for other in set(range(ndim)) - {np.arange(ndim)[axis] if axis is not None else None}:
            if axis is not None:
                assert check_sorted(np.flip(array, axis=other), axis=axis) is not None


def test_check_sorted_only_compares_along_the_axis():
    array = np.array([[1, 2], [0, 3]])
    assert check_sorted(array) is array
    assert check_sorted(array, axis=-1) is array
    assert check_sorted(array, axis=1) is array
    assert check_sorted(array, axis=np.int64(-1)) is array
    for axis in (0, -2, None, np.int64(0)):
        with pytest.raises(ValueError, match='must be sorted in ascending order'):
            check_sorted(array, axis=axis)


def test_check_sorted_of_non_contiguous_arrays():
    reverse = np.arange(6.0)[::-1]
    assert check_sorted(reverse, ascending=False, strict=True) is reverse
    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        check_sorted(reverse)
    columns = np.asfortranarray(np.arange(6).reshape(2, 3))
    assert check_sorted(columns, axis=0, strict=True) is columns


def test_check_sorted_axis_none_on_a_matrix():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', PendingDeprecationWarning)
        matrix = np.matrix([[3.0, 1.0]])
    assert check_sorted(matrix, axis=None) is matrix
    with pytest.raises(ValueError, match='must be sorted in ascending order'):
        check_sorted(matrix)


UNIQUE_SIZES = [
    5,
    _MIN_SIZE_TO_TEST_ORDER - 1,
    _MIN_SIZE_TO_TEST_ORDER,
    _MIN_SIZE_TO_TEST_ORDER + 1,
]


@pytest.mark.parametrize('size', UNIQUE_SIZES)
@pytest.mark.parametrize('dtype', [np.int16, np.uint64, np.float32, np.float64, '>f8', '>i4'])
def test_check_unique_on_sorted_and_unsorted_input(size, dtype):
    ascending = np.arange(size).astype(dtype)
    shuffled = np.random.default_rng(0).permutation(ascending)
    for array in (ascending, ascending[::-1], shuffled, ascending.reshape(1, -1), ascending[::2]):
        assert check_unique(array) is array
        assert check_unique(array, equal_nan=False) is array
    for index in (0, size // 2, size - 2):
        repeated = ascending.copy()
        repeated[index + 1] = repeated[index]
        for array in (repeated, repeated[::-1], np.random.default_rng(1).permutation(repeated)):
            with pytest.raises(ValueError, match='must not contain duplicate values'):
                check_unique(array)


@pytest.mark.parametrize('size', UNIQUE_SIZES)
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.longdouble])
def test_check_unique_on_sorted_input_with_nan(size, dtype):
    ascending = np.arange(size).astype(dtype)
    for index in (0, 1, -1):
        one = ascending.copy()
        one[index] = np.nan
        assert check_unique(one) is one
        assert check_unique(one, equal_nan=False) is one
        two = one.copy()
        two[-2] = np.nan
        assert check_unique(two, equal_nan=False) is two
        with pytest.raises(ValueError, match='must not contain duplicate values'):
            check_unique(two)
    zeros = ascending.copy()
    zeros[:2] = [-0.0, 0.0]
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        check_unique(zeros)
    infinite = ascending.copy()
    infinite[[0, -1]] = [-np.inf, np.inf]
    assert check_unique(infinite) is infinite


def test_check_unique_on_large_arrays_of_every_layout_and_kind():
    size = 2 * _MIN_SIZE_TO_TEST_ORDER
    ascending = np.arange(size)
    grid = ascending.reshape(2, -1)
    for array in (grid, grid.T, np.asfortranarray(grid), ascending.reshape(2, 2, -1)):
        assert check_unique(array) is array
    repeated = grid.copy()
    repeated[1, 0] = repeated[0, -1]
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        check_unique(repeated)
    extremes = np.arange(size, dtype=np.uint64) + np.uint64(2**64 - size)
    assert check_unique(extremes) is extremes
    subclass = NdarraySubclass(ascending)
    assert check_unique(subclass) is subclass
    masked = np.ma.masked_array(ascending, mask=ascending > 5)
    assert check_unique(masked) is masked
    for other in (ascending.astype(complex), ascending.astype(str), ascending > size):
        if other.dtype.kind == 'b':
            with pytest.raises(ValueError, match='must not contain duplicate values'):
                check_unique(other)
        else:
            assert check_unique(other) is other
    values = list(range(size))
    assert check_unique(values) is values
    with pytest.raises(ValueError, match='must not contain duplicate values'):
        check_unique([*values, 0])


INTEGER_DTYPES = ['i1', 'i2', 'i4', 'i8', 'u1', 'u2', 'u4', 'u8', '>i2', '>u8']


@pytest.mark.parametrize('dtype', INTEGER_DTYPES)
def test_check_integer_accepts_every_integer_dtype(dtype):
    info = np.iinfo(dtype)
    arrays = [
        np.array([info.min, 0, info.max], dtype=dtype),
        np.array([], dtype=dtype),
        np.array(info.max, dtype=dtype),
        np.arange(12, dtype=dtype).reshape(3, 4)[::2, ::-1],
        NdarraySubclass(np.array([1, 2], dtype=dtype)),
        np.ma.masked_array(np.array([1, 2], dtype=dtype), mask=[True, False]),
    ]
    for array in arrays:
        assert check_integer(array) is array
        assert check_integer(array, strict=True) is array
        assert validate_array(array, must_be_integer=True) is array


def test_check_integer_on_other_dtypes():
    whole = np.array([1.0, -2.0, 0.0, -0.0, 1e300])
    assert check_integer(whole) is whole
    for values in ([1.5], [np.nan], [1.0, 2.5]):
        with pytest.raises(ValueError, match='must have integer-like values'):
            check_integer(np.array(values))
    with pytest.raises(TypeError, match='must have a dtype that is a subtype of'):
        check_integer(whole, strict=True)
    assert check_integer(7) == 7
    assert check_integer([1, 2]) == [1, 2]
    assert check_integer(2**70) == 2**70
    with pytest.raises(TypeError):
        check_integer(np.array(['a']))


TUPLE_CASES = [
    (np.array(1.5), 1.5),
    (np.array(2), 2),
    (np.array(True), True),
    (np.array('a'), 'a'),
    (np.array([1.5, 2.5]), (1.5, 2.5)),
    (np.array([1, 2], dtype=np.uint8), (1, 2)),
    (np.array([True, False]), (True, False)),
    (np.array(['a', 'b']), ('a', 'b')),
    (np.array([1.0, 2.0], dtype='>f4'), (1.0, 2.0)),
    (np.array([]), ()),
    (np.arange(6.0).reshape(2, 3), ((0.0, 1.0, 2.0), (3.0, 4.0, 5.0))),
    (np.arange(6).reshape(2, 3)[:, ::2], ((0, 2), (3, 5))),
    (np.asfortranarray(np.arange(4).reshape(2, 2)), ((0, 1), (2, 3))),
    (np.array([['a'], ['b']]), (('a',), ('b',))),
    (np.zeros((0, 3)), ()),
    (np.zeros((3, 0)), ((), (), ())),
    (np.arange(8).reshape(2, 2, 2), (((0, 1), (2, 3)), ((4, 5), (6, 7)))),
    (np.zeros((2, 0, 3)), ((), ())),
    (np.zeros((1, 1, 1, 1)), ((((0.0,),),),)),
    (NdarraySubclass([[1, 2]]), ((1, 2),)),
    (np.ma.masked_array([1.0, 2.0], mask=[False, True]), (1.0, None)),
]


def nested_types(obj):
    """Return the types of an object and of everything nested in it."""
    if isinstance(obj, (tuple, list)):
        return (type(obj), [nested_types(item) for item in obj])
    return type(obj)


@pytest.mark.parametrize(('array', 'expected'), TUPLE_CASES)
def test_to_tuple_nesting_and_element_types(array, expected):
    for result in (
        _cast_to_tuple(array),
        validate_array(array, to_tuple=True, must_be_real=False),
    ):
        assert result == expected
        assert nested_types(result) == nested_types(expected)
    as_list = validate_array(array, to_list=True, must_be_real=False)
    assert nested_types(as_list) == nested_types(_cast_to_list(array))


def test_cast_to_tuple_of_sequences_and_objects():
    assert _cast_to_tuple([[1, 2], [3, 4]]) == ((1, 2), (3, 4))
    assert _cast_to_tuple((1.5,)) == (1.5,)
    assert _cast_to_tuple(3) == 3
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        _cast_to_tuple(np.array([1, 2], dtype=object))
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        _cast_to_tuple(np.array([[1, None]], dtype=object))


@pytest.mark.parametrize('sized', [[1, 2, 3], (1, 2, 3), 'abc', np.zeros((3, 2)), range(3)])
def test_check_length_with_one_exact_length(sized):
    assert check_length(sized, exact_length=3) is sized
    assert check_length(sized, 3) is sized
    for wrong in (2, 0, 2**63 - 1, 2**63, 2**70):
        match = f'Array must have a length equal to {wrong}. Got length 3 instead.'
        with pytest.raises(ValueError, match=re.escape(match)):
            check_length(sized, exact_length=wrong)
    match = 'exact_length must be greater than or equal to 0. Got -3 instead.'
    with pytest.raises(ValueError, match=match):
        check_length(sized, exact_length=-3)


def test_check_length_with_exact_lengths_that_are_not_python_ints():
    assert check_length([1, 2, 3], exact_length=np.int64(3)) == [1, 2, 3]
    for wrong in (3.0, 2.5, True, '3'):
        with pytest.raises(TypeError, match='exact_length must be an integer'):
            check_length([1, 2, 3], exact_length=wrong)


@pytest.mark.parametrize(
    ('array', 'ndim'),
    [(1.5, 0), ([1, 2], 1), (np.eye(3), 2), (np.zeros((1, 2, 3)), 3), ([[]], 2), ('abc', 0)],
)
def test_check_ndim_with_one_number_of_dimensions(array, ndim):
    assert check_ndim(array, ndim) is array
    for wrong in (ndim + 1, 2**63 - 1, 2**63):
        match = f'x must have {wrong} dimension{"s" * (wrong != 1)}. Got {ndim} instead.'
        with pytest.raises(ValueError, match=re.escape(match)):
            check_ndim(array, wrong, name='x')
    with pytest.raises(
        ValueError, match=re.escape('ndim must be greater than or equal to 0. Got -1 instead')
    ):
        check_ndim(array, -1, name='x')


def test_check_ndim_rejects_what_is_not_an_array_or_a_number_of_dimensions():
    with pytest.raises(TypeError, match='Object arrays are not supported'):
        check_ndim(np.array([1], dtype=object), 1)
    with pytest.raises(ValueError, match='Array cannot be cast'):
        check_ndim([[1, 2], [3]], 1)
    for wrong in (True, 1.0, 2.0):
        with pytest.raises(TypeError, match='ndim must be an integer'):
            check_ndim(np.eye(3), wrong)


SPECIAL_VALUES = [
    np.nan, struct.unpack('<d', struct.pack('<Q', 0x7FF8000000ABCDEF))[0], np.inf, -np.inf, -0.0,
    5e-324, 1.7976931348623157e308, 1 / 3, -1e-310, 2.0**63, 0.1, -7.0, 1e-5, 3.0, 0.0, 1.0,
]  # fmt: skip


@needs_vtk
@pytest.mark.parametrize('size', [3, 4])
def test_array_from_vtkmatrix_copies_every_bit(size):
    expected = np.array(SPECIAL_VALUES[: size * size]).reshape(size, size)
    matrix = vtkMatrix3x3() if size == 3 else vtkMatrix4x4()
    matrix.DeepCopy(expected.ravel().tolist())
    elements = [[matrix.GetElement(i, j) for j in range(size)] for i in range(size)]
    actual = _array_from_vtkmatrix(matrix, shape=(size, size))
    assert actual.tobytes() == expected.tobytes()
    assert actual.tobytes() == np.array(elements).tobytes()
    assert type(actual) is np.ndarray
    assert actual.dtype == np.dtype(np.float64)
    assert actual.shape == (size, size)
    assert actual.flags.owndata
    assert actual.flags.c_contiguous
    assert actual.flags.writeable


@pytest.mark.parametrize('data', ['_p_double', '_p_double_pointer', (1.0, 2.0), [1.0] * 9])
def test_array_from_vtkmatrix_reads_elements_without_whole_data(data):
    class Matrix:
        """A matrix whose data is not a tuple of all its elements."""

        def GetData(self):  # noqa: N802
            return data

        def GetElement(self, i, j):  # noqa: N802
            return 10.0 * i + j

    actual = _array_from_vtkmatrix(Matrix(), shape=(3, 3))
    assert np.array_equal(actual, [[0, 1, 2], [10, 11, 12], [20, 21, 22]])


def transform_objects():
    """Return VTK and SciPy transforms with the 4x4 and 3x3 arrays they stand for."""
    cases = []
    if HAS_VTK:
        values3 = np.array(SPECIAL_VALUES[:9]).reshape(3, 3)
        values4 = np.arange(16.0).reshape(4, 4) / 7
        padded = np.eye(4)
        padded[:3, :3] = values3
        transform = vtkTransform()
        transform.Translate(1, 2, 3)
        transform.Scale(2, 3, 4)
        moved = np.diag([2.0, 3.0, 4.0, 1.0])
        moved[:3, 3] = [1, 2, 3]
        cases += [
            pytest.param(
                lambda: vtkmatrix_from_array(values3), padded, values3, id='vtkMatrix3x3'
            ),
            pytest.param(lambda: vtkmatrix_from_array(values4), values4, None, id='vtkMatrix4x4'),
            pytest.param(lambda: transform, moved, None, id='vtkTransform'),
        ]
    if HAS_SCIPY:
        rotation = Rotation.from_euler('xyz', [10, 20, 30], degrees=True)
        matrix = rotation.as_matrix()
        padded_rotation = np.eye(4)
        padded_rotation[:3, :3] = matrix
        cases.append(pytest.param(lambda: rotation, padded_rotation, matrix, id='Rotation'))
    return cases


def assert_new_float64_array(actual, expected):
    """Assert that a result is a new float64 array with exactly the expected bytes."""
    assert type(actual) is np.ndarray
    assert actual.dtype == np.dtype(np.float64)
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()
    assert actual.flags.c_contiguous
    assert actual.flags.writeable


@pytest.mark.parametrize(('make', 'expected4', 'expected3'), transform_objects())
@pytest.mark.parametrize('must_be_finite', [True, False])
def test_transform_objects_on_the_first_and_later_calls(
    make, expected4, expected3, must_be_finite
):
    transform = make()
    for name in ('vtkMatrix3x3', 'vtkMatrix4x4', 'vtkTransform', 'Rotation'):
        vars(_lazy_import).pop(name, None)
    rejected = must_be_finite and not np.isfinite(expected4).all()
    for _ in range(3):
        if rejected:
            for function in (validate_transform4x4, validate_transform3x3):
                with pytest.raises(ValueError, match='Transform must have finite values'):
                    function(transform)
            continue
        actual = validate_transform4x4(transform, must_be_finite=must_be_finite)
        assert_new_float64_array(actual, expected4)
        if expected3 is None:
            with pytest.raises(TypeError, match='Input transform must be one of'):
                validate_transform3x3(transform, must_be_finite=must_be_finite)
        else:
            actual = validate_transform3x3(transform, must_be_finite=must_be_finite)
            assert_new_float64_array(actual, expected3)
    with pytest.raises(TypeError, match='Name must be an instance of'):
        validate_transform4x4(transform, name=1)
    with pytest.raises(TypeError, match='Name must be an instance of'):
        validate_transform3x3(transform, name=1)


@needs_vtk
def test_transform_subclasses_of_vtk_classes():
    class Matrix(vtkMatrix4x4):
        """A subclass of a VTK matrix."""

    class Transform(vtkTransform):
        """A subclass of a VTK transform."""

    for _ in range(2):
        assert np.array_equal(validate_transform4x4(Matrix()), np.eye(4))
        assert np.array_equal(validate_transform4x4(Transform()), np.eye(4))


@needs_scipy
def test_transform_rejects_several_rotations():
    for _ in range(2):
        for count in (1, 2):
            rotations = Rotation.from_euler('z', [[10]] * count, degrees=True)
            match = f'Transform must have shape (3, 3). Got shape ({count}, 3, 3) instead.'
            with pytest.raises(ValueError, match=re.escape(match)):
                validate_transform3x3(rotations)
            with pytest.raises(ValueError, match=re.escape(match)):
                validate_transform4x4(rotations)


@needs_scipy
def test_transform_rejects_an_empty_stack_of_rotations():
    validate_transform4x4(Rotation.from_euler('z', 90, degrees=True))
    try:
        rotations = Rotation.from_matrix(np.zeros((0, 3, 3)))
    except ValueError:
        pytest.skip('This SciPy has no empty rotations')
    with pytest.raises(ValueError, match=r'Transform must have shape .* Got shape \(0,\) instead'):
        validate_transform4x4(rotations)


def test_transforms_of_arrays_import_no_optional_dependency():
    code = """
import sys
import numpy as np
import pyvista_validation as pv
from pyvista_validation import _lazy_import

for _ in range(2):
    pv.validate_transform4x4(np.eye(4))
    pv.validate_transform4x4(np.eye(3).tolist())
    pv.validate_transform3x3(np.eye(3))
    pv.validate_transform3x3(tuple(map(tuple, np.eye(3))))
    pv.validate_rotation(np.eye(3))
    pv.validate_axes([1, 0, 0], [0, 1, 0])
assert 'vtkmodules' not in sys.modules
assert 'scipy' not in sys.modules
assert not {'vtkMatrix3x3', 'vtkMatrix4x4', 'vtkTransform', 'Rotation'} & set(vars(_lazy_import))
"""
    for accelerate in ('true', 'false'):
        env = {**os.environ, 'PYVISTA_VALIDATION_ACCELERATE': accelerate}
        assert subprocess.run([sys.executable, '-c', code], check=False, env=env).returncode == 0


def test_one_of_joins_values_as_a_phrase():
    assert _one_of(['a']) == 'a'
    assert _one_of(['a', 'b']) == 'a or b'
    assert _one_of(['a', 'b', 'c']) == 'a, b or c'
    assert _one_of([]) == 'one of []'


def test_shape_text_names_each_size_that_can_vary():
    assert _shape_text(()) == '()'
    assert _shape_text((3,)) == '(3,)'
    assert _shape_text((-1,)) == '(N,)'
    assert _shape_text((-1, 3, -1)) == '(N, 3, M)'
    assert _shape_text((-1,) * 10) == '(N, M, L, K, J, I, H, G, -1, -1)'


@pytest.mark.parametrize(
    ('check', 'message'),
    [
        (lambda: check_finite([1, np.nan, np.inf]), 'Array must have finite values. Got nan'),
        (lambda: check_integer([1, 2.5, 3.5]), 'Array must have integer-like values. Got 2.5'),
        (lambda: check_nonnegative([-1, -2]), 'greater than or equal to 0. Got -2'),
        (lambda: check_less_than([1, 9, 5], 3), 'less than 3. Got 9'),
        (lambda: check_greater_than([1.0, np.nan], 0), 'greater than 0. Got nan'),
        (lambda: check_range([0, 9, -4], [0, 5]), 'greater than or equal to 0. Got -4'),
        (lambda: check_less_than(HUGE, 1), f'less than 1. Got {HUGE}'),
        (lambda: check_unique([3, 1, 3, 1]), 'duplicate values. Got 1 more than once.'),
        (lambda: check_unique(['b', 'b']), "duplicate values. Got 'b' more than once."),
        (lambda: check_unique([2, np.nan, np.nan]), 'duplicate values. Got nan more than once.'),
        (lambda: validate_array([1, 2.5], dtype_out=int), 'to have dtype int64. Got 2.5'),
        (lambda: validate_array([1, 300], dtype_out='uint8'), 'to have dtype uint8. Got 300'),
        (lambda: validate_array([-5, 300], dtype_out='uint8'), 'to have dtype uint8. Got -5'),
        (lambda: validate_arrayN_unsigned([1, 300], dtype_out='uint8'), 'Got 300'),
        (
            lambda: validate_array([np.array(300), np.array(1)], dtype_out='uint8'),
            'to have dtype uint8. Got 300 instead.',
        ),
        (lambda: check_unique(np.array([True, True])), 'Got True more than once.'),
        (lambda: check_unique(np.array([(1, 2), (1, 2)], 'i,i')), 'Got (1, 2) more than once.'),
        (
            lambda: check_unique(np.ma.masked_array([1, 1, 3, 3], mask=[1, 1, 0, 0])),
            'Got 3 more than once.',
        ),
        (lambda: check_ndim([[[1]]], [1, 2]), 'must have 1 or 2 dimensions. Got 3 instead.'),
        (lambda: check_length([[1]], must_be_1d=True, name='x'), 'x must have shape (N,).'),
        (lambda: check_contains('', must_contain='z'), "Input must be in ''. Got 'z' instead."),
        (
            lambda: check_length(np.array('a'), 2, allow_scalar=True),
            'equal to 2. Got a single value instead.',
        ),
        (lambda: check_shape([1], []), 'must have shape one of []. Got shape (1,) instead.'),
        (
            lambda: check_length(5, exact_length=2, allow_scalar=True),
            'to 2. Got a single number instead',
        ),
        (
            lambda: check_length(np.array(5), min_length=2, allow_scalar=True),
            '2. Got a single number instead',
        ),
        (lambda: validate_array(5, must_have_length=2), 'equal to 2. Got a single number instead'),
        (lambda: check_unique([1, 2, 2]), 'Got 2 more than once.'),
        (
            lambda: check_less_than(np.float32([0.1]), 0.1),
            'less than 0.1. Got 0.10000000149011612 instead.',
        ),
        (
            lambda: check_greater_than(np.float32([0.7]), 0.7),
            'greater than 0.7. Got 0.699999988079071 instead.',
        ),
        (lambda: check_shape([1], (2, -2)), 'greater than or equal to -1. Got -2 instead.'),
        (lambda: validate_dimensionality([7]), "'2D' or '3D'. Got [7] instead."),
        (lambda: validate_array([1, 2], broadcast_to=4), 'cannot be broadcast to (4,).'),
        (
            lambda: validate_dimensionality(2.5, must_be_in_range=[0, 100]),
            'must have integer-like values. Got 2.5 instead.',
        ),
        (
            lambda: validate_array([1], must_be_in_range=[np.nan, 1], name='Range'),
            'must_be_in_range',
        ),
        (lambda: check_range([5], ['b', 'a']), 'must be sorted in ascending order.'),
    ],
)
def test_message_shows_the_value_that_failed(check, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        check()


@pytest.mark.parametrize(
    ('check', 'array'),
    [
        (check_finite, np.ma.masked_array([np.inf, np.nan, 2.0], mask=[True, False, False])),
        (check_integer, np.ma.masked_array([1.5, 2.5, 2.0], mask=[True, False, False])),
    ],
)
def test_message_never_shows_a_masked_value(check, array):
    shown = array.data[1]
    with pytest.raises(ValueError, match=rf'values\. Got {shown} instead\.$'):
        check(array)


@pytest.mark.parametrize(
    'array',
    [
        np.ma.masked_array([1, 2], mask=True),
        np.ma.masked_array([1, 1], mask=True),
        np.ma.masked_array([1, 2.5, np.nan], mask=[False, True, False]),
    ],
)
def test_masked_values_are_no_duplicates(array):
    assert check_unique(array) is array


def test_first_failed_value_is_never_a_masked_one():
    array = np.ma.masked_array([-5, -3], mask=[True, False])
    assert _got_first(array, array >= 0) == ' Got -3 instead.'


def test_integer_limit_is_blamed_only_on_a_value_beyond_it():
    top = 2**63 - 1
    with pytest.raises(
        ValueError, match=re.escape('must all be integers to have dtype int64. Got 1.5')
    ):
        validate_array([top, 1.5], dtype_out=int)
    with pytest.raises(ValueError, match=f'less than or equal to {top} .* Got {top + 1} instead'):
        validate_array([top + 1, 1.5], dtype_out=int)


def test_message_of_a_ragged_sequence_says_so():
    match = re.escape(
        "cannot be cast as <class 'numpy.ndarray'>. Its items have different shapes."
    )
    with pytest.raises(ValueError, match=match):
        validate_array([[1], [1, 2]])


def test_reshape_and_broadcast_messages_name_the_array():
    match = re.escape('x with shape (3,) cannot be reshaped to (2, N).')
    with pytest.raises(ValueError, match=match):
        validate_array([1, 2, 3], reshape_to=(2, -1), name='x')
    match = re.escape('x with shape (3,) cannot be broadcast to (2, 2).')
    with pytest.raises(ValueError, match=match):
        validate_array([1, 2, 3], broadcast_to=(2, 2), name='x')


def test_range_message_names_the_option_and_nan():
    match = re.escape('must_be_in_range must not contain NaN. Got [nan, 1] instead.')
    with pytest.raises(ValueError, match=match):
        validate_array([1], must_be_in_range=[np.nan, 1])
    with pytest.raises(ValueError, match='Range must not contain NaN'):
        check_range([1], [0.0, np.nan])


def test_ndim_is_checked_before_shape_and_length():
    options = {'must_have_ndim': 2, 'must_have_shape': (-1, 3), 'must_have_length': 4}
    with pytest.raises(ValueError, match=re.escape('must have 2 dimensions. Got 1')):
        validate_array([1, 2], **options)
    with pytest.raises(ValueError, match=re.escape('must have shape (N, 3). Got shape (1, 2)')):
        validate_array([[1, 2]], **options)
    with pytest.raises(ValueError, match=re.escape('must have a length equal to 4. Got length 1')):
        validate_array([[1, 2, 3]], **options)


@pytest.mark.parametrize(
    ('options', 'message'),
    [
        (
            {'must_have_ndim': 2, 'must_have_shape': 2},
            (
                'must_have_ndim=2 and must_have_shape=(2,) cannot both be met. '
                'Shape (2,) has 1 dimension.'
            ),
        ),
        (
            {'must_have_ndim': [0, 3], 'must_have_shape': [2, (-1, 3)]},
            (
                'must_have_ndim=(0, 3) and must_have_shape=[(2,), (N, 3)] cannot both be met. '
                'The shape always has 1 or 2 dimensions.'
            ),
        ),
        (
            {'must_have_ndim': 2, 'broadcast_to': 3},
            'must_have_ndim=2 and broadcast_to=(3,) cannot both be met.',
        ),
        (
            {'must_have_ndim': 0, 'must_have_length': 2},
            (
                'must_have_ndim=0 and must_have_length=2 cannot both be met. '
                'A scalar counts as length 1.'
            ),
        ),
        (
            {'must_have_shape': 3, 'must_have_length': [1, 4]},
            (
                'must_have_shape=(3,) and must_have_length=(1, 4) cannot both be met. '
                'The length is always 3.'
            ),
        ),
        (
            {'must_have_shape': [3, (4, 1)], 'must_have_min_length': 5},
            'must_have_shape=[(3,), (4, 1)] and must_have_min_length=5 cannot both be met.',
        ),
        (
            {'must_have_shape': 2, 'must_have_max_length': 1},
            (
                'must_have_shape=(2,) and must_have_max_length=1 cannot both be met. '
                'The length is always 2.'
            ),
        ),
        (
            {'must_have_shape': 3, 'reshape_to': (2, 2)},
            (
                'must_have_shape=(3,) and reshape_to=(2, 2) cannot both be met. '
                'Shape (3,) has 3 elements, not 4.'
            ),
        ),
        (
            {'must_have_shape': (-1, 3), 'reshape_to': (2, 2)},
            'must_have_shape=(N, 3) and reshape_to=(2, 2) cannot both be met.',
        ),
        (
            {'must_have_shape': 3, 'broadcast_to': (2, 2)},
            'must_have_shape=(3,) and broadcast_to=(2, 2) cannot both be met.',
        ),
        (
            {'reshape_to': (3, 1), 'broadcast_to': (2, 2)},
            'reshape_to=(3, 1) and broadcast_to=(2, 2) cannot both be met.',
        ),
        (
            {'broadcast_to': (2, 3), 'must_have_length': 3},
            (
                'broadcast_to=(2, 3) and must_have_length=3 cannot both be met. '
                'The length is always 2.'
            ),
        ),
        (
            {'must_have_length': [1, 2], 'must_have_min_length': 3},
            'must_have_length=(1, 2) and must_have_min_length=3 cannot both be met.',
        ),
        (
            {'must_have_length': 3, 'must_have_max_length': 2},
            'must_have_length=3 and must_have_max_length=2 cannot both be met.',
        ),
        ({'reshape_to': (-1, -1)}, 'reshape_to can have only one -1. Got (-1, -1) instead.'),
        (
            {'broadcast_to': (-1, 3)},
            'broadcast_to values must be greater than or equal to 0. Got -1 instead.',
        ),
        (
            {'must_have_ndim': -1},
            'must_have_ndim must be greater than or equal to 0. Got -1 instead.',
        ),
        (
            {'must_have_length': -2},
            'must_have_length must be greater than or equal to 0. Got -2 instead.',
        ),
        (
            {'must_have_max_length': -1},
            'must_have_max_length must be greater than or equal to 0. Got -1 instead.',
        ),
    ],
)
@pytest.mark.parametrize('array', [5, [1, 2], [1, 2, 3, 4, 5], [[1, 2], [3, 4]]])
def test_options_that_conflict_are_named(array, options, message):
    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        validate_array(array, **options)


@pytest.mark.parametrize(
    ('options', 'error', 'message'),
    [
        ({'must_have_length': 'a'}, TypeError, 'must_have_length must be an integer'),
        ({'must_have_max_length': 1.5}, TypeError, 'must_have_max_length must be an integer'),
        ({'must_have_shape': 1.5}, TypeError, 'must_have_shape must be an integer'),
        ({'must_have_shape': (1.5,)}, TypeError, 'must_have_shape must be an integer'),
        ({'reshape_to': (2, -2)}, ValueError, 'reshape_to values must all be greater than'),
    ],
)
def test_an_invalid_option_is_reported_before_any_other_failure(options, error, message):
    with pytest.raises(error, match=message):
        validate_array([1, 2], must_have_ndim=3, **options)
    with pytest.raises(error, match=message):
        validate_array([1, 2], must_have_ndim=3, broadcast_to=1, **options)


def test_options_that_some_array_can_meet_are_no_conflict():
    choices = {
        'must_have_ndim': (None, 0, 1, (1, 2)),
        'must_have_shape': (None, (), 2, (-1, 3), [(), -1, (1, -1)]),
        'reshape_to': (None, -1, (2, 3), (3, -1), 0),
        'broadcast_to': (None, 3, (2, 3)),
        'must_have_length': (None, 1, 3, (1, 2)),
    }
    shapes = [shape for n in range(3) for shape in itertools.product((0, 1, 2, 3, 6), repeat=n)]
    conflicts = set()
    for values in itertools.product(*choices.values()):
        options = dict(zip(choices, values, strict=True))
        error = _shape_option_error(**options)
        if error is None:
            continue
        message = str(error)
        # The options that the message names conflict by themselves, without the others
        named = tuple(
            (name, str(value)) for name, value in options.items() if f'{name}=' in message
        )
        assert len(named) >= 2
        fewest = {name: options[name] for name, _ in named}
        assert str(_shape_option_error(**fewest)) == message
        if named in conflicts:
            continue
        conflicts.add(named)
        for shape in shapes:
            with pytest.raises(ValueError, match=re.escape(message)):
                validate_array(np.zeros(shape), **fewest)
    assert len(conflicts) > 30


@pytest.mark.parametrize(
    ('options', 'message'),
    [
        (
            {'must_have_shape': (2, 3), 'reshape_to': -1, 'must_have_length': 2},
            (
                'must_have_shape=(2, 3), reshape_to=(-1,) and must_have_length=2 cannot all '
                'be met. The length is always 6.'
            ),
        ),
        (
            {'must_have_shape': (2, 3), 'reshape_to': 6, 'must_have_length': 2},
            'reshape_to=(6,) and must_have_length=2 cannot both be met. The length is always 6.',
        ),
        (
            {'must_have_length': (1, 5), 'must_have_min_length': 2, 'must_have_max_length': 4},
            (
                'must_have_length=(1, 5), must_have_min_length=2 and must_have_max_length=4 '
                'cannot all be met.'
            ),
        ),
        (
            {'must_have_shape': []},
            'must_have_shape must allow at least one value. Got [] instead.',
        ),
        ({'must_have_ndim': []}, 'must_have_ndim must allow at least one value. Got [] instead.'),
        (
            {'must_have_length': []},
            'must_have_length must allow at least one value. Got [] instead.',
        ),
        ({'reshape_to': (0, -1)}, 'reshape_to cannot have 0 and -1. Got (0, -1) instead.'),
        (
            {'broadcast_to': (), 'must_have_length': 2},
            (
                'broadcast_to=() and must_have_length=2 cannot both be met. '
                'A scalar counts as length 1.'
            ),
        ),
        (
            {'must_have_ndim': 1, 'must_have_shape': [3, (4, 1)], 'must_have_length': 4},
            (
                'must_have_ndim=1, must_have_shape=[(3,), (4, 1)] and must_have_length=4 '
                'cannot all be met. The length is always 3.'
            ),
        ),
        (
            {'must_have_shape': 3, 'reshape_to': (2, -1)},
            'must_have_shape=(3,) and reshape_to=(2, -1) cannot both be met.',
        ),
        (
            {'must_have_shape': (0, -1), 'reshape_to': 2},
            'must_have_shape=(0, N) and reshape_to=(2,) cannot both be met.',
        ),
        (
            {'must_have_ndim': 3, 'broadcast_to': (2, 2)},
            'must_have_ndim=3 and broadcast_to=(2, 2) cannot both be met.',
        ),
        (
            {'must_have_shape': [(), 2], 'must_have_length': 3},
            'must_have_shape=[(), (2,)] and must_have_length=3 cannot both be met.',
        ),
        (
            {'must_have_length': -1, 'must_have_min_length': -2},
            'must_have_length must be greater than or equal to 0. Got -1 instead.',
        ),
        (
            {'broadcast_to': (3, -1)},
            'broadcast_to values must be greater than or equal to 0. Got -1 instead.',
        ),
        (
            {'must_have_ndim': [-3, -1]},
            'must_have_ndim must be greater than or equal to 0. Got -1 instead.',
        ),
        (
            {'must_have_shape': [3, 5], 'reshape_to': (2, 2)},
            'must_have_shape=[(3,), (5,)] and reshape_to=(2, 2) cannot both be met.',
        ),
        (
            {'must_have_shape': 3, 'reshape_to': ()},
            (
                'must_have_shape=(3,) and reshape_to=() cannot both be met. '
                'Shape (3,) has 3 elements, not 1.'
            ),
        ),
        (
            {'must_have_ndim': 5, 'broadcast_to': (1, 1, 1, 1)},
            'must_have_ndim=5 and broadcast_to=(1, 1, 1, 1) cannot both be met.',
        ),
    ],
)
def test_conflict_names_the_fewest_options(options, message):
    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        validate_array([[1, 2, 3], [4, 5, 6]], **options)


@pytest.mark.parametrize(
    ('check', 'message'),
    [
        (
            lambda: validate_number(5, must_have_length=3),
            'must_have_length=3 cannot be met. A scalar counts as length 1.',
        ),
        (
            lambda: validate_array3([1, 2, 3], must_have_length=4),
            'must_have_length=4 cannot be met. The length is always 3.',
        ),
        (
            lambda: validate_array3([1, 2, 3], must_have_ndim=3),
            'must_have_ndim=3 cannot be met. The shape always has 1 or 2 dimensions.',
        ),
        (
            lambda: validate_data_range([1, 2], must_have_min_length=3),
            'must_have_min_length=3 cannot be met. The length is always 2.',
        ),
        (
            lambda: validate_arrayN([1, 2], must_have_length=-1),
            'must_have_length must be greater than or equal to 0. Got -1 instead.',
        ),
        (
            lambda: validate_arrayN([1], must_have_min_length=3, must_have_max_length=2),
            'must_have_min_length=3 and must_have_max_length=2 cannot both be met.',
        ),
        (
            lambda: validate_dimensionality(4, must_have_length=2),
            'must_have_length=2 cannot be met. A scalar counts as length 1.',
        ),
        (
            lambda: validate_arrayN([1], must_have_ndim=3),
            'must_have_ndim=3 cannot be met. The shape always has 0, 1 or 2 dimensions.',
        ),
        (
            lambda: validate_array3(1, broadcast=True, must_have_length=1),
            'must_have_length=1 cannot be met. The length is always 3.',
        ),
    ],
)
def test_conflict_with_what_a_function_fixes_names_only_the_given_option(check, message):
    with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
        check()


def test_more_dimensions_than_numpy_allows_is_no_conflict():
    with pytest.raises(ValueError, match=f'must have {2**70} dimensions. Got 1 instead'):
        validate_array([1], must_have_ndim=2**70)


@pytest.mark.filterwarnings('ignore:the matrix subclass:PendingDeprecationWarning')
def test_message_shows_the_value_of_a_matrix():
    with pytest.raises(ValueError, match=re.escape('finite values. Got nan instead')):
        check_finite(np.matrix([[1.0, np.nan]]))
    with pytest.raises(ValueError, match=re.escape('integer-like values. Got 1.5 instead')):
        check_integer(np.matrix([[1, 1.5]]))
    with pytest.raises(ValueError, match=re.escape('to have dtype int64. Got 1.5 instead')):
        validate_array(np.matrix([[1, 1.5]]), dtype_out=int)
    with pytest.raises(ValueError, match=re.escape('duplicate values. Got nan more than once')):
        check_unique(np.matrix([[1, np.nan], [np.nan, 2]]))


def test_masked_array_is_no_shape():
    masked = np.ma.masked_array([3, 7], mask=[False, True])
    for option in ('must_have_shape', 'reshape_to', 'broadcast_to'):
        with pytest.raises(
            TypeError, match=f'{option} must be an integer or a (sequence|tuple) of'
        ):
            validate_array([3, 7, 1], **{option: masked})
    with pytest.raises(TypeError, match='Shape must be an integer or a tuple'):
        check_shape([1, 2, 3], masked)
    with pytest.raises(TypeError, match='ndim must be an integer or a sequence of integers'):
        check_ndim([1], np.ma.masked_array(1, mask=True))
    assert validate_array([1, 2], reshape_to=np.ma.masked_array([2, 1])).shape == (2, 1)


def test_bound_text_stands_in_the_same_order_to_the_limit():
    assert _bound_text(np.float32(0.1), 0.1) == '0.10000000149011612'
    assert _bound_text(np.float32(0.7), 0.7) == '0.699999988079071'
    assert _bound_text(np.float16(0.1), 0.1) == '0.0999755859375'
    assert _bound_text(np.float32(0.9), 0.1) == '0.9'
    assert _bound_text(np.float64(0.1), 0.05) == '0.1'
    assert _bound_text(2**70, 1) == str(2**70)


def test_dimensionality_message_lists_the_values_only_for_the_default_range():
    with pytest.raises(ValueError, match=re.escape("'2D' or '3D'. Got 7 instead")):
        validate_dimensionality(np.array(7))
    assert validate_dimensionality(50, must_be_in_range=[0, 100]) == 50
    with pytest.raises(ValueError, match='must_have_length=3 cannot be met'):
        validate_dimensionality(50, must_be_in_range=[0, 100], must_have_length=3)
    with pytest.raises(ValueError, match='must_be_in_range with 2 elements must be sorted'):
        validate_dimensionality(5, must_be_in_range=[3, 0])
    with pytest.raises(ValueError, match=re.escape('less than or equal to 1. Got 2 instead')):
        validate_dimensionality(2, must_be_in_range=[0, 1])


@pytest.mark.parametrize(
    ('rng', 'error', 'message'),
    [
        ([[1, 2], [3]], ValueError, 'Its items have different shapes.'),
        (['a', 'b'], TypeError, 'must have real numbers. Got dtype str instead.'),
    ],
)
def test_invalid_range_option_is_named(rng, error, message):
    match = f'^must_be_in_range .*{re.escape(message)}'
    with pytest.raises(error, match=match):
        validate_array([1], must_be_in_range=rng)


@pytest.mark.parametrize('rng', [['a', 'b'], [False, True], np.array([False, True])])
def test_invalid_range_is_not_blamed_on_a_value(rng):
    with pytest.raises(TypeError, match=r'^Range must have real numbers\. Got dtype'):
        check_range([5], rng)


def test_valid_range_of_objects_is_not_blamed():
    rng = np.array([1, 9], dtype=object)
    assert validate_array([5], must_be_in_range=rng) == 5
    with pytest.raises(ValueError, match=r'^Array values must all be .* equal to 9\. Got 50'):
        validate_array([50], must_be_in_range=rng)


def test_shape_of_any_size_can_be_reshaped_to_an_empty_one():
    assert validate_array(np.zeros((0, 3)), must_have_shape=(0, -1), reshape_to=0).shape == (0,)
    with pytest.raises(ValueError, match=re.escape('must have shape (0, N). Got shape (1, 3)')):
        validate_array(np.zeros((1, 3)), must_have_shape=(0, -1), reshape_to=0)


TEXT = ['a', 'b']
MIXED = np.array([1, 'a'], dtype=object)


@pytest.mark.parametrize(
    ('check', 'message'),
    [
        (lambda: check_finite(TEXT), 'Array must have numbers. Got dtype str'),
        (lambda: check_finite(MIXED, name='x'), 'x must have numbers. Got dtype object'),
        (lambda: check_integer(TEXT, name='x'), 'x must have real numbers. Got dtype str'),
        (lambda: check_integer([1j]), 'Array must have real numbers. Got dtype complex128'),
        (lambda: check_nonnegative(TEXT, name='x'), 'x must have real numbers. Got dtype str'),
        (lambda: check_greater_than(TEXT, 2**70), 'Array must have real numbers. Got dtype str'),
        (lambda: check_less_than(MIXED, 0), 'Array must have real numbers. Got dtype object'),
        (lambda: check_range(TEXT, [0, 1]), 'Array must have real numbers. Got dtype str'),
        (
            lambda: check_sorted(MIXED, name='x'),
            'x must have values that can be ordered. Got dtype object',
        ),
        (
            lambda: check_unique(MIXED, name='x'),
            'x must have values that can be ordered. Got dtype object',
        ),
        (
            lambda: validate_array(TEXT, must_be_real=False, must_be_finite=True),
            'Array must have numbers. Got dtype str',
        ),
    ],
)
def test_unsupported_dtype_is_named(check, message):
    with pytest.raises(TypeError, match=f'^{re.escape(message)} instead\\.$'):
        check()


@pytest.mark.parametrize(
    'check',
    [
        lambda array: check_shape(array, 3),
        lambda array: check_subdtype(array, float),
        lambda array: check_length(array, exact_length=2, must_be_1d=True),
        validate_dimensionality,
    ],
)
def test_items_of_different_shapes_are_reported(check):
    with pytest.raises(ValueError, match=r'Its items have different shapes\.$'):
        check([[1], [1, 2]])


@pytest.mark.parametrize('array', [[True], [1j], np.array(['2020'], 'M8[Y]')])
def test_finite_check_accepts_numbers_that_are_not_real(array):
    assert check_finite(array) is array


class Refusing(np.ndarray):
    """An array whose operations all fail."""

    def __array_ufunc__(self, *args, **kwargs):
        """Refuse every operation."""
        msg = 'not today'
        raise TypeError(msg)


@pytest.mark.parametrize('check', [check_finite, check_integer, check_nonnegative])
def test_error_from_an_array_subclass_is_kept(check):
    with pytest.raises(TypeError, match=r'^not today$') as error:
        check(np.array([-1.5, np.nan]).view(Refusing))
    assert error.value.__cause__ is None


def test_first_failed_value_follows_the_order_of_the_rows():
    array = np.asfortranarray([[1.0, np.inf], [np.nan, 1.0]])
    with pytest.raises(ValueError, match=r'Got inf instead\.$'):
        check_finite(array)


@pytest.mark.parametrize(
    ('check', 'message'),
    [
        (lambda: validate_number(None, name='radius'), 'Got None when casting radius to a NumPy'),
        (lambda: validate_array3([1, [2, 3]], name='center'), 'center cannot be cast as'),
        (lambda: check_finite(None, name='x'), 'Got None when casting x to a NumPy'),
        (lambda: check_shape(None, 3, name='x'), 'Got None when casting x to a NumPy'),
        (lambda: check_ndim([[1], [1, 2]], 1, name='x'), 'x cannot be cast as'),
        (lambda: check_range([1], [None, 1]), 'Got [None, 1] when casting Range to a NumPy'),
        (lambda: check_less_than(1, None), 'Got None when casting Value to a NumPy'),
        (lambda: check_less_than(None, 1, name='x'), 'Got None when casting x to a NumPy'),
        (lambda: check_greater_than(None, 1, name='x'), 'Got None when casting x to a NumPy'),
        (lambda: validate_dimensionality([[1], [1, 2]], name='dim'), 'dim cannot be cast as'),
        (
            lambda: validate_array([1], must_be_in_range=[None, 1]),
            'Got [None, 1] when casting must_be_in_range to a NumPy',
        ),
        (
            lambda: validate_array(2**70, to_list=True, dtype_out=bool, name='x'),
            'when casting x to a NumPy',
        ),
    ],
)
def test_cast_error_names_the_argument(check, message):
    with pytest.raises((TypeError, ValueError), match=re.escape(message)):
        check()


@pytest.mark.parametrize(
    ('check', 'message'),
    [
        (
            lambda: validate_array('a', must_have_dtype=float),
            "Array must have a dtype that is a subtype of <class 'float'>. Got dtype str instead.",
        ),
        (
            lambda: validate_array([True], must_have_dtype=bool),
            "must_have_dtype=<class 'bool'> and must_be_real=True cannot both be met.",
        ),
        (
            lambda: validate_array([True], must_have_dtype=[bool, float]),
            'Array must have real numbers. Got dtype bool instead.',
        ),
        (
            lambda: validate_array(1, must_have_dtype=[float, 'nope']),
            "must_have_dtype must be a dtype or a sequence of dtypes. Got 'nope' instead.",
        ),
        (
            lambda: check_subdtype(1, 'nope'),
            "base_dtype must be a dtype or a sequence of dtypes. Got 'nope' instead.",
        ),
        (
            lambda: validate_array(1, dtype_out=5),
            'dtype_out must be a dtype that an array can have. Got 5 instead.',
        ),
        (
            lambda: validate_array(2**70, dtype_out='nope'),
            "dtype_out must be a dtype that an array can have. Got 'nope' instead.",
        ),
        (
            lambda: validate_array([True], must_have_dtype=[bool, np.uint8]),
            'Array must have real numbers. Got dtype bool instead.',
        ),
        (
            lambda: validate_array([True], must_have_dtype=[bool, int]),
            'Array must have real numbers. Got dtype bool instead.',
        ),
    ],
)
def test_dtype_option_at_fault_is_named(check, message):
    with pytest.raises(TypeError, match=f'^{re.escape(message)}$'):
        check()


def test_nan_is_blamed_for_an_array_that_is_not_sorted():
    with pytest.raises(
        ValueError, match=r'^x must not contain NaN to be sorted in ascending order'
    ):
        check_sorted([1, np.nan, 3], name='x')


@pytest.mark.parametrize(
    ('array', 'blamed'),
    [
        ([np.nan, 1, 2], 'must not contain NaN to'),
        ([3, 1, np.nan], 'with 3 elements must'),
        (np.ma.masked_array([np.nan, 3, 1], mask=[1, 0, 0]), 'with 3 elements must'),
        (np.ma.masked_array([np.nan, 3, np.nan], mask=[1, 0, 0]), 'must not contain NaN to'),
    ],
)
def test_first_pair_out_of_order_decides_whether_nan_is_blamed(array, blamed):
    with pytest.raises(ValueError, match=f'^Array {blamed} be sorted in ascending order'):
        check_sorted(array)


@pytest.mark.parametrize(
    ('check', 'error', 'message'),
    [
        (
            lambda: check_contains(5, must_contain=1),
            TypeError,
            'Container must be a list, a set or ',
        ),
        (
            lambda: check_contains('abc', must_contain=1),
            TypeError,
            "Input cannot be looked up in 'abc'. Got 1 instead.",
        ),
        (
            lambda: check_contains(np.eye(3), must_contain=np.array([1, 2]), name='x'),
            ValueError,
            'x cannot be looked up in array(',
        ),
        (
            lambda: check_instance(5, 5),
            TypeError,
            'The required type must be a type or a tuple of types. Got 5 instead.',
        ),
        (
            lambda: check_iterable_items(np.array(5), int, name='x'),
            TypeError,
            'x must be an iterable. Got an array with 0 dimensions instead.',
        ),
    ],
)
def test_error_of_a_check_that_cannot_run_is_ours(check, error, message):
    with pytest.raises(error, match=f'^{re.escape(message)}'):
        check()


@pytest.mark.parametrize('tolerance', [-1, 0, np.nan, 'a', None, [], [1, 2]])
def test_invalid_tolerance_is_not_blamed_on_the_rotation(tolerance):
    with pytest.raises((TypeError, ValueError), match='tolerance') as error:
        validate_rotation(np.eye(3), tolerance=tolerance)
    assert 'Rotation' not in str(error.value)


@pytest.mark.parametrize('length', [np.array([4, 5]), np.array([], dtype=int)])
@pytest.mark.parametrize('validate', [validate_arrayN, validate_array3])
def test_array_option_of_a_fixed_shape_function(validate, length):
    with pytest.raises(ValueError, match=r'length') as error:
        validate([1, 2, 3], must_have_length=length)
    assert 'ambiguous' not in str(error.value)


@pytest.mark.parametrize('empty', [(), [], range(0), np.array([], dtype=int)])
@pytest.mark.parametrize(
    ('check', 'option'),
    [
        (lambda empty: check_length([1], empty), 'exact_length'),
        (lambda empty: check_ndim([1], empty), 'ndim'),
        (lambda empty: validate_array([1], must_have_length=empty), 'must_have_length'),
        (lambda empty: validate_array([1], must_have_ndim=empty), 'must_have_ndim'),
    ],
)
def test_option_that_allows_nothing_is_named(check, option, empty):
    with pytest.raises(ValueError, match=f'^{option} must allow at least one value'):
        check(empty)


@pytest.mark.parametrize(
    ('check', 'message'),
    [
        (lambda: check_length([1, 2], (1, 1)), 'equal to 1. Got length 2 instead.'),
        (lambda: check_length([1], (2, 3, 2)), 'equal to 2 or 3. Got length 1 instead.'),
        (lambda: check_ndim([1], (2, 2)), 'must have 2 dimensions. Got 1 instead.'),
        (lambda: check_ndim([[1]], (1, 1)), 'must have 1 dimension. Got 2 instead.'),
    ],
)
def test_allowed_value_is_listed_once(check, message):
    with pytest.raises(ValueError, match=f'{re.escape(message)}$'):
        check()


@pytest.mark.parametrize(
    'check',
    [
        lambda array: check_subdtype(array, 'bogus'),
        lambda array: validate_array(array, must_have_dtype='bogus'),
        lambda array: validate_array(array, must_have_length='a'),
        lambda array: validate_array(array, must_have_ndim=3, must_have_shape=3),
        lambda array: validate_array(2**70, dtype_out='bogus'),
        check_finite,
        check_integer,
        check_nonnegative,
        check_sorted,
    ],
)
def test_error_does_not_keep_the_array(check):
    array = np.array([-1.5, np.nan]).view(Refusing)
    kept = weakref.ref(array)
    gc.disable()
    try:
        with contextlib.suppress(TypeError, ValueError):
            check(array)
        del array
        assert kept() is None
    finally:
        gc.enable()


@pytest.mark.parametrize('wrap', [lambda item: item, lambda item: (int, item)])
def test_protocol_that_has_no_runtime_check_is_still_a_type(wrap):
    class Drawable(typing.Protocol):
        """A protocol that isinstance refuses."""

    with pytest.raises(TypeError, match='runtime_checkable'):
        check_instance('a', wrap(Drawable))


@pytest.mark.parametrize(
    ('check', 'message'),
    [
        (
            lambda: check_greater_than(np.ma.array([-1, 2, 3], mask=[0, 0, 1], dtype=object), 0),
            'must all be greater than 0. Got -1 instead.',
        ),
        (
            lambda: check_greater_than(np.ma.array([1, 2], mask=True, dtype=object), 0),
            'must all be greater than 0. Got masked instead.',
        ),
        (lambda: check_greater_than(np.ma.masked, 0), 'than 0. Got masked instead.'),
        (
            lambda: check_range(np.ma.array(5, mask=True, dtype=object), [0, 1]),
            'than or equal to 0. Got masked instead.',
        ),
        (
            lambda: check_less_than(np.ma.array([9, 7, 1], mask=[1, 0, 0]), 5),
            'less than 5. Got 7 instead.',
        ),
        (
            lambda: check_greater_than(np.array([np.nan, 5.0], dtype=object), 0),
            'must all be greater than 0. Got nan instead.',
        ),
        (lambda: check_range([[4, 9], [1, 7]], [2, 8]), 'than or equal to 2. Got 1 instead.'),
        (lambda: check_less_than([[4, 9], [1, 7]], 5), 'less than 5. Got 9 instead.'),
    ],
)
@pytest.mark.filterwarnings('ignore:invalid value encountered in greater:RuntimeWarning')
def test_value_furthest_beyond_a_bound_is_shown(check, message):
    with pytest.raises(ValueError, match=f'{re.escape(message)}$'):
        check()


def test_number_is_shown_for_an_array_subclass():
    class Named(np.ndarray):
        """An array with a repr of its own."""

        def __repr__(self):
            return 'Named'

    with pytest.raises(ValueError, match=r'Got -1 instead\.$'):
        check_nonnegative(np.array([1, -1]).view(Named))


@pytest.mark.skipif(NUMPY_VERSION_INFO < (2, 0), reason='NumPy 1 allows 32 dimensions')
@pytest.mark.parametrize('check', [check_finite, check_integer, check_sorted])
def test_failure_in_an_array_of_many_dimensions(check):
    array = np.full((1,) * 32 + (2,), [np.nan, 0.5])
    with pytest.raises(ValueError, match='nan'):
        check(array)


def test_error_of_a_container_is_kept():
    class Closed:
        """A container that only has items."""

        def __getitem__(self, index):
            msg = 'index needs a unit'
            raise TypeError(msg)

    with pytest.raises(TypeError, match=r'^Input cannot be looked up in') as error:
        check_contains(Closed(), must_contain='a')
    assert str(error.value.__cause__) == 'index needs a unit'


def test_error_of_a_range_is_kept():
    class Closed:
        """A range that cannot be read."""

        def __array__(self, dtype=None, copy=None):
            msg = 'my own failure'
            raise TypeError(msg)

    with pytest.raises(TypeError, match=r'^my own failure$'):
        validate_array([1], must_be_in_range=Closed())


def test_items_without_an_order_are_checked_against_a_dtype():
    class Item:
        """A number that cannot be compared."""

        def __init__(self, value):
            self.value = value

        def __array__(self, dtype=None, copy=None):
            return np.array(self.value, dtype=dtype)

        def __float__(self):
            return self.value

    with pytest.raises(ValueError, match=r'equal to 255 to have dtype uint8\. Got 300\.0 instead'):
        validate_array([Item(300.0), Item(1.0)], dtype_out='uint8')


@pytest.mark.parametrize(
    ('array', 'strict', 'message'),
    [
        ([1, 2, 3, 4, 9, 8, 10, 11, 12], False, 'in ascending order. Got 9 before 8.'),
        ([1.0, 2, 3, 3, 9, 10, 11, 12], True, 'in strict ascending order. Got 3.0 before 3.0.'),
        ([2, 1], False, 'in ascending order. Got:\n    array([2, 1])'),
    ],
)
def test_items_out_of_order_are_shown(array, strict, message):
    with pytest.raises(ValueError, match=f'{re.escape(message)}$'):
        check_sorted(array, strict=strict)


@pytest.mark.parametrize(
    ('array', 'dtype'), [('abc', 'str'), (b'abc', 'bytes'), (1j, 'complex128')]
)
def test_dtype_is_shown_without_its_length(array, dtype):
    with pytest.raises(TypeError, match=f'Got dtype {dtype} instead'):
        check_real(array)


@pytest.mark.parametrize(
    'check',
    [
        lambda array: check_subdtype(array, float, name='x'),
        lambda array: check_range(array, [0, 1], name='x'),
        lambda array: check_shape(array, 3, name='x'),
        lambda array: check_real(array, name='x'),
        lambda array: check_sorted(array, name='x'),
        lambda array: check_unique(array, name='x'),
        lambda array: check_integer(array, name='x'),
    ],
)
def test_items_of_different_shapes_name_the_argument(check):
    with pytest.raises(ValueError, match=r'^x cannot be cast as .* different shapes\.$'):
        check([[1], [1, 2]])


def test_cast_error_without_a_name():
    with pytest.raises(ValueError, match=r"^Input cannot be cast as <class 'numpy.ndarray'>\.$"):
        _cast_to_numpy('abc', dtype=float)
    with pytest.raises(TypeError, match=r'when casting to a NumPy array\.$'):
        _cast_to_numpy(None)


def test_empty_masked_array_shows_no_value():
    with pytest.raises(ValueError, match=r'^Array must have finite values\.$'):
        check_finite(np.ma.masked_array([]))
