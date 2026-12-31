"""Typing cases for the transforms functions."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation
from type_assert import assert_types
from vtkmodules.vtkCommonMath import vtkMatrix3x3
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonTransforms import vtkTransform

from pyvista_validation import validate_axes
from pyvista_validation import validate_rotation
from pyvista_validation import validate_transform3x3
from pyvista_validation import validate_transform4x4
from pyvista_validation._typing import RotationLike
from pyvista_validation._typing import TransformLike
from pyvista_validation._typing import _Array2D
from pyvista_validation._typing import _Real
from pyvista_validation._typing import _Scalar


def flag() -> bool:
    """Return a bool no type checker can narrow to a literal."""
    return False


def rotation_like() -> RotationLike:
    """Return a rotation typed as broadly as the parameter that accepts it."""
    return np.eye(3)


def transform_like() -> TransformLike:
    """Return a transform typed as broadly as the parameter that accepts it."""
    return np.eye(4)


def floating_array() -> npt.NDArray[np.floating]:
    """Return an array typed as any floating dtype."""
    return np.eye(4)


def integer_array() -> npt.NDArray[np.integer]:
    """Return an array typed as any integer dtype."""
    return np.eye(4, dtype=int)


def real_array() -> npt.NDArray[np.floating | np.integer]:
    """Return an array typed as any floating or integer dtype."""
    return np.eye(4)


def mixed_array() -> npt.NDArray[np.floating | np.integer | np.bool_]:
    """Return an array typed as any floating, integer or boolean dtype."""
    return np.eye(4)


def rows() -> list[npt.NDArray[np.float32]]:
    """Return the rows of a 3x3 matrix as arrays."""
    return list(np.eye(3, dtype=np.float32))


assert_types(validate_axes(np.eye(3, dtype=np.int64)), _Array2D[np.float64])
assert_types(validate_axes(np.eye(3, dtype=np.int64), normalize=False), _Array2D[_Scalar])
assert_types(validate_axes([1, 0, 0], [0, 1, 0], normalize=flag()), _Array2D[_Scalar])
assert_types(validate_axes([1, 0, 0], [0, 1, 0]), _Array2D[np.float64])
assert_types(validate_axes(np.eye(3), must_have_orientation=None), _Array2D[np.float64])
assert_types(validate_rotation(np.eye(3, dtype=np.float32)), _Array2D[np.float32])
assert_types(validate_rotation([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), _Array2D[np.int64])
assert_types(
    validate_rotation(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
    _Array2D[np.float64],
)
assert_types(validate_rotation(vtkMatrix3x3()), _Array2D[np.float64])
assert_types(validate_rotation(Rotation.identity()), _Array2D[np.float64])
assert_types(
    validate_rotation(rotation_like()),
    _Array2D[np.float64] | _Array2D[_Real] | _Array2D[np.floating | np.integer | np.bool_],
)
assert_types(validate_rotation(floating_array()[:3, :3]), _Array2D[np.floating])
assert_types(validate_rotation(integer_array()[:3, :3]), _Array2D[np.integer])
assert_types(validate_rotation(real_array()[:3, :3]), _Array2D[np.floating | np.integer])
assert_types(
    validate_rotation(mixed_array()[:3, :3]), _Array2D[np.floating | np.integer | np.bool_]
)
assert_types(validate_rotation(rows()), _Array2D[_Real])
assert_types(validate_rotation(np.eye(3), 'right'), _Array2D[np.float64])
assert_types(validate_transform3x3(np.eye(3, dtype=np.float32)), _Array2D[np.float32])
assert_types(validate_transform3x3([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), _Array2D[np.int64])
assert_types(
    validate_transform3x3(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
    _Array2D[np.float64],
)
assert_types(validate_transform3x3(vtkMatrix3x3()), _Array2D[np.float64])
assert_types(validate_transform3x3(Rotation.identity()), _Array2D[np.float64])
assert_types(
    validate_transform3x3(rotation_like()),
    _Array2D[np.float64] | _Array2D[_Real] | _Array2D[np.floating | np.integer | np.bool_],
)
assert_types(validate_transform3x3(floating_array()[:3, :3]), _Array2D[np.floating])
assert_types(validate_transform3x3(integer_array()[:3, :3]), _Array2D[np.integer])
assert_types(validate_transform3x3(real_array()[:3, :3]), _Array2D[np.floating | np.integer])
assert_types(
    validate_transform3x3(mixed_array()[:3, :3]), _Array2D[np.floating | np.integer | np.bool_]
)
assert_types(validate_transform3x3(rows()), _Array2D[_Real])
assert_types(
    validate_transform4x4(np.eye(4, dtype=np.float32)),
    _Array2D[np.float32],
)
assert_types(validate_transform4x4(np.eye(4, dtype=np.int32)), _Array2D[np.float64])
assert_types(
    validate_transform4x4([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
    _Array2D[np.float64],
)
assert_types(
    validate_transform4x4(((1.0, 0, 0, 0), (0, 1.0, 0, 0), (0, 0, 1.0, 0), (0, 0, 0, 1.0))),
    _Array2D[np.float64],
)
assert_types(validate_transform4x4(vtkMatrix3x3()), _Array2D[np.float64])
assert_types(validate_transform4x4(vtkMatrix4x4()), _Array2D[np.float64])
assert_types(validate_transform4x4(vtkTransform()), _Array2D[np.float64])
assert_types(validate_transform4x4(Rotation.identity()), _Array2D[np.float64])
assert_types(validate_transform4x4(transform_like()), _Array2D[np.floating])
assert_types(validate_transform4x4(floating_array()), _Array2D[np.floating])
assert_types(validate_transform4x4(integer_array()), _Array2D[np.floating])
assert_types(validate_transform4x4(real_array()), _Array2D[np.floating])
assert_types(validate_transform4x4(mixed_array()), _Array2D[np.floating])
assert_types(
    validate_transform4x4(np.eye(3, dtype=np.float32)),
    _Array2D[np.float32],
)
assert_types(
    validate_transform4x4([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    _Array2D[np.float64],
)


# Never called; the ignore is reported as unused if the checker stops rejecting a stack.
def stacked_rotation() -> None:
    """Pass a stack of rotations to ``validate_rotation``."""
    validate_rotation(Rotation.random(2))  # type: ignore[arg-type]  # ty: ignore[no-matching-overload]


# Never called; each ignore is reported as unused if the checker stops rejecting the call.
def four_by_four() -> None:
    """Pass 4x4 transforms to ``validate_transform3x3``."""
    validate_transform3x3(vtkMatrix4x4())  # type: ignore[call-overload]  # ty: ignore[no-matching-overload]
    validate_transform3x3(vtkTransform())  # type: ignore[call-overload]  # ty: ignore[no-matching-overload]
    validate_transform3x3(transform_like())  # type: ignore[arg-type]  # ty: ignore[no-matching-overload]
