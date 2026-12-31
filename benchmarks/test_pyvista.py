"""Benchmark PyVista operations that lean on the validators, where PyVista is installed."""

from __future__ import annotations

from functools import partial
import os

from helpers import ids
import numpy as np
import pytest

os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')

pv = pytest.importorskip('pyvista')

POINTS = np.random.default_rng(0).random((100_000, 3))
SPHERE = pv.Sphere()
IMAGE = pv.ImageData(dimensions=(10, 10, 10))
TRANSFORM = pv.Transform().translate((1, 2, 3)).rotate_z(90)


def set_spacing() -> None:
    """Set the spacing of an image, which validates the vector."""
    IMAGE.spacing = (1.0, 2.0, 3.0)


CASES = {
    'Transform().translate((1, 2, 3))': (lambda: pv.Transform().translate((1, 2, 3)), (), {}),
    'Transform().translate().rotate_z().scale()': (
        lambda: pv.Transform().translate((1, 2, 3)).rotate_z(90).scale(2),
        (),
        {},
    ),
    'Transform.apply(points 1e3)': (TRANSFORM.apply, (POINTS[:1000],), {}),
    'ImageData(dimensions, spacing, origin)': (
        pv.ImageData,
        (),
        {'dimensions': (10, 10, 10), 'spacing': (1, 2, 3), 'origin': (0, 0, 0)},
    ),
    'ImageData.spacing = (1, 2, 3)': (set_spacing, (), {}),
    'Box(bounds)': (pv.Box, ((0, 1, 0, 1, 0, 1),), {}),
    'Line(pointa, pointb)': (pv.Line, ((0, 0, 0), (1, 1, 1)), {}),
    'Sphere(radius, center)': (pv.Sphere, (), {'radius': 0.5, 'center': (1, 2, 3)}),
    'PolyData(points 1e5)': (pv.PolyData, (POINTS,), {}),
    'mesh.translate((1, 2, 3))': (SPHERE.translate, ((1, 2, 3),), {}),
    'mesh.clip(normal, origin)': (SPHERE.clip, ('x',), {'origin': (0, 0, 0)}),
}


@pytest.mark.parametrize('case', CASES.values(), ids=ids(CASES))
def test_pyvista(benchmark, case) -> None:
    """Time one PyVista operation."""
    function, args, kwargs = case
    benchmark(partial(function, *args, **kwargs))
