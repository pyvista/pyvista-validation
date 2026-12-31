"""Run the cases of ``bench_pyvista.py`` as pytest-codspeed benchmarks.

They are skipped unless PyVista is installed against this checkout.
"""

from __future__ import annotations

import pytest

pytest.importorskip('pyvista')

from bench_pyvista import CASES

from pyvista_validation import _accelerate

IMPLEMENTATION = 'c' if _accelerate.enabled else 'python'


@pytest.mark.parametrize(
    'case',
    CASES.values(),
    ids=[f'{IMPLEMENTATION}: {name}' for name in CASES],
)
def test_pyvista(benchmark, case) -> None:
    """Time one PyVista operation that leans on the validation functions."""
    function, args, kwargs = case
    benchmark(function, *args, **kwargs)
