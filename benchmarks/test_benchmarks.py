"""Run the cases of ``bench.py`` and ``bench_small.py`` as pytest-codspeed benchmarks.

Run them with CodSpeed::

    codspeed run -m simulation -- uv run --group benchmark pytest benchmarks --codspeed --no-cov

Each benchmark name says which implementation it measured: ``c`` for the C fast paths,
``python`` with ``PYVISTA_VALIDATION_ACCELERATE=false`` in the environment.
"""

from __future__ import annotations

from bench import CASES as FUNCTION_CASES
from bench_small import CASES as SMALL_CASES
import pytest

from pyvista_validation import _accelerate

IMPLEMENTATION = 'c' if _accelerate.enabled else 'python'


@pytest.mark.parametrize(
    'case',
    FUNCTION_CASES.values(),
    ids=[f'{IMPLEMENTATION}: {name}' for name in FUNCTION_CASES],
)
def test_function(benchmark, case) -> None:
    """Time one public function on the input of a ``bench.py`` case."""
    function, args, kwargs = case
    benchmark(function, *args, **kwargs)


@pytest.mark.parametrize(
    'case',
    SMALL_CASES.values(),
    ids=[f'{IMPLEMENTATION}: {name}' for name in SMALL_CASES],
)
def test_small_input(benchmark, case) -> None:
    """Time one ``bench_small.py`` call, whether it returns or raises."""
    function, value = case

    def call() -> None:
        """Make the call and discard a validation error."""
        try:  # noqa: SIM105 - contextlib.suppress would add its own cost to every call
            function(value)
        except (TypeError, ValueError):
            pass

    benchmark(call)
