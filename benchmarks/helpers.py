"""Shared pieces of the benchmark modules."""

from __future__ import annotations

from pyvista_validation import _accelerate

IMPLEMENTATION = 'c' if _accelerate.enabled else 'python'


def ids(cases: dict[str, tuple]) -> list[str]:
    """Return the benchmark names of the cases, each saying which implementation ran."""
    return [f'{IMPLEMENTATION}: {name}' for name in cases]


def swallow(function, args, kwargs):
    """Return a call that discards the validation error it raises."""

    def call() -> None:
        """Make the call and discard a validation error."""
        try:  # noqa: SIM105 - contextlib.suppress would add its own cost to every call
            function(*args, **kwargs)
        except (TypeError, ValueError):
            pass

    return call
