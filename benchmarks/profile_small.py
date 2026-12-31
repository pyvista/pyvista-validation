"""Run one small-input case in a loop, as a target for the Python 3.15 profilers.

Sample where the time goes, C frames included::

    python -m profiling.sampling run -r 20khz --native benchmarks/profile_small.py

Count the calls behind each validation with the pure Python implementations::

    PYVISTA_VALIDATION_ACCELERATE=0 python -m profiling.tracing -s tottime \
        benchmarks/profile_small.py --calls 20000

Pick the case with ``--case``, by its name in ``bench_small.py``.
"""

from __future__ import annotations

import argparse
import time

from bench_small import CASES


def main() -> None:
    """Call the chosen case for a number of calls, or for a number of seconds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='array3_center: float tuple', choices=CASES)
    parser.add_argument('--seconds', type=float, default=10.0, help='how long to loop')
    parser.add_argument('--calls', type=int, help='loop this many times instead')
    options = parser.parse_args()

    function, value = CASES[options.case]
    if options.calls is not None:
        for _ in range(options.calls):
            call(function, value)
        return
    deadline = time.perf_counter() + options.seconds
    while time.perf_counter() < deadline:
        for _ in range(10_000):
            call(function, value)


def call(function, value) -> None:
    """Make the call and discard a validation error."""
    try:  # noqa: SIM105 - contextlib.suppress would add its own cost to every call
        function(value)
    except (TypeError, ValueError):
        pass


if __name__ == '__main__':
    main()
