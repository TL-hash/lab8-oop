import math
import pytest
from lab8_oop.tasks.task1 import term, sum_part, compute_series


def test_term_values():
    x = -math.pi / 2
    # n = 1: (-1)^2 * sin(-pi/2) / 1 = -1.0
    assert term(1, x) == pytest.approx(-1.0)
    # n = 2: (-1)^3 * sin(-pi) / 2 = 0.0
    assert term(2, x) == pytest.approx(0.0)
    # n = 3: (-1)^4 * sin(-3pi/2) / 3 = 1/3
    assert term(3, x) == pytest.approx(1.0 / 3.0)


def test_sum_part_single_thread():
    x = -math.pi / 2
    eps = 1e-7
    partial_sums = []
    lock = __import__("threading").Lock()

    sum_part(1, 10000, x, eps, partial_sums, lock)
    assert len(partial_sums) == 1
    assert partial_sums[0] == pytest.approx(-math.pi / 4, abs=1e-3)


def test_compute_series_result():
    x = -math.pi / 2
    eps = 1e-7
    S = compute_series(x, eps, num_threads=4)
    y = x / 2
    assert S == pytest.approx(y, abs=1e-7)


def test_compute_series_different_threads():
    x = -math.pi / 2
    eps = 1e-7
    S1 = compute_series(x, eps, num_threads=1)
    S2 = compute_series(x, eps, num_threads=2)
    S4 = compute_series(x, eps, num_threads=4)
    assert S1 == pytest.approx(S2, abs=1e-9)
    assert S1 == pytest.approx(S4, abs=1e-9)


def test_compute_series_accuracy():
    x = -math.pi / 2
    eps = 1e-7
    S = compute_series(x, eps, num_threads=4)
    y = x / 2
    assert abs(S - y) < eps