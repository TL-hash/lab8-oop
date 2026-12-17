#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Задание (вариант 7). Многопоточное вычисление суммы ряда.

S = sum_{n=1}^{inf} ((-1)^(n+1) * sin(n*x) / n)
x = -pi/2; y = x/2; eps = 10^-7.
"""

import math
import threading

NOISE_EPS = 1e-12


def term(n: int, x: float) -> float:
    return ((-1) ** (n + 1)) * math.sin(n * x) / n


def sum_part(start: int, end: int, x: float, eps: float,
             partial_sums: list, lock: threading.Lock) -> None:
    s = 0.0
    for n in range(start, end + 1):
        t = term(n, x)

        if abs(t) <= NOISE_EPS:
            continue

        if abs(t) < eps:
            break

        s += t

    with lock:
        partial_sums.append(s)


def compute_series(x: float, eps: float, num_threads: int) -> float:
    n = 1
    while True:
        t = term(n, x)
        if abs(t) > NOISE_EPS and abs(t) < eps:
            break
        n += 1
    max_n = n

    partial_sums = []
    lock = threading.Lock()
    threads = []

    step = max_n // num_threads
    for i in range(num_threads):
        start = i * step + 1
        end = (i + 1) * step if i < num_threads - 1 else max_n

        t = threading.Thread(
            target=sum_part,
            args=(start, end, x, eps, partial_sums, lock)
        )
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    return sum(partial_sums)


if __name__ == '__main__':
    x = -math.pi / 2
    eps = 1e-7
    num_threads = 4

    S = compute_series(x, eps, num_threads)
    y = x / 2

    print(f"x = {x:.6f}")
    print(f"eps = {eps}")
    print(f"Число потоков: {num_threads}")
    print(f"Сумма ряда S = {S:.10f}")
    print(f"Контрольное значение y = x/2 = {y:.10f}")
    print(f"Абсолютная погрешность |S - y| = {abs(S - y):.10e}")