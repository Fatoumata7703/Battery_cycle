from __future__ import annotations


def split_cycle_indices(n: int) -> tuple[int, int, int]:
    """
    Repartit n cycles en train/val/test en evitant les sous-ensembles vides.
    """
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 1, 0

    n_test = max(1, int(round(n * 0.15)))
    n_val = max(1, int(round(n * 0.15)))
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = 1
        rest = n - n_train
        n_val = max(1, rest // 2)
        n_test = rest - n_val
        if n_test < 1 and rest >= 2:
            n_test = 1
            n_val = rest - 1
    return n_train, n_val, n_test

