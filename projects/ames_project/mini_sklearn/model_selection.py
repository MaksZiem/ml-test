import math

import numpy as np


def my_train_test_split(X, y, test_size=0.2, random_state=None):
    """Dzieli X i y losowo na część treningową i testową.

    Zwraca X_train, X_test, y_train, y_test (ta sama kolejność co w sklearn).
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size musi być z przedziału (0, 1), a jest {test_size}")
    if len(X) != len(y):
        raise ValueError(f"X ma {len(X)} wierszy, a y ma {len(y)}")

    n = len(X)
    n_test = math.ceil(test_size * n)          # jak w sklearn: zaokrąglenie w górę

    rng = np.random.default_rng(random_state)  # generator liczb losowych z ziarnem
    indices = rng.permutation(n)               # pomieszane numery wierszy 0..n-1

    test_idx = indices[:n_test]                # pierwsze n_test numerów → test
    train_idx = indices[n_test:]               # reszta → train

    # .iloc wybiera wiersze po POZYCJI (0, 1, 2...), a nie po etykiecie indeksu
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]