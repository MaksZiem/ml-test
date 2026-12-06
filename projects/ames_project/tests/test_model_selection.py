import math

import numpy as np
import pandas as pd
import pytest

from mini_sklearn.model_selection import my_train_test_split


@pytest.fixture
def data():
    # indeks zaczyna się od 1000, a nie od 0, żeby wyłapać pomyłkę .loc zamiast .iloc
    index = range(1000, 1100)
    X = pd.DataFrame({"a": np.arange(100), "b": np.arange(100) * 2}, index=index)
    y = pd.Series(np.arange(100) * 10, index=index)
    return X, y


def test_sizes(data):
    X, y = data
    X_train, X_test, y_train, y_test = my_train_test_split(X, y, test_size=0.2, random_state=42)
    assert len(X_test) == math.ceil(0.2 * len(X))
    assert len(X_train) + len(X_test) == len(X)


def test_no_overlap(data):
    X, y = data
    X_train, X_test, _, _ = my_train_test_split(X, y, random_state=42)
    assert set(X_train.index).isdisjoint(X_test.index)


def test_nothing_lost(data):
    X, y = data
    X_train, X_test, _, _ = my_train_test_split(X, y, random_state=42)
    assert set(X_train.index) | set(X_test.index) == set(X.index)


def test_X_and_y_aligned(data):
    X, y = data
    X_train, X_test, y_train, y_test = my_train_test_split(X, y, random_state=42)
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)


def test_same_seed_same_split(data):
    X, y = data
    first = my_train_test_split(X, y, random_state=42)[1]
    second = my_train_test_split(X, y, random_state=42)[1]
    assert first.index.equals(second.index)


def test_different_seed_different_split(data):
    X, y = data
    a = my_train_test_split(X, y, random_state=42)[1]
    b = my_train_test_split(X, y, random_state=7)[1]
    assert not a.index.equals(b.index)


@pytest.mark.parametrize("bad_size", [0, 1, 1.5, -0.2])
def test_invalid_test_size(data, bad_size):
    X, y = data
    with pytest.raises(ValueError):
        my_train_test_split(X, y, test_size=bad_size)