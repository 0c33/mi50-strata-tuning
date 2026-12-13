import pytest
from textstats import moving_average, word_frequencies


def test_moving_average_length():
    assert len(moving_average([1, 2, 3, 4, 5], 2)) == 4


def test_moving_average_values():
    assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]
    assert moving_average([5], 1) == [5.0]


def test_moving_average_bad_k():
    with pytest.raises(ValueError):
        moving_average([1, 2], 0)


def test_word_frequencies():
    assert word_frequencies("It's a test. A TEST!") == {"it's": 1, "a": 2, "test": 2}
