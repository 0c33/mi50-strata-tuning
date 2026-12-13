import pytest
from inventory import Inventory


def make():
    inv = Inventory()
    inv.add_item("apple", 0.5, 10)
    inv.add_item("pear", 0.75, 4)
    return inv


def test_total_value():
    assert make().total_value() == 8.0


def test_remove_partial():
    inv = make()
    inv.remove_item("apple", 3)
    assert inv.quantity("apple") == 7
    assert inv.total_value() == 6.5


def test_remove_all_drops_item():
    inv = make()
    inv.remove_item("pear", 4)
    assert inv.quantity("pear") == 0
    assert "pear" not in inv._items


def test_remove_errors():
    inv = make()
    with pytest.raises(KeyError):
        inv.remove_item("kiwi")
    with pytest.raises(ValueError):
        inv.remove_item("apple", 0)
    with pytest.raises(ValueError):
        inv.remove_item("apple", 11)
