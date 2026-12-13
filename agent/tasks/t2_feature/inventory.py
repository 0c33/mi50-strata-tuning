"""A tiny inventory: items with a unit price and a quantity."""


class Inventory:
    def __init__(self):
        self._items = {}  # name -> {"price": float, "qty": int}

    def add_item(self, name, price, qty=1):
        if price < 0 or qty <= 0:
            raise ValueError("price must be >= 0 and qty > 0")
        item = self._items.setdefault(name, {"price": price, "qty": 0})
        item["price"] = price
        item["qty"] += qty

    def quantity(self, name):
        return self._items.get(name, {"qty": 0})["qty"]
