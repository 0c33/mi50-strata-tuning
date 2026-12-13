# inventory

`Inventory` (inventory.py) needs two more methods:

- `remove_item(name, qty=1)`: take `qty` units of `name` out of the inventory. Raise `KeyError` if the item is not
  there, `ValueError` if `qty` is not positive or larger than the quantity held. When the quantity reaches 0 the
  item disappears completely (it no longer counts anywhere).
- `total_value()`: the sum of price x quantity over all items, rounded to 2 decimals.
