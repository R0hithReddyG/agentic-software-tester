"""Benchmark cases: small documented modules, each with one realistic bug that can be switched on.

`bug` is an (old, new) replacement applied to `source`. `probe` is an expression that is True only
for the correct version; it proves that the bug really changes behaviour (see tests).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    source: str
    bug: tuple[str, str]
    probe: str

    @property
    def buggy_source(self) -> str:
        return self.source.replace(*self.bug, 1)


CASES = [
    Case(
        name="pricing",
        source='''"""Order pricing."""


def discount_rate(quantity: int) -> float:
    """Return the bulk discount: 0% below 10 items, 10% from 10 items, 20% from 50 items."""
    if quantity < 1:
        raise ValueError("quantity must be at least 1")
    if quantity >= 50:
        return 0.20
    if quantity >= 10:
        return 0.10
    return 0.0


def order_total(unit_price: float, quantity: int) -> float:
    """Return the discounted order total, rounded to 2 decimals."""
    if unit_price < 0:
        raise ValueError("unit_price must not be negative")
    return round(unit_price * quantity * (1 - discount_rate(quantity)), 2)
''',
        bug=("quantity >= 10:", "quantity > 10:"),
        probe="discount_rate(10) == 0.10",
    ),
    Case(
        name="intervals",
        source='''"""Interval helpers. An interval is a (start, end) tuple with start <= end."""


def merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching intervals and return them sorted.

    [(1, 3), (3, 5)] becomes [(1, 5)]. The input list may be unsorted and is not modified.
    """
    result: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def total_length(intervals: list[tuple[int, int]]) -> int:
    """Return the length covered by the intervals, counting overlaps once."""
    return sum(end - start for start, end in merge(intervals))
''',
        bug=("max(result[-1][1], end)", "end"),
        probe="merge([(1, 10), (2, 3)]) == [(1, 10)]",
    ),
    Case(
        name="lru_cache",
        source='''"""A fixed-size cache that evicts the least recently used key."""

from collections import OrderedDict


class LRUCache:
    """Both get() and put() count as using a key."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._items: OrderedDict = OrderedDict()

    def get(self, key, default=None):
        """Return the value for key, or default when it is not cached."""
        if key not in self._items:
            return default
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key, value) -> None:
        """Add or update a key, evicting the least recently used one when full."""
        self._items[key] = value
        self._items.move_to_end(key)
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
''',
        bug=("return default\n        self._items.move_to_end(key)\n", "return default\n"),
        probe="(c := LRUCache(2), c.put(1, 1), c.put(2, 2), c.get(1), c.put(3, 3), c.get(1))[-1] == 1",
    ),
    Case(
        name="bank",
        source='''"""Bank accounts with whole-cent balances."""


class InsufficientFunds(Exception):
    """Raised when an account cannot cover a withdrawal."""


class Account:
    def __init__(self, owner: str, balance: int = 0):
        if balance < 0:
            raise ValueError("balance must not be negative")
        self.owner = owner
        self.balance = balance

    def deposit(self, amount: int) -> None:
        """Add a positive amount."""
        if amount <= 0:
            raise ValueError("amount must be positive")
        self.balance += amount

    def withdraw(self, amount: int) -> None:
        """Remove a positive amount. The whole balance may be withdrawn, but not more."""
        if amount <= 0:
            raise ValueError("amount must be positive")
        if amount > self.balance:
            raise InsufficientFunds(self.owner)
        self.balance -= amount


def transfer(source: Account, target: Account, amount: int) -> None:
    """Move money. If the withdrawal fails, neither account changes."""
    source.withdraw(amount)
    target.deposit(amount)
''',
        bug=(
            "    source.withdraw(amount)\n    target.deposit(amount)\n",
            "    target.deposit(amount)\n    source.withdraw(amount)\n",
        ),
        probe="(a := Account('a', 5), b := Account('b'), _raises(transfer, a, b, 9), b.balance)[-1] == 0",
    ),
    Case(
        name="stats",
        source='''"""Basic statistics."""


def median(values: list[float]) -> float:
    """Return the median; for an even count, the mean of the two middle values."""
    if not values:
        raise ValueError("values must not be empty")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def sample_variance(values: list[float]) -> float:
    """Return the sample variance (divides by n - 1). Needs at least two values."""
    if len(values) < 2:
        raise ValueError("at least two values are required")
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / (len(values) - 1)
''',
        bug=("for v in values) / (len(values) - 1)", "for v in values) / len(values)"),
        probe="sample_variance([1, 3]) == 2",
    ),
    Case(
        name="paging",
        source='''"""Split a list of results into pages. Page numbers start at 1."""


def page_count(total: int, page_size: int) -> int:
    """Return how many pages are needed; zero items need zero pages."""
    if total < 0 or page_size < 1:
        raise ValueError("invalid total or page_size")
    return (total + page_size - 1) // page_size


def get_page(items: list, page: int, page_size: int) -> list:
    """Return the items on a page; a page past the end is an empty list."""
    if page < 1 or page_size < 1:
        raise ValueError("page and page_size must be at least 1")
    start = (page - 1) * page_size
    return items[start : start + page_size]
''',
        bug=("(total + page_size - 1) // page_size", "total // page_size + 1"),
        probe="page_count(20, 10) == 2",
    ),
]
