# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines simple, thread-safe cache classes satisfying the
``MutableMapping`` protocol.

The :doc:`uproot.cache.LRUCache` implements a least-recently used eviction
policy that limits the number of items in the cache (used as an
``object_cache``).

The :doc:`uproot.cache.LRUArrayCache` implements the same policy, limiting the
total number of bytes, as reported by ``nbytes``.
"""

from __future__ import annotations

__lazy_modules__ = {"threading"}

import threading
from collections.abc import Hashable, Iterator, MutableMapping
from typing import Any

import uproot


class LRUCache(MutableMapping[Hashable, Any]):
    """
    Args:
        limit (None or int): Number of objects to allow in the cache before
            evicting the least-recently used. If None, this cache never evicts.

    LRUCache is a ``MutableMapping`` that evicts the least-recently used
    objects when the ``current`` number of objects exceeds the ``limit``.

    Get and set (or explicitly remove) items with ``MutableMapping`` syntax:
    square bracket subscripting.

    LRUCache is thread-safe for all options: getting, setting, deleting,
    iterating, listing keys, values, and items.

    This cache is insensitive to the size of the objects it stores, and hence
    is a better ``object_cache`` than an ``array_cache``  (cf. :doc:`uproot.cache.LRUArrayCache`).
    """

    @classmethod
    def sizeof(cls, what: Any) -> int:
        """
        The "size of" an object in this cache is always exactly 1.
        """
        return 1

    def __init__(self, limit: int | None) -> None:
        self._limit: int | None = limit
        self._current: int = 0
        self._data: dict[Hashable, Any] = {}
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, int | None]:
        return {
            "_limit": self._limit,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._limit = state["_limit"]
        self._current = 0
        self._data = {}
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        if self._limit is None:
            limit = "(no limit)"
        else:
            limit = f"({self._current}/{self._limit} full)"
        return f"<LRUCache {limit} at 0x{id(self):012x}>"

    @property
    def limit(self) -> int | None:
        """
        Number of objects to allow in the cache before evicting the
        least-recently used. If None, this cache never evicts.
        """
        return self._limit

    @property
    def current(self) -> int:
        """
        Current number of items in the cache.
        """
        return self._current

    def keys(self) -> list[Hashable]:  # type: ignore[override]
        """
        Returns a copy of the keys currently in the cache, in least-recently
        used order.

        The list ascends from least-recently used to most-recently used: index
        ``0`` is the least-recently used and index ``-1`` is the most-recently
        used.

        (Calling this method does not change the order.)
        """
        with self._lock:
            return list(self._data)

    def values(self) -> list[Any]:  # type: ignore[override]
        """
        Returns a copy of the values currently in the cache, in least-recently
        used order.

        The list ascends from least-recently used to most-recently used: index
        ``0`` is the least-recently used and index ``-1`` is the most-recently
        used.

        (Calling this method does not change the order.)
        """
        with self._lock:
            return list(self._data.values())

    def items(self) -> list[tuple[Hashable, Any]]:  # type: ignore[override]
        """
        Returns a copy of the items currently in the cache, in least-recently
        used order.

        The list ascends from least-recently used to most-recently used: index
        ``0`` is the least-recently used and index ``-1`` is the most-recently
        used.

        (Calling this method does not change the order.)
        """
        with self._lock:
            return list(self._data.items())

    def __getitem__(self, where: Hashable) -> Any:
        with self._lock:
            out = self._data[where]
            # Move to end (most-recently used)
            self._data[where] = self._data.pop(where)
            return out

    def __setitem__(self, where: Hashable, what: Any) -> None:
        with self._lock:
            if where in self._data:
                # Remove old entry so re-insert puts it at the end
                self._current -= self.sizeof(self._data.pop(where))
            self._data[where] = what
            self._current += self.sizeof(what)

            if self._limit is not None:
                while self._current > self._limit and self._data:
                    # Evict least-recently used (first item)
                    key, val = next(iter(self._data.items()))
                    self._current -= self.sizeof(val)
                    del self._data[key]

    def __delitem__(self, where: Hashable) -> None:
        with self._lock:
            self._current -= self.sizeof(self._data[where])
            del self._data[where]

    def __iter__(self) -> Iterator[Hashable]:
        with self._lock:
            keys = list(self._data)
        yield from keys

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class LRUArrayCache(LRUCache):
    """
    Args:
        limit_bytes (None, int, or str): Amount of data to allow in the cache
            before evicting the least-recently used. An integer is interpreted
            as a number of bytes and a string must be a number followed by a
            unit, such as "100 MB". If None, this cache never evicts.

    LRUArrayCache is a ``MutableMapping`` that evicts the least-recently used
    objects when the ``current`` number of bytes exceeds the ``limit``. The
    size of an object is taken from its ``nbytes`` attribute. If it does not
    have an ``nbytes``, it is presumed to have ``default_nbytes``.

    Get and set (or explicitly remove) items with ``MutableMapping`` syntax:
    square bracket subscripting.

    LRUArrayCache is thread-safe for all options: getting, setting, deleting,
    iterating, listing keys, values, and items.

    This cache is sensitive to the size of the objects it stores, but only if
    those objects have meaningful ``nbytes``. It is therefore a better
    ``array_cache`` than an ``object_cache``.
    """

    default_nbytes: int = 1024

    @classmethod
    def sizeof(cls, what: Any) -> int:
        """
        The "size of" an object in this cache is its

        - ``nbytes`` attribute/property if it has one (NumPy and Awkward Arrays,
          Pandas Series),
        - ``memory_usage().sum()`` if it exists (Pandas DataFrames),
        - ``default_nbytes`` otherwise.
        """
        if hasattr(what, "nbytes"):
            return int(what.nbytes)
        if hasattr(what, "memory_usage") and callable(what.memory_usage):
            tmp: Any = what.memory_usage()
            if hasattr(tmp, "sum") and callable(tmp.sum):
                sum_method: Any = tmp.sum
                return int(sum_method())
        return cls.default_nbytes

    def __init__(self, limit_bytes: int | str | None) -> None:
        limit = None if limit_bytes is None else uproot._util.memory_size(limit_bytes)
        super().__init__(limit)

    def __repr__(self) -> str:
        if self._limit is None:
            limit = "(no limit)"
        else:
            limit = f"({self._current}/{self._limit} bytes full)"
        return f"<LRUArrayCache {limit} at 0x{id(self):012x}>"

    @property
    def limit(self) -> int | None:
        """
        Number of bytes to allow in the cache before evicting the
        least-recently used. If None, this cache never evicts.
        """
        return self._limit

    @property
    def current(self) -> int:
        """
        Current number of bytes in the cache.
        """
        return self._current
