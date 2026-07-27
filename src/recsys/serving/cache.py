from __future__ import annotations

import threading
import time
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class TTLCache(Generic[K, V]):
    """In-process, thread-safe cache with per-entry TTL expiry.

    Kept behind a minimal get/set/get_or_set interface so it can be swapped for a
    shared cache (e.g. Redis) without changing calling code. A single lock guards
    every store access, including compute() inside get_or_set, so concurrent misses
    on the same key only recompute once instead of thundering the underlying model.
    """

    def __init__(self, ttl_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._store: dict[K, tuple[float, V]] = {}
        self._lock = threading.Lock()

    def get(self, key: K) -> V | None:
        with self._lock:
            return self._get_locked(key)

    def set(self, key: K, value: V) -> None:
        with self._lock:
            self._set_locked(key, value)

    def get_or_set(self, key: K, compute: Callable[[], V]) -> V:
        with self._lock:
            cached = self._get_locked(key)
            if cached is not None:
                return cached
            value = compute()
            self._set_locked(key, value)
            return value

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)

    def _get_locked(self, key: K) -> V | None:
        entry = self._store.get(key)
        if entry is None:
            return None

        expires_at, value = entry
        if self._clock() >= expires_at:
            self._store.pop(key, None)
            return None
        return value

    def _set_locked(self, key: K, value: V) -> None:
        self._store[key] = (self._clock() + self._ttl_seconds, value)
