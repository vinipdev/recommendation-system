from recsys.serving.cache import TTLCache


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def test_get_returns_none_for_missing_key():
    cache = TTLCache(ttl_seconds=10)
    assert cache.get("missing") is None


def test_set_then_get_returns_value():
    cache = TTLCache(ttl_seconds=10)
    cache.set("user:1", [1, 2, 3])
    assert cache.get("user:1") == [1, 2, 3]


def test_get_returns_none_after_ttl_expires():
    clock = FakeClock()
    cache = TTLCache(ttl_seconds=5, clock=clock)
    cache.set("user:1", [1, 2, 3])

    clock.advance(5)

    assert cache.get("user:1") is None


def test_get_returns_value_just_before_ttl_expires():
    clock = FakeClock()
    cache = TTLCache(ttl_seconds=5, clock=clock)
    cache.set("user:1", [1, 2, 3])

    clock.advance(4.999)

    assert cache.get("user:1") == [1, 2, 3]


def test_get_or_set_avoids_recomputation_on_cache_hit():
    cache = TTLCache(ttl_seconds=10)
    call_count = 0

    def compute():
        nonlocal call_count
        call_count += 1
        return [42]

    first = cache.get_or_set("user:1", compute)
    second = cache.get_or_set("user:1", compute)

    assert first == [42]
    assert second == [42]
    assert call_count == 1


def test_get_or_set_recomputes_after_expiry():
    clock = FakeClock()
    cache = TTLCache(ttl_seconds=5, clock=clock)
    call_count = 0

    def compute():
        nonlocal call_count
        call_count += 1
        return [call_count]

    cache.get_or_set("user:1", compute)
    clock.advance(5)
    result = cache.get_or_set("user:1", compute)

    assert call_count == 2
    assert result == [2]


def test_clear_removes_all_entries():
    cache = TTLCache(ttl_seconds=10)
    cache.set("user:1", [1])
    cache.set("user:2", [2])

    cache.clear()

    assert cache.get("user:1") is None
    assert cache.get("user:2") is None
    assert len(cache) == 0
