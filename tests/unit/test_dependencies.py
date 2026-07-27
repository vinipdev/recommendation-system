from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from recsys.serving.dependencies import get_model_context


class _FakeRequest:
    def __init__(self, model_context):
        self.app = SimpleNamespace(state=SimpleNamespace(model_context=model_context))


def test_get_model_context_raises_http_503_when_not_initialized():
    request = _FakeRequest(model_context=None)

    with pytest.raises(HTTPException) as exc_info:
        get_model_context(request)

    assert exc_info.value.status_code == 503


def test_get_model_context_returns_context_when_initialized():
    sentinel_context = object()
    request = _FakeRequest(model_context=sentinel_context)

    assert get_model_context(request) is sentinel_context
