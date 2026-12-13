import httpx
import pytest
from langchain.agents.middleware import ModelRetryMiddleware
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage
from openai import APIConnectionError, APITimeoutError

from goavisa.agent import retryable_model_error


@pytest.mark.asyncio
@pytest.mark.parametrize('timeout', [True, False])
async def test_framework_retries_connection_but_not_timed_out_generation(timeout):
    request = httpx.Request('POST', 'https://example.invalid/responses')
    error = APITimeoutError(request=request) if timeout else APIConnectionError(request=request)
    calls = []
    async def handler(value):
        calls.append(value)
        if len(calls) == 1:
            raise error
        return ModelResponse(result=[AIMessage(content='Recovered')])
    middleware = ModelRetryMiddleware(max_retries=1, retry_on=retryable_model_error,
                                      initial_delay=0, jitter=False)
    if timeout:
        with pytest.raises(APITimeoutError):
            await middleware.awrap_model_call(None, handler)
        assert len(calls) == 1
    else:
        result = await middleware.awrap_model_call(None, handler)
        assert len(calls) == 2 and result.result[0].content == 'Recovered'
