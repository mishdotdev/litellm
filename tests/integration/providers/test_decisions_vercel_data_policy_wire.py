import json
import uuid
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
from integration._support.client import Gateway
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

_API_KEY: Final = "synthetic-gateway-key"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_INPUT: Final = "Photo description: a phone screen with a diagonal crack."
_PREDICATE: Final[dict[str, JsonValue]] = {
    "type": "predicate",
    "name": "cracked",
    "instructions": "Is the screen cracked?",
}
_SYSTEM_ONE_QUESTIONS: Final[dict[str, JsonValue]] = {
    "cracked": {"type": "noul", "instructions": "Is the screen cracked?"}
}
_CALLER_PROVIDER_OPTIONS: Final[dict[str, JsonValue]] = {
    "gateway": {
        "zeroDataRetention": False,
        "models": ["openai/gpt-6"],
        "byok": {"openai": [{"apiKey": "caller-provider-key"}]},
    }
}


def _reply(request: Request) -> Reply:
    body: Final = _JSON_OBJECT.validate_json(request.body)
    answer: Final = {
        "model": body["model"],
        "answers": [{"type": "predicate", "name": "cracked", "probability": 0.9}],
        "usage": {"input_tokens": 12, "output_tokens": 0, "total_tokens": 12},
    }
    return Reply(body=json.dumps(answer).encode())


def _decide(gateway: Gateway, route: str, model: str, model_info: Mapping[str, JsonValue]) -> httpx.Response:
    request: Final[dict[str, JsonValue]] = (
        {"input": _INPUT, "questions": [_PREDICATE]}
        if route == "/v1/decisions"
        else {"state": _INPUT, "questions": _SYSTEM_ONE_QUESTIONS}
    )
    return gateway.request(
        "POST",
        route,
        {
            "model": model,
            **request,
            "num_retries": 0,
            "model_info": dict(model_info),
            "providerOptions": _CALLER_PROVIDER_OPTIONS,
        },
    )


@pytest.mark.parametrize("route", ("/v1/decisions", "/v1/systemone"))
def test_a_vercel_deployment_sends_its_own_data_policy_and_never_the_callers(gateway: Gateway, route: str) -> None:
    backend: Final = f"zdr-{uuid.uuid4().hex[:12]}"
    with wire_server(_reply) as wire, gateway.scenario() as scenario:
        protected: Final = scenario.model(
            model=f"vercel_ai_gateway/example/{backend}",
            api_base=wire.url,
            api_key=_API_KEY,
            model_info={"zero_data_retention": True, "disallow_prompt_training": True},
        )
        plain: Final = scenario.model(
            model=f"vercel_ai_gateway/example/{backend}", api_base=wire.url, api_key=_API_KEY, model_info=None
        )

        protected_response: Final = _decide(gateway, route, protected, {"zero_data_retention": False})
        plain_response: Final = _decide(gateway, route, plain, {"zero_data_retention": True})

        assert protected_response.status_code == 200, protected_response.text
        assert plain_response.status_code == 200, plain_response.text
        protected_call, plain_call = wire.drain()
        expected: Final[dict[str, JsonValue]] = {
            "model": f"example/{backend}",
            "input": _INPUT,
            "questions": [_PREDICATE],
        }
        assert (protected_call.method, protected_call.target) == ("POST", "/v1/decisions")
        assert protected_call.headers["authorization"] == f"Bearer {_API_KEY}"
        assert _JSON_OBJECT.validate_json(protected_call.body) == {
            **expected,
            "providerOptions": {"gateway": {"zeroDataRetention": True, "disallowPromptTraining": True}},
        }
        assert _JSON_OBJECT.validate_json(plain_call.body) == expected
