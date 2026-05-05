from __future__ import annotations

from llm.base import normalize_chat_response


def test_normalize_openai() -> None:
    data = {
        "id": "1",
        "model": "m",
        "choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    }
    n = normalize_chat_response("openai", data)
    assert n["message"]["content"] == "hi"


def test_normalize_native_minimal() -> None:
    data = {"message": {"role": "assistant", "content": "x"}, "done": True}
    n = normalize_chat_response("native", data)
    assert n["message"]["content"] == "x"
