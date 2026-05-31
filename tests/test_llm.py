from research_assistant.llm import OpenAICompatibleLLM, create_llm_from_env
from research_assistant.schemas import Message


def test_openai_compatible_llm_maps_tool_message_to_user_message():
    llm = OpenAICompatibleLLM(
        api_key="test-key",
        base_url="https://example.test/v1",
        model="test-model",
    )

    mapped = llm._to_chat_message(
        Message(role="tool", name="retrieved_context", content="chunk text")
    )

    assert mapped == {
        "role": "user",
        "content": "Tool result from retrieved_context:\nchunk text",
    }


def test_create_llm_from_env_reads_prefixed_runtime_settings(monkeypatch):
    monkeypatch.setenv("RESEARCH_ROUTER_API_KEY", "router-key")
    monkeypatch.setenv(
        "RESEARCH_ROUTER_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    monkeypatch.setenv("RESEARCH_ROUTER_MODEL", "qwen3.6-flash")
    monkeypatch.setenv("RESEARCH_ROUTER_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("RESEARCH_ROUTER_RETRY_ATTEMPTS", "1")
    monkeypatch.setenv("RESEARCH_ROUTER_MAX_TOKENS", "300")

    llm = create_llm_from_env(prefix="RESEARCH_ROUTER", name="router")

    assert isinstance(llm, OpenAICompatibleLLM)
    assert llm.api_key == "router-key"
    assert llm.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert llm.model == "qwen3.6-flash"
    assert llm.timeout_seconds == 12
    assert llm.retry_attempts == 1
    assert llm.max_tokens == 300
