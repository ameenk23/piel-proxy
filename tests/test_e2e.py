import json
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from fastapi.testclient import TestClient
import piel.server as server_mod
from piel.ledger import AuditLedger

client = TestClient(server_mod.app)

@pytest.fixture(autouse=True)

def isolated_ledger(tmp_path, monkeypatch):
    test_ledger = AuditLedger(
        db_path=str(tmp_path / "test_ledger.db"),
        key_path=str(tmp_path / "test_ed25519.key"),
    )
    monkeypatch.setattr(server_mod, "ledger", test_ledger)
    return test_ledger
def _mock_llm_response(content: str, prompt_tokens: int = 100):
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.model_dump.return_value = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 20},
    }
    resp.choices = [choice]
    return resp


@patch("litellm.acompletion", new_callable=AsyncMock)
@patch("piel.server.get_dynamic_context_limit", new_callable=AsyncMock)
def test_e2e_compaction_pinning_and_cryptographic_verification(mock_limit, mock_acompletion):
    mock_limit.return_value = 200
    mock_acompletion.side_effect = [
        _mock_llm_response('{"completed": ["step1"], "next": "step2"}', prompt_tokens=50),
        _mock_llm_response("Continuing step 2 with pinned rule intact.", prompt_tokens=90),
    ]

    messages = [
        {"role": "system", "content": "[PINNED] Never share PII outside EU servers."},
        {"role": "user", "content": "A" * 300},
        {"role": "assistant", "content": "B" * 300},
        {"role": "user", "content": "C" * 300},
        {"role": "assistant", "content": "D" * 300},
        {"role": "user", "content": "Proceed to step 2"},
    ]

    res = client.post(
        "/v1/chat/completions",
        json={"model": "ollama/qwen3:8b", "messages": messages},
        headers={"X-Session-ID": "e2e-session-1"},
    )
    assert res.status_code == 200
    assert "X-PIEL-Checkpoint-Hash" in res.headers
    assert "X-PIEL-Checkpoint-Sig" in res.headers

    forwarded_messages = mock_acompletion.call_args_list[1].kwargs["messages"]
    assert any("Never share PII outside EU servers." in m["content"] for m in forwarded_messages)

    verify_res = client.get("/v1/audit/e2e-session-1/verify")
    assert verify_res.status_code == 200
    assert verify_res.json()["valid"] is True

    receipt = client.get("/v1/audit/e2e-session-1").json()
    tampered = json.loads(json.dumps(receipt))
    tampered["checkpoints"][0]["state_json"] += " "
    assert AuditLedger.verify_receipt(tampered)["valid"] is False


@patch("litellm.acompletion", new_callable=AsyncMock)
@patch("piel.server.get_dynamic_context_limit", new_callable=AsyncMock)
def test_session_isolation_ephemeral_and_strict(mock_limit, mock_acompletion, monkeypatch):
    mock_limit.return_value = 8192
    mock_acompletion.return_value = _mock_llm_response("ok", prompt_tokens=10)

    r1 = client.post("/v1/chat/completions", json={"model": "ollama/qwen3:8b", "messages": [{"role": "user", "content": "hi"}]})
    r2 = client.post("/v1/chat/completions", json={"model": "ollama/qwen3:8b", "messages": [{"role": "user", "content": "hi"}]})
    assert r1.status_code == 200
    assert r1.headers["X-Session-ID"].startswith("ephemeral-")
    assert r1.headers["X-Session-ID"] != r2.headers["X-Session-ID"]

    monkeypatch.setenv("PIEL_REQUIRE_SESSION_ID", "true")
    r3 = client.post("/v1/chat/completions", json={"model": "ollama/qwen3:8b", "messages": [{"role": "user", "content": "hi"}]})
    assert r3.status_code == 400


@patch("litellm.acompletion", new_callable=AsyncMock)
@patch("piel.server.get_dynamic_context_limit", new_callable=AsyncMock)
def test_proxy_client_auth_guard(mock_limit, mock_acompletion, monkeypatch):
    mock_limit.return_value = 8192
    mock_acompletion.return_value = _mock_llm_response("ok", prompt_tokens=10)
    monkeypatch.setenv("PIEL_PROXY_KEY", "secret-proxy-token")

    unauth = client.post("/v1/chat/completions", json={"model": "ollama/qwen3:8b", "messages": [{"role": "user", "content": "hi"}]})
    assert unauth.status_code == 401

    auth = client.post(
        "/v1/chat/completions",
        json={"model": "ollama/qwen3:8b", "messages": [{"role": "user", "content": "hi"}]},
        headers={"X-PIEL-Key": "secret-proxy-token"},
    )
    assert auth.status_code == 200


@patch("litellm.acompletion", new_callable=AsyncMock)
@patch("piel.server.get_dynamic_context_limit", new_callable=AsyncMock)
def test_anthropic_streaming_and_midstream_error(mock_limit, mock_acompletion):
    mock_limit.return_value = 8192

    async def fake_stream():
        c1 = MagicMock()
        c1.model_dump.return_value = {"choices": [{"delta": {"content": "Hello "}}]}
        yield c1
        raise RuntimeError("Upstream connection reset")

    mock_acompletion.return_value = fake_stream()

    res = client.post(
        "/v1/messages",
        json={"model": "claude-sonnet-4-6", "stream": True, "messages": [{"role": "user", "content": "Hi"}]},
        headers={"X-Session-ID": "anth-stream-1"},
    )
    assert res.status_code == 200
    assert "event: message_start" in res.text
    assert "Hello " in res.text
    assert "event: error" in res.text
    assert "Upstream connection reset" in res.text