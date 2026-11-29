import json
from unittest.mock import AsyncMock, patch, MagicMock
from fastapi.testclient import TestClient
from piel.server import app, ledger
from piel.ledger import AuditLedger

client = TestClient(app)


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
    mock_limit.return_value = 200  # Small context window to trigger 75% compaction immediately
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

    # Verify the pinned rule was preserved in the forwarded upstream call
    forwarded_messages = mock_acompletion.call_args_list[1].kwargs["messages"]
    assert any("Never share PII outside EU servers." in m["content"] for m in forwarded_messages)

    # Verify cryptographic audit chain via API
    verify_res = client.get("/v1/audit/e2e-session-1/verify")
    assert verify_res.status_code == 200
    assert verify_res.json()["valid"] is True

    # Prove tamper detection works offline
    receipt = client.get("/v1/audit/e2e-session-1").json()
    tampered = json.loads(json.dumps(receipt))
    tampered["checkpoints"][0]["state_json"] += " "
    assert AuditLedger.verify_receipt(tampered)["valid"] is False