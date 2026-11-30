# PIEL (Persistent Intelligence & Execution Layer)

Transparent, model-agnostic HTTP proxy for verifiable agent state compaction and Ed25519-signed context handoffs.

PIEL intercepts OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) wire traffic, tracks upstream token telemetry, compacts evictable turns before context saturation, locks `[PINNED]` / `system` constraints across resets, and writes each state transition to an RFC 8785 (JCS) SHA-256 hash chain signed with Ed25519.

```text
Agent / SDK (OpenAI, Anthropic, Claude Code, Ollama)
   │
   ▼  [http://127.0.0.1:8080/v1](http://127.0.0.1:8080/v1)
┌────────────────────────────────────────────────────────┐
│  PIEL Proxy                                            │
│  ├─ Dynamic context introspection (Ollama / LiteLLM)   │
│  ├─ Strict session isolation & per-session locking     │
│  ├─ Constraint pinning (zero system/rule decay)        │
│  ├─ 75% threshold compaction -> RFC 8785 Canonical JSON│
│  └─ SHA-256 hash chain + Ed25519 handoff signatures    │
└────────────────────────────────────────────────────────┘
   │
   ▼
Upstream LLM (ollama/*, anthropic/*, openai/*, gemini/*)
```

## Quickstart

```bash
git clone [https://github.com/ameenk23/piel-proxy.git](https://github.com/ameenk23/piel-proxy.git) && cd piel-proxy
pip install -e ".[dev]"
piel start --port 8080
```

Point any SDK at `http://127.0.0.1:8080/v1`:

```python
from openai import OpenAI

client = OpenAI(
    base_url="[http://127.0.0.1:8080/v1](http://127.0.0.1:8080/v1)",
    api_key="ollama",
    default_headers={"X-Session-ID": "run-01"},
)

res = client.chat.completions.with_raw_response.create(
    model="ollama/qwen3:4b-instruct",
    messages=[
        {"role": "system", "content": "[PINNED] Strictly comply with EU GDPR data residency."},
        {"role": "user", "content": "Audit Frankfurt sub-processor agreements."},
    ],
)

print(res.headers.get("x-piel-checkpoint-hash"))
print(res.headers.get("x-piel-checkpoint-sig"))
```

For native Anthropic SDKs / Claude Code:

```bash
export ANTHROPIC_BASE_URL="[http://127.0.0.1:8080](http://127.0.0.1:8080)"
```

## Offline Receipt Verification

Export any session's hash-chained checkpoints and verify integrity offline without DB access:

```bash
piel export run-01 --out receipt.json
piel verify receipt.json
# {"valid": true, "verified_checkpoints": 1}
```

## Configuration

| Env Var | Default | Description |
| :--- | :--- | :--- |
| `PIEL_COMPACT_THRESHOLD` | `0.75` | Context utilization trigger (`0.0`–`1.0`) |
| `PIEL_EXTRACTOR_MODEL` | *(active model)* | Model used for structured state extraction |
| `PIEL_DEFAULT_CTX` | `8192` | Fallback context limit if introspection fails |
| `PIEL_PROXY_KEY` | *(unset)* | Optional shared secret required via `X-PIEL-Key` header |
| `PIEL_REQUIRE_SESSION_ID` | `false` | Reject requests missing `X-Session-ID` (`400`) instead of assigning ephemeral UUIDs |
| `OLLAMA_API_BASE` | `http://localhost:11434` | Upstream Ollama host |
| `PIEL_DB_PATH` | `piel_ledger.db` | SQLite ledger path |
| `PIEL_KEY_PATH` | `piel_ed25519.key` | Ed25519 private key path |

## Endpoints

- `POST /v1/chat/completions` — OpenAI-compatible ingress (streaming & non-streaming)
- `POST /v1/messages` — Native Anthropic Messages ingress (streaming & non-streaming)
- `GET /v1/audit/{session_id}` — Export signed JSON receipt
- `GET /v1/audit/{session_id}/verify` — Verify session hash chain & Ed25519 signatures
- `GET /health` — Liveness, auth status & active Ed25519 public key

## Test

```bash
pytest -v
```

## License

MIT — Noorul Ameen
