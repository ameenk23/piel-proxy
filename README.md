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
