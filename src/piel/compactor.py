import os
import json
import httpx
import litellm
from piel.ledger import AuditLedger

OLLAMA_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
COMPACT_THRESHOLD = float(os.getenv("PIEL_COMPACT_THRESHOLD", "0.75"))


async def get_dynamic_context_limit(model: str) -> int:
    if model.startswith("ollama/"):
        raw_name = model.split("/", 1)[1]
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                r = await client.post(f"{OLLAMA_BASE}/api/show", json={"name": raw_name})
                if r.status_code == 200:
                    data = r.json()
                    for line in data.get("parameters", "").splitlines():
                        if "num_ctx" in line:
                            return int(line.split()[-1])
                    for k, v in data.get("model_info", {}).items():
                        if k.endswith(".context_length"):
                            return int(v)
        except Exception:
            pass
    try:
        limit = litellm.get_max_tokens(model)
        if limit:
            return int(limit)
    except Exception:
        pass
    return int(os.getenv("PIEL_DEFAULT_CTX", "8192"))


def estimate_tokens(ledger: AuditLedger, session_id: str, messages: list[dict]) -> int:
    last = ledger.get_last_usage(session_id)
    latest_delta = max(1, len(str(messages[-1].get("content", ""))) // 3) if messages else 0
    if last:
        return last[0] + last[1] + latest_delta
    return sum(len(str(m.get("content", ""))) // 3 + 4 for m in messages)


async def compact_and_sign(
    ledger: AuditLedger,
    session_id: str,
    model: str,
    messages: list[dict],
    api_key: str | None = None,
) -> tuple[list[dict], dict | None]:
    pinned = [
        m for m in messages
        if m.get("role") == "system" or "[PINNED]" in str(m.get("content", ""))
    ]
    recent = messages[-4:] if len(messages) > 4 else messages
    middle = [m for m in messages if m not in pinned and m not in recent]

    if not middle:
        return messages, None

    extract_prompt = [
        {
            "role": "system",
            "content": (
                "Extract exact verified facts, file paths, completed steps, tool outputs, "
                "and remaining tasks into concise JSON. Do not omit constraints."
            ),
        },
        {"role": "user", "content": json.dumps(middle)},
    ]
    extractor_model = os.getenv("PIEL_EXTRACTOR_MODEL", model)
    kwargs = {"api_key": api_key} if api_key and api_key != "ollama" else {}

    res = await litellm.acompletion(
        model=extractor_model,
        messages=extract_prompt,
        temperature=0,
        **kwargs,
    )
    summary = res.choices[0].message.content

    clean_pinned = [m for m in pinned if "[VERIFIED_CHECKPOINT_STATE]" not in str(m.get("content", ""))]
    meta = ledger.sign_and_store(session_id, model, clean_pinned, summary)

    new_messages = (
        clean_pinned
        + [{"role": "system", "content": f"[VERIFIED_CHECKPOINT_STATE:{meta['hash'][:12]}]\n{summary}"}]
        + recent
    )
    ledger.record_usage(session_id, model, sum(len(str(m.get("content", ""))) // 3 for m in new_messages), 0)
    return new_messages, meta
