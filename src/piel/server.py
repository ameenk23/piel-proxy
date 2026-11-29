import os
import json
import litellm
from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from piel.ledger import AuditLedger
from piel.compactor import get_dynamic_context_limit, estimate_tokens, compact_and_sign, COMPACT_THRESHOLD

litellm.drop_params = True

app = FastAPI(title="PIEL Agnostic Context & Audit Proxy")
ledger = AuditLedger(
    db_path=os.getenv("PIEL_DB_PATH", "piel_ledger.db"),
    key_path=os.getenv("PIEL_KEY_PATH", "piel_ed25519.key"),
)


def _extract_api_key(request: Request) -> str | None:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return auth.replace("Bearer ", "").strip() or None
    return request.headers.get("x-api-key") or None


@app.get("/health")
def health():
    return {"status": "ok", "public_key": ledger.public_key_b64}


@app.post("/v1/chat/completions")
async def openai_compatible_endpoint(request: Request):
    body = await request.json()
    model = body.get("model", "ollama/llama3")
    messages = body.get("messages", [])
    session_id = request.headers.get("X-Session-ID", "default-session")
    api_key = _extract_api_key(request)

    try:
        max_tokens = await get_dynamic_context_limit(model)
        used_tokens = estimate_tokens(ledger, session_id, messages)
        checkpoint_meta = None

        if used_tokens >= int(max_tokens * COMPACT_THRESHOLD):
            messages, checkpoint_meta = await compact_and_sign(ledger, session_id, model, messages, api_key)
            body["messages"] = messages

        is_stream = body.get("stream", False)
        kwargs = {k: v for k, v in body.items() if k not in ("model", "messages", "stream")}
        if api_key and api_key != "ollama":
            kwargs["api_key"] = api_key

        resp_headers = {
            "X-PIEL-Model": model,
            "X-PIEL-Context-Limit": str(max_tokens),
            "X-PIEL-Est-Tokens": str(used_tokens),
        }
        if checkpoint_meta:
            resp_headers["X-PIEL-Checkpoint-Hash"] = checkpoint_meta["hash"]
            resp_headers["X-PIEL-Checkpoint-Sig"] = checkpoint_meta["sig"]

        if is_stream:
            kwargs["stream_options"] = {"include_usage": True}
            stream = await litellm.acompletion(model=model, messages=messages, stream=True, **kwargs)

            async def sse_gen():
                async for chunk in stream:
                    d = chunk.model_dump()
                    usage = d.get("usage")
                    if usage and usage.get("prompt_tokens"):
                        ledger.record_usage(session_id, model, usage["prompt_tokens"], usage.get("completion_tokens", 0))
                    yield f"data: {json.dumps(d)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_gen(), media_type="text/event-stream", headers=resp_headers)

        resp = await litellm.acompletion(model=model, messages=messages, stream=False, **kwargs)
        d = resp.model_dump()
        if d.get("usage"):
            ledger.record_usage(
                session_id,
                model,
                d["usage"].get("prompt_tokens", used_tokens),
                d["usage"].get("completion_tokens", 0),
            )
        return Response(content=json.dumps(d), media_type="application/json", headers=resp_headers)
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"PIEL upstream error ({model}): {str(e)}", "type": "upstream_error"}},
        )


@app.post("/v1/messages")
async def anthropic_compatible_endpoint(request: Request):
    """Native Anthropic Messages API endpoint (supports Claude Code & Anthropic SDKs)."""
    body = await request.json()
    model = body.get("model", "anthropic/claude-sonnet-4-6")
    if "/" not in model:
        model = f"anthropic/{model}"

    session_id = request.headers.get("X-Session-ID", "anthropic-session")
    api_key = _extract_api_key(request)

    try:
        unified_messages = []
        if body.get("system"):
            sys_text = body["system"] if isinstance(body["system"], str) else json.dumps(body["system"])
            unified_messages.append({"role": "system", "content": sys_text})
        unified_messages.extend(body.get("messages", []))

        max_tokens = await get_dynamic_context_limit(model)
        used_tokens = estimate_tokens(ledger, session_id, unified_messages)
        checkpoint_meta = None

        if used_tokens >= int(max_tokens * COMPACT_THRESHOLD):
            unified_messages, checkpoint_meta = await compact_and_sign(ledger, session_id, model, unified_messages, api_key)

        sys_msgs = [m["content"] for m in unified_messages if m["role"] == "system"]
        chat_msgs = [m for m in unified_messages if m["role"] != "system"]

        kwargs = {k: v for k, v in body.items() if k not in ("model", "messages", "system", "stream")}
        if sys_msgs:
            kwargs["system"] = "\n\n".join(sys_msgs)
        if api_key:
            kwargs["api_key"] = api_key

        resp_headers = {"X-PIEL-Model": model, "X-PIEL-Context-Limit": str(max_tokens)}
        if checkpoint_meta:
            resp_headers["X-PIEL-Checkpoint-Hash"] = checkpoint_meta["hash"]
            resp_headers["X-PIEL-Checkpoint-Sig"] = checkpoint_meta["sig"]

        resp = await litellm.anthropic_messages(model=model, messages=chat_msgs, **kwargs)
        d = resp.model_dump() if hasattr(resp, "model_dump") else resp
        usage = d.get("usage", {})
        if usage.get("input_tokens"):
            ledger.record_usage(session_id, model, usage["input_tokens"], usage.get("output_tokens", 0))
        return Response(content=json.dumps(d), media_type="application/json", headers=resp_headers)
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={"type": "error", "error": {"type": "upstream_error", "message": f"PIEL upstream error ({model}): {str(e)}"}},
        )


@app.get("/v1/audit/{session_id}")
def get_audit_receipt(session_id: str):
    return ledger.export_session(session_id)


@app.get("/v1/audit/{session_id}/verify")
def verify_audit_chain(session_id: str):
    receipt = ledger.export_session(session_id)
    if not receipt["checkpoints"]:
        raise HTTPException(status_code=404, detail="No checkpoints found for session")
    return ledger.verify_receipt(receipt)
