import os
import json
import uuid
import hmac
import asyncio
from collections import defaultdict
import litellm
from fastapi import FastAPI, Request, Response, HTTPException, Depends
from fastapi.responses import StreamingResponse, JSONResponse
from piel.ledger import AuditLedger
from piel.compactor import get_dynamic_context_limit, estimate_tokens, compact_and_sign, COMPACT_THRESHOLD

litellm.drop_params = True

app = FastAPI(title="PIEL Agnostic Context & Audit Proxy")
ledger = AuditLedger(
    db_path=os.getenv("PIEL_DB_PATH", "piel_ledger.db"),
    key_path=os.getenv("PIEL_KEY_PATH", "piel_ed25519.key"),
)

_session_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


def _get_session_lock(session_id: str) -> asyncio.Lock:
    if len(_session_locks) > 10_000:
        idle = [k for k, v in _session_locks.items() if not v.locked()]
        for k in idle[:5_000]:
            _session_locks.pop(k, None)
    return _session_locks[session_id]


def _verify_client_auth(request: Request) -> None:
    proxy_key = os.getenv("PIEL_PROXY_KEY", "").strip()
    if not proxy_key:
        return
    provided = request.headers.get("X-PIEL-Key", "").strip()
    if not provided:
        auth = request.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    if not provided or not hmac.compare_digest(provided, proxy_key):
        raise HTTPException(status_code=401, detail="Unauthorized: invalid or missing PIEL proxy key")


def _resolve_session_id(request: Request) -> str:
    session_id = request.headers.get("X-Session-ID", "").strip()
    if session_id:
        return session_id
    if os.getenv("PIEL_REQUIRE_SESSION_ID", "false").lower() == "true":
        raise HTTPException(status_code=400, detail="Missing required X-Session-ID header")
    return f"ephemeral-{uuid.uuid4().hex}"


def _extract_upstream_api_key(request: Request) -> str | None:
    proxy_key = os.getenv("PIEL_PROXY_KEY", "").strip()
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token and token != proxy_key:
            return token
    return request.headers.get("x-api-key") or None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "auth_enabled": bool(os.getenv("PIEL_PROXY_KEY", "").strip()),
        "public_key": ledger.public_key_b64,
    }


@app.post("/v1/chat/completions", dependencies=[Depends(_verify_client_auth)])
async def openai_compatible_endpoint(request: Request):
    body = await request.json()
    model = body.get("model", "ollama/llama3")
    messages = body.get("messages", [])
    session_id = _resolve_session_id(request)
    api_key = _extract_upstream_api_key(request)

    try:
        async with _get_session_lock(session_id):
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
            "X-Session-ID": session_id,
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
                try:
                    async for chunk in stream:
                        d = chunk.model_dump()
                        usage = d.get("usage")
                        if usage and usage.get("prompt_tokens"):
                            ledger.record_usage(
                                session_id, model, usage["prompt_tokens"], usage.get("completion_tokens", 0)
                            )
                        yield f"data: {json.dumps(d)}\n\n"
                    yield "data: [DONE]\n\n"
                except Exception as stream_exc:
                    err_payload = {
                        "error": {
                            "message": f"PIEL upstream stream error ({model}): {str(stream_exc)}",
                            "type": "upstream_stream_error",
                        }
                    }
                    yield f"data: {json.dumps(err_payload)}\n\n"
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
    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"PIEL upstream error ({model}): {str(e)}", "type": "upstream_error"}},
        )


@app.post("/v1/messages", dependencies=[Depends(_verify_client_auth)])
async def anthropic_compatible_endpoint(request: Request):
    """Native Anthropic Messages API endpoint (supports streaming & non-streaming)."""
    body = await request.json()
    model = body.get("model", "anthropic/claude-sonnet-4-6")
    if "/" not in model:
        model = f"anthropic/{model}"

    session_id = _resolve_session_id(request)
    api_key = _extract_upstream_api_key(request)

    try:
        unified_messages = []
        if body.get("system"):
            sys_text = body["system"] if isinstance(body["system"], str) else json.dumps(body["system"])
            unified_messages.append({"role": "system", "content": sys_text})
        unified_messages.extend(body.get("messages", []))

        async with _get_session_lock(session_id):
            max_tokens = await get_dynamic_context_limit(model)
            used_tokens = estimate_tokens(ledger, session_id, unified_messages)
            checkpoint_meta = None

            if used_tokens >= int(max_tokens * COMPACT_THRESHOLD):
                unified_messages, checkpoint_meta = await compact_and_sign(
                    ledger, session_id, model, unified_messages, api_key
                )

        is_stream = body.get("stream", False)
        resp_headers = {
            "X-Session-ID": session_id,
            "X-PIEL-Model": model,
            "X-PIEL-Context-Limit": str(max_tokens),
        }
        if checkpoint_meta:
            resp_headers["X-PIEL-Checkpoint-Hash"] = checkpoint_meta["hash"]
            resp_headers["X-PIEL-Checkpoint-Sig"] = checkpoint_meta["sig"]

        if is_stream:
            kwargs = {k: v for k, v in body.items() if k not in ("model", "messages", "system", "stream")}
            kwargs["stream_options"] = {"include_usage": True}
            if api_key:
                kwargs["api_key"] = api_key

            stream = await litellm.acompletion(model=model, messages=unified_messages, stream=True, **kwargs)
            msg_id = f"msg_{uuid.uuid4().hex[:24]}"

            async def anthropic_sse_gen():
                start_evt = {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": None,
                        "usage": {"input_tokens": used_tokens, "output_tokens": 0},
                    },
                }
                yield f"event: message_start\ndata: {json.dumps(start_evt)}\n\n"
                yield (
                    "event: content_block_start\ndata: "
                    f"{json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                )

                output_tokens = 0
                try:
                    async for chunk in stream:
                        d = chunk.model_dump()
                        usage = d.get("usage")
                        if usage and usage.get("prompt_tokens"):
                            output_tokens = usage.get("completion_tokens", 0)
                            ledger.record_usage(session_id, model, usage["prompt_tokens"], output_tokens)
                        choices = d.get("choices") or []
                        delta_text = choices[0].get("delta", {}).get("content") if choices else None
                        if delta_text:
                            evt = {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "text_delta", "text": delta_text},
                            }
                            yield f"event: content_block_delta\ndata: {json.dumps(evt)}\n\n"

                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"
                    delta_msg = {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": output_tokens},
                    }
                    yield f"event: message_delta\ndata: {json.dumps(delta_msg)}\n\n"
                    yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
                except Exception as stream_exc:
                    err_evt = {
                        "type": "error",
                        "error": {
                            "type": "upstream_stream_error",
                            "message": f"PIEL upstream stream error ({model}): {str(stream_exc)}",
                        },
                    }
                    yield f"event: error\ndata: {json.dumps(err_evt)}\n\n"

            return StreamingResponse(anthropic_sse_gen(), media_type="text/event-stream", headers=resp_headers)

        sys_msgs = [m["content"] for m in unified_messages if m["role"] == "system"]
        chat_msgs = [m for m in unified_messages if m["role"] != "system"]
        kwargs = {k: v for k, v in body.items() if k not in ("model", "messages", "system", "stream")}
        if sys_msgs:
            kwargs["system"] = "\n\n".join(sys_msgs)
        if api_key:
            kwargs["api_key"] = api_key

        resp = await litellm.anthropic_messages(model=model, messages=chat_msgs, **kwargs)
        d = resp.model_dump() if hasattr(resp, "model_dump") else resp
        usage = d.get("usage", {})
        if usage.get("input_tokens"):
            ledger.record_usage(session_id, model, usage["input_tokens"], usage.get("output_tokens", 0))
        return Response(content=json.dumps(d), media_type="application/json", headers=resp_headers)
    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(
            status_code=502,
            content={"type": "error", "error": {"type": "upstream_error", "message": f"PIEL upstream error ({model}): {str(e)}"}},
        )


@app.get("/v1/audit/{session_id}", dependencies=[Depends(_verify_client_auth)])
def get_audit_receipt(session_id: str):
    return ledger.export_session(session_id)


@app.get("/v1/audit/{session_id}/verify", dependencies=[Depends(_verify_client_auth)])
def verify_audit_chain(session_id: str):
    receipt = ledger.export_session(session_id)
    if not receipt["checkpoints"]:
        raise HTTPException(status_code=404, detail="No checkpoints found for session")
    return ledger.verify_receipt(receipt)