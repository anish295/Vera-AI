"""FastAPI application and compose entrypoint for magicpin Vera AI Challenge."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from composer import compose
from config import active_model_label, get_settings
from conversation_handlers import respond
from storage import VALID_SCOPES, StateStore

START_TIME = time.time()
settings = get_settings()
store = StateStore(db_path=settings.db_path)

app = FastAPI(
    title="Vera AI Challenge Bot",
    version=settings.version,
    description="4-context proactive merchant & customer WhatsApp engagement engine",
)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        cleaned = ts.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    from_role: str = "merchant"
    message: str
    received_at: str = ""
    turn_number: int = 2


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "service": "vera-ai-challenge-bot",
        "status": "ok",
        "version": settings.version,
        "endpoints": [
            "GET /v1/healthz",
            "GET /v1/metadata",
            "POST /v1/context",
            "POST /v1/tick",
            "POST /v1/reply",
        ],
    }


@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": store.get_counts(),
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    return {
        "team_name": settings.team_name,
        "team_members": list(settings.team_members),
        "model": active_model_label(settings),
        "approach": (
            "4-context strongest-signal selector + grounded deterministic LLM composer "
            "with numeric/URL/taboo validator, input-hash cache, rule-based fallback, "
            "and stateful multi-turn reply router"
        ),
        "contact_email": settings.contact_email,
        "version": settings.version,
        "submitted_at": settings.submitted_at,
    }


@app.post("/v1/context")
async def push_context(request: Request) -> JSONResponse:
    raw = await request.body()
    if len(raw) > settings.max_context_bytes:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "payload_too_large",
                "details": f"Payload exceeds {settings.max_context_bytes} bytes limit",
            },
        )
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_json", "details": str(exc)},
        )

    if not isinstance(data, dict):
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_payload", "details": "Body must be a JSON object"},
        )

    scope = data.get("scope")
    if scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"scope must be one of {VALID_SCOPES}",
            },
        )

    context_id = data.get("context_id")
    version = data.get("version")
    payload = data.get("payload")
    delivered_at = data.get("delivered_at")

    if not isinstance(context_id, str) or not context_id.strip():
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_context_id", "details": "context_id must be a non-empty string"},
        )
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_version", "details": "version must be an integer >= 1"},
        )
    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_payload", "details": "payload must be an object"},
        )
    if not isinstance(delivered_at, str) or not delivered_at.strip():
        delivered_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    status, eff_version, stored_at = store.upsert_context(
        scope=scope,
        context_id=context_id.strip(),
        version=version,
        payload=payload,
        delivered_at=delivered_at,
    )
    if status == "stale":
        return JSONResponse(
            status_code=409,
            content={
                "accepted": False,
                "reason": "stale_version",
                "current_version": eff_version,
            },
        )
    return JSONResponse(
        status_code=200,
        content={
            "accepted": True,
            "ack_id": f"ack_{context_id.strip()}_v{eff_version}",
            "stored_at": stored_at,
        },
    )


def _has_valid_consent(customer: dict[str, Any] | None) -> bool:
    if customer is None:
        return True
    identity = customer.get("identity") or {}
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}
    if identity.get("phone_redacted") is None and "phone_redacted" in identity:
        return False
    if prefs.get("channel") == "none_recorded":
        return False
    if prefs.get("reminder_opt_in") is False:
        return False
    if not consent.get("scope"):
        return False
    return True


def _is_eligible_trigger(trg_id: str, now_dt: datetime | None) -> tuple[bool, int, dict[str, Any] | None]:
    trg = store.get_context("trigger", trg_id)
    if not trg:
        return (False, 0, None)
    expires_dt = _parse_iso(trg.get("expires_at"))
    if now_dt and expires_dt and expires_dt < now_dt:
        return (False, 0, None)
    suppression_key = trg.get("suppression_key") or f"trg:{trg_id}"
    if store.is_suppressed(suppression_key):
        return (False, 0, None)
    merchant_id = trg.get("merchant_id")
    if not merchant_id or store.is_opted_out(f"merchant:{merchant_id}"):
        return (False, 0, None)
    merchant = store.get_context("merchant", merchant_id)
    if not merchant:
        return (False, 0, None)
    category = store.get_context("category", merchant.get("category_slug", ""))
    if not category:
        return (False, 0, None)
    customer_id = trg.get("customer_id")
    if trg.get("scope") == "customer" or customer_id:
        if not customer_id or store.is_opted_out(f"customer:{customer_id}"):
            return (False, 0, None)
        customer = store.get_context("customer", customer_id)
        if not customer or not _has_valid_consent(customer):
            return (False, 0, None)
    urgency = int(trg.get("urgency", 1) or 1)
    return (True, urgency, trg)


def _build_action_for_trigger(
    trg_id: str,
    now_dt: datetime | None,
) -> dict[str, Any] | None:
    ok, _, trg = _is_eligible_trigger(trg_id, now_dt)
    if not ok or trg is None:
        return None
    merchant_id = trg["merchant_id"]
    merchant = store.get_context("merchant", merchant_id)
    category = store.get_context("category", merchant.get("category_slug", ""))
    customer_id = trg.get("customer_id")
    customer = store.get_context("customer", customer_id) if customer_id else None

    composed = compose(category=category, merchant=merchant, trigger=trg, customer=customer)
    conv_id = f"conv_{merchant_id}_{trg_id}"
    if store.has_conversation(conv_id):
        conv_id = f"conv_{merchant_id}_{trg_id}_{int(time.time() * 1000)}"

    return {
        "conversation_id": conv_id,
        "merchant_id": merchant_id,
        "customer_id": customer_id,
        "send_as": composed["send_as"],
        "trigger_id": trg_id,
        "template_name": composed["template_name"],
        "template_params": composed["template_params"],
        "body": composed["body"],
        "cta": composed["cta"],
        "suppression_key": composed["suppression_key"],
        "rationale": composed["rationale"],
    }


@app.post("/v1/tick")
async def tick(body: TickBody) -> dict[str, Any]:
    now_dt = _parse_iso(body.now)
    candidates: list[tuple[int, str, dict[str, Any]]] = []
    seen_trg: set[str] = set()

    for trg_id in body.available_triggers:
        if trg_id in seen_trg:
            continue
        seen_trg.add(trg_id)
        ok, urgency, trg = _is_eligible_trigger(trg_id, now_dt)
        if ok and trg is not None:
            candidates.append((urgency, trg_id, trg))

    candidates.sort(key=lambda item: (-item[0], item[1]))

    selected_trg_ids: list[str] = []
    seen_merchant_vera: set[str] = set()
    for _, trg_id, trg in candidates:
        mid = trg.get("merchant_id")
        is_customer = bool(trg.get("customer_id") or trg.get("scope") == "customer")
        if not is_customer and mid in seen_merchant_vera:
            continue
        selected_trg_ids.append(trg_id)
        if not is_customer and mid:
            seen_merchant_vera.add(mid)
        if len(selected_trg_ids) >= settings.max_actions_per_tick:
            break

    sem = asyncio.Semaphore(settings.tick_concurrency)

    async def _run_one(tid: str) -> dict[str, Any] | None:
        async with sem:
            return await asyncio.to_thread(_build_action_for_trigger, tid, now_dt)

    results = await asyncio.gather(*(_run_one(tid) for tid in selected_trg_ids))
    actions: list[dict[str, Any]] = []
    for action in results:
        if not action:
            continue
        store.mark_suppressed(
            action["suppression_key"],
            {"trigger_id": action["trigger_id"], "conversation_id": action["conversation_id"]},
        )
        store.save_conversation_turn(
            action["conversation_id"],
            {"from": "bot", "body": action["body"], "cta": action["cta"]},
            meta_updates={
                "merchant_id": action["merchant_id"],
                "customer_id": action["customer_id"],
                "trigger_id": action["trigger_id"],
                "send_as": action["send_as"],
            },
        )
        actions.append(action)

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody) -> dict[str, Any]:
    return await asyncio.to_thread(
        respond,
        conversation_id=body.conversation_id,
        merchant_id=body.merchant_id,
        customer_id=body.customer_id,
        from_role=body.from_role,
        message=body.message,
        received_at=body.received_at,
        turn_number=body.turn_number,
        store=store,
    )


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    store.clear_all()
    return {"wiped": True}
