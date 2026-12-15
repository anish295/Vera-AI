"""Conversation state machine and reply routing (Phase 2 skeleton -> upgraded in Phase 4)."""

from __future__ import annotations

import re
from typing import Any

from storage import StateStore

AUTO_REPLY_PATTERNS = (
    "thank you for contacting",
    "thanks for contacting",
    "automated assistant",
    "auto-reply",
    "auto reply",
    "our team will respond shortly",
    "will get back to you",
    "currently unavailable",
    "away from",
)

STOP_PATTERNS = (
    "stop",
    "unsubscribe",
    "not interested",
    "don't message",
    "do not message",
    "stop messaging",
    "spam",
    "leave me alone",
    "block",
)

INTENT_PATTERNS = (
    "yes",
    "ok",
    "okay",
    "let's do it",
    "lets do it",
    "go ahead",
    "please update",
    "send me",
    "confirm",
    "sure",
    "haan",
    "ha",
    "kar do",
    "bhejo",
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def respond(
    conversation_id: str,
    merchant_id: str | None,
    customer_id: str | None,
    from_role: str,
    message: str,
    received_at: str,
    turn_number: int,
    store: StateStore,
) -> dict[str, Any]:
    """Produce send | wait | end decision for an incoming reply."""
    norm = _normalize(message)
    meta, turns = store.get_conversation(conversation_id)
    prior_bot_bodies = {
        _normalize(t["body"]) for t in turns if t.get("from") == "bot" and t.get("body")
    }

    store.save_conversation_turn(
        conversation_id,
        {
            "from": from_role,
            "body": message,
            "received_at": received_at,
            "turn_number": turn_number,
        },
        meta_updates={"merchant_id": merchant_id, "customer_id": customer_id},
    )

    if any(p in norm for p in STOP_PATTERNS):
        if merchant_id:
            store.mark_opted_out(f"merchant:{merchant_id}", "explicit_stop_or_hostile")
        return {
            "action": "end",
            "rationale": "Detected opt-out or hostility; closing conversation gracefully.",
        }

    is_auto = any(p in message.lower() for p in AUTO_REPLY_PATTERNS)
    if is_auto:
        streak = store.record_merchant_auto_reply(merchant_id or conversation_id, norm)
        conv_auto = meta.get("auto_reply_count", 0) + 1
        eff_count = max(streak, conv_auto)
        store.save_conversation_turn(
            conversation_id,
            {"from": "system", "event": "auto_reply_detected", "count": eff_count},
            meta_updates={"auto_reply_count": conv_auto},
        )
        if eff_count >= 3:
            return {
                "action": "end",
                "rationale": f"Auto-reply detected {eff_count}x; ending without wasting turns.",
            }
        if eff_count == 2:
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "Repeated auto-reply detected; backing off 24 hours for owner.",
            }
        body = "Looks like an auto-reply — when you see this, just reply YES and I will send the ready draft."
        if _normalize(body) in prior_bot_bodies:
            return {"action": "wait", "wait_seconds": 14400, "rationale": "Avoiding repeat; backing off."}
        store.save_conversation_turn(conversation_id, {"from": "bot", "body": body})
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "Detected auto-reply once; flagging cleanly for the owner.",
        }

    if merchant_id:
        store.reset_merchant_auto_reply(merchant_id)

    if any(p in norm for p in INTENT_PATTERNS):
        body = "Done — preparing the actionable draft and next steps right now. Reply CONFIRM when you want it published."
        if _normalize(body) in prior_bot_bodies:
            body = "Ready to execute now — say CONFIRM and I will finalize it immediately."
        store.save_conversation_turn(conversation_id, {"from": "bot", "body": body})
        return {
            "action": "send",
            "body": body,
            "cta": "binary_confirm_cancel",
            "rationale": "Merchant showed explicit commitment; switching directly to action mode.",
        }

    body = "Got it — let me know if you want to proceed with this update or pause for later."
    if _normalize(body) in prior_bot_bodies:
        return {"action": "wait", "wait_seconds": 3600, "rationale": "Avoiding duplicate reply; waiting."}
    store.save_conversation_turn(conversation_id, {"from": "bot", "body": body})
    return {
        "action": "send",
        "body": body,
        "cta": "open_ended",
        "rationale": "Acknowledged reply and kept next step lightweight.",
    }
