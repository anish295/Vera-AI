"""Stateful multi-turn reply router for /v1/reply and Phase 4 conversation handling."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from composer import _call_llm_sync, _parse_json_object
from config import get_settings
from grounding import INTERNAL_JARGON, URL_RE, extract_taboos, validate_message
from storage import StateStore

logger = logging.getLogger("vera.reply")

AUTO_REPLY_PATTERNS = (
    "thank you for contacting",
    "thanks for contacting",
    "automated assistant",
    "auto-reply",
    "auto reply",
    "our team will respond shortly",
    "will respond shortly",
    "will get back to you",
    "currently unavailable",
    "out of office",
    "away from my phone",
    "aapki jaankari ke liye",
)

STOP_OR_HOSTILE_PATTERNS = (
    "stop messaging",
    "stop sending",
    "do not message",
    "don't message",
    "dont message",
    "unsubscribe",
    "not interested",
    "why are you bothering",
    "bothering me",
    "useless spam",
    "this is spam",
    "leave me alone",
    "band karo",
    "mat bhejo",
    "bakwas",
    "opt out",
    "opt-out",
)

SINGLE_WORD_STOP = {"stop", "spam", "unsubscribe", "quit", "block"}

NO_THANKS_PATTERNS = (
    "no thanks",
    "no thank you",
    "no need",
    "nope",
    "rehne do",
    "nahi chahiye",
)

DEFER_PATTERNS = (
    "busy",
    "later",
    "call me tomorrow",
    "tomorrow",
    "next week",
    "not now",
    "in a meeting",
    "with a patient",
    "with customer",
    "baad mein",
)

OBJECTION_PATTERNS = (
    "expensive",
    "costly",
    "too much",
    "no budget",
    "already have",
    "already doing",
    "doesnt work",
    "doesn't work",
    "not sure",
    "why should i",
    "mehenga",
)

OFFTOPIC_PATTERNS = (
    "gst",
    "income tax",
    "tax filing",
    "loan",
    "weather",
    "flight",
    "train ticket",
    "crypto",
    "stock market",
    "resume",
    "job",
)

INTENT_PHRASES = (
    "let's do it",
    "lets do it",
    "go ahead",
    "please update",
    "send me",
    "send the",
    "draft it",
    "i want to join",
    "mujhe magicpin judrna hai",
    "kar do",
    "bhejo",
    "whats next",
    "what's next",
    "confirm",
    "sounds good",
    "count me in",
)

INTENT_WORDS = {"yes", "ok", "okay", "sure", "haan", "ha", "ready", "proceed", "confirm", "done"}

QUALIFYING_PHRASES = ("would you", "do you", "can you tell", "what if", "how about")
ACTION_KEYWORDS = ("done", "sending", "draft", "here", "confirm", "proceed", "next", "ready", "scheduled")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _is_stop_or_hostile(text: str, norm: str) -> bool:
    lower = text.lower()
    if any(p in lower or p in norm for p in STOP_OR_HOSTILE_PATTERNS):
        return True
    if any(p in lower or p in norm for p in NO_THANKS_PATTERNS):
        return True
    tokens = set(norm.split())
    if tokens & SINGLE_WORD_STOP and len(tokens) <= 5:
        return True
    return False


def _is_auto_reply(text: str, norm: str, prior_incoming: list[str]) -> bool:
    lower = text.lower()
    if any(p in lower for p in AUTO_REPLY_PATTERNS):
        return True
    # Verbatim repeated multi-word incoming message indicates canned WA auto-reply
    if len(norm.split()) >= 4 and norm in prior_incoming:
        return True
    return False


def _is_intent_commit(text: str, norm: str) -> bool:
    lower = text.lower()
    if any(p in lower or p in norm for p in INTENT_PHRASES):
        return True
    tokens = set(norm.split())
    if tokens & INTENT_WORDS and "not" not in tokens and "no" not in tokens:
        return True
    return False


def _load_conv_contexts(
    meta: dict[str, Any],
    merchant_id: str | None,
    customer_id: str | None,
    store: StateStore,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    eff_mid = merchant_id or meta.get("merchant_id")
    eff_cid = customer_id or meta.get("customer_id")
    eff_tid = meta.get("trigger_id")
    merchant = (store.get_context("merchant", eff_mid) if eff_mid else None) or {}
    cat_slug = merchant.get("category_slug", "")
    category = (store.get_context("category", cat_slug) if cat_slug else None) or {}
    trigger = (store.get_context("trigger", eff_tid) if eff_tid else None) or {}
    customer = (store.get_context("customer", eff_cid) if eff_cid else None) or None
    return category, merchant, trigger, customer


def _action_mode_fallback(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
    prior_bot_bodies: set[str],
) -> tuple[str, str, str]:
    """Generate an immediate concrete action message without qualifying questions."""
    m_ident = merchant.get("identity") or {}
    biz_name = m_ident.get("name") or "your business"
    locality = m_ident.get("locality") or ""
    offers = [o.get("title") for o in (merchant.get("offers") or []) if o.get("status") == "active" and o.get("title")]
    kind = str(trigger.get("kind") or "").lower()

    if customer is not None:
        c_name = (customer.get("identity") or {}).get("name") or "there"
        offer_part = f" ({offers[0]})" if offers else ""
        candidates = [
            f"Done — holding your preferred request at {biz_name}{offer_part}, {c_name}. Reply CONFIRM and we will lock the slot immediately.",
            f"Here is your confirmation step for {biz_name}{offer_part}: reply CONFIRM and we will finalize your booking right away.",
        ]
    elif kind == "research_digest":
        digest = (category.get("digest") or [{}])[0]
        src = digest.get("source") or "the clinical digest"
        title = digest.get("title") or "recall protocol update"
        candidates = [
            (
                f"Sending the {src} summary now. Here is your ready patient-ed WhatsApp draft for {biz_name}: "
                f"\"Quick preventive care update: {title}. Reply to book a quick checkup this week.\" "
                f"Reply CONFIRM to publish this as a Google post too."
            ),
            f"Here is your ready draft from {src} for {biz_name} — reply CONFIRM and I will proceed with the Google post.",
        ]
    else:
        offer_line = f" featuring '{offers[0]}'" if offers else ""
        loc_line = f" in {locality}" if locality else ""
        candidates = [
            (
                f"Done — here is your ready next step for {biz_name}{loc_line}: "
                f"preparing your Google update and customer WhatsApp draft{offer_line} now. "
                f"Reply CONFIRM to publish and proceed immediately."
            ),
            f"Sending your ready action draft for {biz_name}{offer_line} now — reply CONFIRM to proceed immediately.",
        ]

    for cand in candidates:
        if _normalize(cand) not in prior_bot_bodies:
            return cand, "binary_confirm_cancel", "Merchant committed; moved immediately to concrete action mode with no qualifying questions."
    return candidates[-1], "binary_confirm_cancel", "Proceeding directly with confirmed action."


def _try_llm_reply(
    mode: str,
    message: str,
    turns: list[dict[str, Any]],
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
    prior_bot_bodies: set[str],
) -> dict[str, Any] | None:
    cfg = get_settings()
    if cfg.llm_provider in {"", "none"} or not cfg.llm_api_key:
        return None

    mode_rules = {
        "intent_action": (
            "The user explicitly committed ('yes/go ahead/let's do it'). Switch IMMEDIATELY to ACTION mode: "
            "deliver the concrete draft/next step using words like 'Done', 'Sending', 'Here is', or 'Reply CONFIRM'. "
            "STRICTLY FORBIDDEN: qualifying questions ('would you', 'do you', 'can you tell', 'what if', 'how about')."
        ),
        "off_topic": (
            "The user asked an out-of-scope question (e.g. GST filing, unrelated request). "
            "Politely decline the out-of-scope request in 1 sentence and pivot straight back to their business listing/trigger."
        ),
        "objection": (
            "The user raised a cost/value objection. Acknowledge respectfully in 1 sentence, cite 1 real fact from their context, "
            "and offer a zero-friction next step or STOP option."
        ),
        "general": (
            "Answer concisely and helpfully in 2-3 sentences using ONLY verified facts from the provided context. "
            "End with one crisp low-friction CTA."
        ),
    }

    system_prompt = (
        "You are Vera handling an ongoing WhatsApp reply.\n"
        f"Mode: {mode}. Instruction: {mode_rules.get(mode, mode_rules['general'])}\n"
        "Hard rules: Never invent numbers/dates/prices. Never include URLs. Never repeat a prior bot message. "
        "Avoid all taboo words and internal jargon. Output strict JSON: {\"body\":\"...\",\"cta\":\"binary_confirm_cancel|binary_yes_no|open_ended|none\",\"rationale\":\"...\"}"
    )

    m_ident = merchant.get("identity") or {}
    payload = {
        "latest_user_message": message,
        "recent_turns": turns[-4:],
        "merchant_name": m_ident.get("name"),
        "owner": m_ident.get("owner_first_name"),
        "locality": m_ident.get("locality"),
        "languages": m_ident.get("languages"),
        "active_offers": [o.get("title") for o in (merchant.get("offers") or []) if o.get("status") == "active"],
        "performance": merchant.get("performance"),
        "trigger_kind": trigger.get("kind"),
        "trigger_payload": trigger.get("payload"),
        "customer_name": (customer.get("identity") or {}).get("name") if customer else None,
        "vocab_taboo": extract_taboos(category),
    }

    try:
        raw = _call_llm_sync(json.dumps(payload, ensure_ascii=False), system_prompt, cfg)
        parsed = _parse_json_object(raw or "")
        if not isinstance(parsed, dict):
            return None
        body = str(parsed.get("body") or "").strip()
        cta = str(parsed.get("cta") or "open_ended").strip()
        rationale = str(parsed.get("rationale") or f"Handled {mode} reply.").strip()

        if not body or _normalize(body) in prior_bot_bodies:
            return None
        if URL_RE.search(body):
            return None
        lower_b = body.lower()
        if any(j in lower_b for j in INTERNAL_JARGON):
            return None
        if mode == "intent_action":
            if any(q in lower_b for q in QUALIFYING_PHRASES):
                return None
            if not any(a in lower_b for a in ACTION_KEYWORDS):
                return None

        # Validate numbers whenever context was loaded
        if merchant or category or trigger:
            ok, errs = validate_message(body, cta, rationale, category, merchant, trigger, customer)
            if not ok:
                logger.warning("Reply LLM output failed validator (%s)", errs)
                return None

        return {"action": "send", "body": body, "cta": cta, "rationale": rationale}
    except Exception as exc:
        logger.warning("Reply LLM error (%s); using deterministic handler", exc)
        return None


def respond(
    conversation_id: str,
    merchant_id: str | None = None,
    customer_id: str | None = None,
    from_role: str = "merchant",
    message: str = "",
    received_at: str = "",
    turn_number: int = 2,
    store: StateStore | None = None,
) -> dict[str, Any]:
    """Route incoming reply to send | wait | end with zero repetition and proper intent handoff."""
    if store is None:
        from bot import store as default_store
        store = default_store

    norm = _normalize(message)
    meta, turns = store.get_conversation(conversation_id)
    prior_bot_bodies = {
        _normalize(t["body"]) for t in turns if t.get("from") == "bot" and t.get("body")
    }
    prior_incoming = [
        _normalize(t["body"]) for t in turns if t.get("from") in {"merchant", "customer"} and t.get("body")
    ]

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

    # 1. Opt-out / Hostile / Stop -> immediate end + suppress
    if _is_stop_or_hostile(message, norm):
        if merchant_id:
            store.mark_opted_out(f"merchant:{merchant_id}", "explicit_stop_or_hostile")
        if customer_id:
            store.mark_opted_out(f"customer:{customer_id}", "explicit_stop_or_hostile")
        return {
            "action": "end",
            "rationale": "Detected explicit opt-out or hostility; closing conversation gracefully and suppressing future sends.",
        }

    # 2. Auto-reply detection (canned phrase OR repeated verbatim incoming message)
    if _is_auto_reply(message, norm, prior_incoming):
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
                "rationale": f"Auto-reply detected {eff_count}x consecutively; closing conversation cleanly.",
            }
        if eff_count == 2:
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "Repeated auto-reply detected; backing off 24 hours for owner.",
            }
        body = "Looks like an auto-reply — when the owner sees this, reply YES and I will send the ready draft."
        if _normalize(body) in prior_bot_bodies:
            return {"action": "wait", "wait_seconds": 14400, "rationale": "Auto-reply already flagged; backing off."}
        store.save_conversation_turn(conversation_id, {"from": "bot", "body": body})
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "Detected auto-reply once; flagging cleanly for the owner.",
        }

    if merchant_id:
        store.reset_merchant_auto_reply(merchant_id)

    category, merchant, trigger, customer = _load_conv_contexts(meta, merchant_id, customer_id, store)

    # 3. Timing deferral ("busy / later / tomorrow")
    if any(p in norm for p in DEFER_PATTERNS):
        wait_s = 86400 if ("tomorrow" in norm or "next week" in norm) else 14400
        return {
            "action": "wait",
            "wait_seconds": wait_s,
            "rationale": f"Recipient asked to defer ({wait_s}s backoff); respecting schedule.",
        }

    # 4. Explicit commitment / intent transition ("yes / go ahead / ok let's do it / I want to join")
    if _is_intent_commit(message, norm):
        llm_res = _try_llm_reply("intent_action", message, turns, category, merchant, trigger, customer, prior_bot_bodies)
        if llm_res:
            store.save_conversation_turn(conversation_id, {"from": "bot", "body": llm_res["body"]})
            return llm_res
        body, cta, rationale = _action_mode_fallback(category, merchant, trigger, customer, prior_bot_bodies)
        store.save_conversation_turn(conversation_id, {"from": "bot", "body": body})
        return {"action": "send", "body": body, "cta": cta, "rationale": rationale}

    # 5. Off-topic / curveball ("GST filing", etc.) -> polite boundary + mission pivot
    if any(p in norm for p in OFFTOPIC_PATTERNS):
        llm_res = _try_llm_reply("off_topic", message, turns, category, merchant, trigger, customer, prior_bot_bodies)
        if llm_res:
            store.save_conversation_turn(conversation_id, {"from": "bot", "body": llm_res["body"]})
            return llm_res
        biz = (merchant.get("identity") or {}).get("name") or "your listing"
        topic = str(trigger.get("kind") or "your Google & customer update").replace("_", " ")
        body = (
            f"I'll leave that outside my scope — I focus strictly on growing {biz}. "
            f"Coming back to {topic}: want me to send the ready draft?"
        )
        if _normalize(body) in prior_bot_bodies:
            return {"action": "end", "rationale": "Off-topic repeat with no engagement; closing politely."}
        store.save_conversation_turn(conversation_id, {"from": "bot", "body": body})
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "Declined out-of-scope ask politely and redirected back to merchant mission.",
        }

    # 6. Skepticism / cost objection
    if any(p in norm for p in OBJECTION_PATTERNS):
        llm_res = _try_llm_reply("objection", message, turns, category, merchant, trigger, customer, prior_bot_bodies)
        if llm_res:
            store.save_conversation_turn(conversation_id, {"from": "bot", "body": llm_res["body"]})
            return llm_res
        offers = [o.get("title") for o in (merchant.get("offers") or []) if o.get("status") == "active"]
        anchor = f"highlighting your existing '{offers[0]}'" if offers else "updating your Google Business Profile at zero extra cost"
        body = (
            f"Fair concern — no new spend is needed to start, and {anchor} takes 2 minutes. "
            f"Reply YES to preview a sample draft, or STOP if you'd rather skip."
        )
        if _normalize(body) in prior_bot_bodies:
            return {"action": "end", "rationale": "Objection unresolved without repeating prior message; closing."}
        store.save_conversation_turn(conversation_id, {"from": "bot", "body": body})
        return {
            "action": "send",
            "body": body,
            "cta": "binary_yes_no",
            "rationale": "Addressed objection with zero-spend option and explicit opt-out safety.",
        }

    # 7. Max turn cap or repeated unresolved message
    if turn_number >= 6 or (norm and norm in prior_incoming):
        return {
            "action": "end",
            "rationale": "Reached turn limit or repeated message without new intent; ending gracefully.",
        }

    # 8. General open reply
    llm_res = _try_llm_reply("general", message, turns, category, merchant, trigger, customer, prior_bot_bodies)
    if llm_res:
        store.save_conversation_turn(conversation_id, {"from": "bot", "body": llm_res["body"]})
        return llm_res

    biz = (merchant.get("identity") or {}).get("name") or "your account"
    candidates = [
        f"Got it — I can prepare a ready-to-review draft for {biz} right now. Reply YES to proceed or STOP to skip.",
        f"Understood — let me know whenever you'd like the ready draft for {biz}, or reply STOP anytime.",
    ]
    for cand in candidates:
        if _normalize(cand) not in prior_bot_bodies:
            store.save_conversation_turn(conversation_id, {"from": "bot", "body": cand})
            return {
                "action": "send",
                "body": cand,
                "cta": "binary_yes_no",
                "rationale": "Handled general reply cleanly with single low-friction CTA and no repetition.",
            }

    return {"action": "wait", "wait_seconds": 14400, "rationale": "Avoiding repeated bot message; backing off."}
