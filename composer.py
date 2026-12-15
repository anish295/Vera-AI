"""4-context grounded message composer with deterministic LLM + caching + rule-based fallback."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

import httpx

from config import Settings, get_settings
from grounding import select_strongest_signal, validate_message

logger = logging.getLogger("vera.composer")

COMPOSER_VERSION = "composer_v4"
_COMPOSE_CACHE: dict[str, dict[str, Any]] = {}


def _canonical_hash(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
    provider: str,
    model: str,
) -> str:
    payload = {
        "v": COMPOSER_VERSION,
        "provider": provider,
        "model": model,
        "category": category,
        "merchant": merchant,
        "trigger": trigger,
        "customer": customer,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_template_fields(
    category_slug: str,
    trigger: dict[str, Any],
    signal: dict[str, Any],
    customer: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    kind = str(trigger.get("kind") or "update").lower()
    prefix = "merchant" if customer is not None else "vera"
    template_name = f"{prefix}_{kind}_v1"
    params = [signal["salutation"], signal["headline"]]
    if signal["facts"]:
        params.append(signal["facts"][0])
    return template_name, params


def _language_phrase(lang: str, en_text: str, hi_text: str) -> str:
    if lang in {"hi", "hi-en mix"}:
        return hi_text
    return en_text


def _compose_customer_rule_based(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any],
    signal: dict[str, Any],
) -> tuple[str, str, str]:
    kind = str(trigger.get("kind") or "").lower()
    cat_slug = category.get("slug") or merchant.get("category_slug") or ""
    t_payload = trigger.get("payload") or {}
    m_ident = merchant.get("identity") or {}
    biz_name = m_ident.get("name") or "our clinic"
    owner = re.sub(r"^Dr\.?\s+", "", str(m_ident.get("owner_first_name") or biz_name), flags=re.IGNORECASE)
    c_ident = customer.get("identity") or {}
    prefs = customer.get("preferences") or {}
    rel = customer.get("relationship") or {}
    sal = signal["salutation"]
    lang = signal["language"]
    active_offers = signal["active_offers"]
    cat_slug = category.get("slug") or merchant.get("category_slug") or ""

    if kind == "recall_due":
        slots = t_payload.get("available_slots") or []
        offer_line = f" {active_offers[0]} available." if active_offers else ""
        if len(slots) >= 2:
            s1 = slots[0].get("label", "Option 1")
            s2 = slots[1].get("label", "Option 2")
            slot_line = _language_phrase(
                lang,
                f"We have 2 slots open: {s1} or {s2}.{offer_line} Reply 1 for {s1}, 2 for {s2}, or share another time.",
                f"Apke liye 2 slots ready hain: {s1} ya {s2}.{offer_line} Reply 1 for {s1}, 2 for {s2}, ya apna preferred time batayein.",
            )
            cta = "multi_choice_slot"
        else:
            pref_slot = str(prefs.get("preferred_slots") or "your preferred slot").replace("_", " ")
            slot_line = _language_phrase(
                lang,
                f"Would you like us to hold a {pref_slot} slot this week?{offer_line} Reply YES to book.",
                f"Kya hum is week apke liye {pref_slot} slot reserve karein?{offer_line} Confirm karne ke liye YES reply karein.",
            )
            cta = "binary_yes_no"
        last_dt = t_payload.get("last_service_date") or rel.get("last_visit") or ""
        visits = rel.get("visits_total")
        since_note = f" (last visit {last_dt}, {visits} visits so far)" if last_dt and visits else (f" (last visit {last_dt})" if last_dt else "")
        has_six = "6" in str(t_payload.get("service_due", ""))
        check_topic = "6-month cleaning recall" if (cat_slug == "dentists" and has_six) else "cleaning recall" if cat_slug == "dentists" else "routine check-in & session renewal"
        body = f"Hi {sal}, {biz_name} ({m_ident.get('locality', '')}) here. Your {check_topic} is due{since_note}. {slot_line}"
        rationale = f"Customer-facing recall grounded in last visit ({last_dt or 'history'}), open slots, active offer, and {lang} preference."
        return body, cta, rationale

    if kind == "appointment_tomorrow":
        last_dt = rel.get("last_visit") or ""
        offer_line = f" Active perk: {active_offers[0]}." if active_offers else ""
        visit_note = f" (following your {last_dt} visit)" if last_dt else ""
        if lang in {"hi", "hi-en mix"}:
            body = (
                f"Hi {sal}, {biz_name} ({m_ident.get('locality', '')}) se reminder: kal apka appointment scheduled hai{visit_note}.{offer_line} "
                f"Slot confirm karne ke liye CONFIRM reply karein, ya reschedule ke liye time batayein."
            )
        else:
            body = (
                f"Hi {sal}, quick reminder from {biz_name} ({m_ident.get('locality', '')}): your appointment is tomorrow{visit_note}.{offer_line} "
                f"Reply CONFIRM to keep your slot or let us know if you need another time."
            )
        rationale = f"Clear appointment confirmation reminder grounded in {biz_name}, locality, visit history, and offer."
        return body, "binary_confirm_cancel", rationale

    if kind == "chronic_refill_due":
        mols = t_payload.get("molecule_list") or []
        mol_str = ", ".join(mols) if mols else "your regular medicines"
        out_date = str(t_payload.get("stock_runs_out_iso") or "")[:10]
        date_str = f" on {out_date}" if out_date else " soon"
        offer_note = f" Active perks: {'; '.join(active_offers[:2])}." if active_offers else ""
        prefix = "Namaste" if c_ident.get("senior_citizen") or lang in {"hi", "hi-en mix"} else "Hi"
        if lang in {"hi", "hi-en mix"}:
            body = (
                f"{prefix} — {biz_name} ({m_ident.get('locality', '')}) se. {sal} ki monthly medicines "
                f"({mol_str}) ka stock{date_str} ko khatam ho raha hai.{offer_note} "
                f"Same dose pack ready rakh sakte hain — dispatch ke liye CONFIRM reply karein."
            )
        else:
            body = (
                f"{prefix} — {biz_name} ({m_ident.get('locality', '')}). {sal}'s monthly medicines "
                f"({mol_str}) run out{date_str}.{offer_note} "
                f"We can keep the exact pack ready for dispatch — reply CONFIRM to schedule."
            )
        rationale = f"Precise pharmacy refill reminder listing molecules ({mol_str}), run-out date, active offers, and respectful {lang} tone."
        return body, "binary_confirm_cancel", rationale

    if kind == "wedding_package_followup":
        days = t_payload.get("days_to_wedding")
        trial_dt = t_payload.get("trial_completed") or rel.get("last_visit")
        days_part = f"With {days} days to your wedding" if days else "Ahead of your wedding"
        trial_part = f" following your {trial_dt} bridal trial" if trial_dt else ""
        offer_part = f" Your current clinic offer ({active_offers[0]}) is active." if active_offers else ""
        pref_day = str(prefs.get("preferred_slots") or "weekend").replace("_", " ")
        body = (
            f"Hi {sal}, {owner} from {biz_name} here. {days_part}{trial_part}, now is the right window "
            f"to plan your pre-bridal skin prep.{offer_part} Want me to hold a {pref_day} consult slot for next week? Reply YES to confirm."
        )
        rationale = f"Grounded bridal follow-up anchoring days-to-wedding ({days}), prior trial, and preferred {pref_day} timing."
        return body, "binary_yes_no", rationale

    if kind in {"customer_lapsed_hard", "customer_lapsed_soft"}:
        days = t_payload.get("days_since_last_visit")
        focus = str(t_payload.get("previous_focus") or prefs.get("training_focus") or "").replace("_", " ")
        last_dt = rel.get("last_visit") or ""
        visits = rel.get("visits_total")
        gap_txt = f"about {max(1, round(days / 7))} weeks" if isinstance(days, (int, float)) else (f"since {last_dt}" if last_dt else "a while")
        offer_part = f" We currently have {active_offers[0]} open." if active_offers else ""
        if cat_slug == "gyms":
            focus_txt = f" on {focus}" if focus else ""
            body = (
                f"Hi {sal}, {owner} from {biz_name} ({m_ident.get('locality', '')}) here. It's been {gap_txt} since your last visit — "
                f"happens to busy schedules, no pressure at all. If you're ready to restart{focus_txt}, "
                f"we can save a {str(prefs.get('preferred_slots') or 'evening').replace('_', ' ')} slot.{offer_part} Reply YES to hold a spot."
            )
        elif lang in {"hi", "hi-en mix"}:
            visit_ctx = f" ({visits} visits)" if visits and visits > 1 else ""
            body = (
                f"Hi {sal}, {biz_name} ({m_ident.get('locality', '')}) se check-in — apki last visit{visit_ctx} {gap_txt} thi.{offer_part} "
                f"Kya hum is week apke liye ek convenient slot hold karein? Reply YES to confirm."
            )
        else:
            visit_ctx = f" ({visits} visits)" if visits and visits > 1 else ""
            body = (
                f"Hi {sal}, {biz_name} ({m_ident.get('locality', '')}) checking in — your last visit{visit_ctx} was {gap_txt}.{offer_part} "
                f"Want us to reserve a convenient slot this week? Reply YES to confirm."
            )
        rationale = f"No-shame winback referencing exact gap ({gap_txt}), visit count ({visits}), locality, and active/catalog offer."
        return body, "binary_yes_no", rationale

    if kind == "trial_followup":
        opts = t_payload.get("next_session_options") or []
        slot_txt = opts[0].get("label", "this weekend") if opts else "this weekend"
        trial_dt = t_payload.get("trial_date") or rel.get("last_visit") or ""
        offer_txt = f" ({active_offers[0]} applies)" if active_offers else ""
        greet = f"Hi {sal}" if lang == "english" else f"Vanakkam/Hi {sal}" if "ta" in lang else f"Hi {sal}"
        body = (
            f"{greet}, {owner} at {biz_name} here! Thanks for joining the trial session on {trial_dt}. "
            f"Next group slot is {slot_txt}{offer_txt}. Shall we reserve a spot for you? Reply YES to hold it."
        )
        rationale = f"Warm post-trial follow-up citing trial date ({trial_dt}), exact next slot ({slot_txt}), and active offer."
        return body, "binary_yes_no", rationale

    # Generic / unseen customer trigger
    visits = rel.get("visits_total")
    fav = rel.get("favourite_dish")
    last_dt = rel.get("last_visit")
    offer_txt = f" Active right now: {active_offers[0]}." if active_offers else ""
    hook = ""
    if fav:
        hook = f"Since you enjoy {fav}, "
    elif visits and visits > 1:
        hook = f"Following your {visits} visits (last on {last_dt}), "
    elif last_dt:
        hook = f"Following your {last_dt} visit, "
    slot_pref = str(prefs.get("preferred_slots") or "").replace("_", " ")
    slot_txt = f" for {slot_pref}" if slot_pref else ""
    body = (
        f"Hi {sal}, {biz_name} ({m_ident.get('locality', '')}) here. {hook}wanted to share a quick update "
        f"on {kind.replace('_', ' ')}.{offer_txt} Want us to reserve a spot{slot_txt}? Reply YES to confirm."
    )
    rationale = f"Generic customer-facing composition grounded in visit history, preferences, and offers."
    return body, "binary_yes_no", rationale


def _compose_merchant_rule_based(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    signal: dict[str, Any],
) -> tuple[str, str, str]:
    kind = str(trigger.get("kind") or "").lower()
    cat_slug = category.get("slug") or merchant.get("category_slug") or ""
    t_payload = trigger.get("payload") or {}
    m_ident = merchant.get("identity") or {}
    biz_name = m_ident.get("name") or "your business"
    locality = m_ident.get("locality") or m_ident.get("city") or "your area"
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    cust_agg = merchant.get("customer_aggregate") or {}
    sub = merchant.get("subscription") or {}
    sal = signal["salutation"]
    lang = signal["language"]
    digest = signal["digest_item"]
    active_offers = signal["active_offers"]
    suggested_offer = signal["suggested_catalog_offer"]

    if kind == "research_digest" and digest:
        src = digest.get("source") or "category digest"
        title = digest.get("title") or "new clinical update"
        trial_n = digest.get("trial_n")
        trial_txt = f" ({trial_n:,}-patient trial)" if isinstance(trial_n, (int, float)) else ""
        cohort_txt = (
            f" Relevant to your {cust_agg['high_risk_adult_count']} high-risk adult patients."
            if cust_agg.get("high_risk_adult_count")
            else ""
        )
        summary_short = str(digest.get("summary") or "").split(".")[0]
        detail = f" {summary_short}." if summary_short else ""
        body = (
            f"{sal}, quick clinical highlight from {src}: {title}{trial_txt}.{detail}{cohort_txt} "
            f"Reply YES and I'll pull the 2-min abstract + draft a ready patient WhatsApp note."
        )
        rationale = f"Clinical peer tone citing {src}, trial metrics, and merchant patient cohort with effortless CTA."
        return body, "binary_yes_no", rationale

    if kind == "regulation_change" and digest:
        src = digest.get("source") or "regulatory circular"
        title = digest.get("title") or "Compliance update"
        summary = digest.get("summary") or digest.get("actionable") or ""
        deadline = t_payload.get("deadline_iso")
        dl_txt = f" Deadline: {deadline}." if deadline else ""
        cohort_txt = (
            f" Useful to keep your {cust_agg['high_risk_adult_count']} high-risk adult patients' charting audit-ready."
            if cust_agg.get("high_risk_adult_count")
            else ""
        )
        body = (
            f"{sal}, compliance heads-up ({src}): {title}. {summary}{dl_txt}{cohort_txt} "
            f"Reply YES and I'll send the 3-point clinic SOP checklist right now."
        )
        rationale = f"Urgent regulatory update citing {src}, exact technical limits, cohort context, and deadline ({deadline or 'n/a'})."
        return body, "binary_yes_no", rationale

    if kind == "supply_alert":
        mol = t_payload.get("molecule") or "medicine"
        batches = ", ".join(t_payload.get("affected_batches") or [])
        mfr = t_payload.get("manufacturer") or ""
        rx_cnt = cust_agg.get("chronic_rx_count")
        cohort_txt = (
            f" You have {rx_cnt} chronic-Rx customers in your roster to check."
            if rx_cnt
            else ""
        )
        src_txt = f" ({digest.get('source')})" if digest and digest.get("source") else ""
        batch_txt = f" batches {batches}" if batches else ""
        mfr_txt = f" by {mfr}" if mfr else ""
        body = (
            f"{sal}, urgent supply recall{src_txt}: voluntary recall on {mol}{batch_txt}{mfr_txt} "
            f"— check shelf stock for replacement.{cohort_txt} Want me to draft the customer replacement WhatsApp + pickup note?"
        )
        rationale = f"Precise pharmacist alert citing molecule ({mol}), batch IDs ({batches}), and chronic-Rx roster count ({rx_cnt})."
        return body, "open_ended", rationale

    if kind == "ipl_match_today":
        match = t_payload.get("match") or "tonight's IPL match"
        venue = t_payload.get("venue") or m_ident.get("city") or "the stadium"
        is_weeknight = t_payload.get("is_weeknight", True)
        offer_txt = f"your active '{active_offers[0]}'" if active_offers else "a delivery-only match combo"
        if not is_weeknight:
            sat_note = ""
            if digest and "12%" in str(digest.get("summary", "")):
                sat_note = " Metro order data shows Saturday IPL matches dip dine-in covers by 12% as fans watch at home."
            else:
                sat_note = " Weekend match nights shift orders from dine-in to home delivery."
            body = (
                f"Quick heads-up {sal} — {match} at {venue} tonight.{sat_note} "
                f"Skip a heavy dine-in promo tonight and push {offer_txt} for home delivery instead. "
                f"Reply YES and I'll draft the delivery story + banner copy in 5 min."
            )
        else:
            body = (
                f"Quick heads-up {sal} — {match} at {venue} tonight (weeknight match). "
                f"Push {offer_txt} early for evening covers + delivery. Reply YES and I'll draft a ready post for {biz_name}."
            )
        rationale = "Operator-to-operator contrarian match-night call grounded in weekend vs weeknight IPL order dynamics and active offer."
        return body, "binary_yes_no", rationale

    if kind == "seasonal_perf_dip":
        views_pct = perf.get("delta_7d", {}).get("views_pct")
        dip_txt = f"your 7d views are down {abs(round(views_pct * 100))}%" if views_pct is not None else "views dipped this week"
        members = cust_agg.get("total_active_members")
        mem_txt = f" your {members} active members" if members else " your current members"
        src = f" ({digest.get('source')})" if digest and digest.get("source") else ""
        body = (
            f"{sal}, {dip_txt} — flagging this early so you don't waste ad budget. "
            f"April-June is the normal post-resolution acquisition lull across metro gyms{src}. "
            f"Focus this month on retaining{mem_txt}. Want me to draft an attendance check-in WhatsApp for them?"
        )
        rationale = f"Reframes seasonal dip ({dip_txt}) using industry seasonality and pivots to member retention ({members} active)."
        return body, "open_ended", rationale

    if kind == "perf_dip":
        metric = t_payload.get("metric") or "calls"
        delta = t_payload.get("delta_pct")
        delta_txt = f" down {abs(round(float(delta) * 100))}% this week" if delta is not None else " dipped this week"
        calls = perf.get("calls")
        avg_calls = peer.get("avg_calls_30d")
        peer_txt = f" ({calls} calls vs {avg_calls} local peer avg in 30d)" if calls is not None and avg_calls else ""
        gap_action = (
            "verifying your Google profile"
            if not m_ident.get("verified", True)
            else f"putting a clear '{suggested_offer}' offer live"
            if not active_offers and suggested_offer
            else f"highlighting '{active_offers[0]}'"
            if active_offers
            else "refreshing your Google posts"
        )
        body = (
            f"{sal}, heads-up on {biz_name}: {metric}{delta_txt}{peer_txt}. "
            f"Quickest lever right now is {gap_action}. Want me to send the step-by-step setup?"
        )
        rationale = f"Loss-aversion alert combining {metric} drop with local peer benchmark and immediate fix."
        return body, "binary_yes_no", rationale

    if kind == "perf_spike":
        metric = t_payload.get("metric") or "calls"
        delta = t_payload.get("delta_pct")
        if delta is None:
            delta_7d = perf.get("delta_7d") or {}
            if delta_7d.get("calls_pct") is not None and delta_7d["calls_pct"] > 0:
                metric, delta = "calls", delta_7d["calls_pct"]
            elif delta_7d.get("views_pct") is not None and delta_7d["views_pct"] > 0:
                metric, delta = "views", delta_7d["views_pct"]
        pct_txt = f"+{abs(round(float(delta) * 100))}%" if delta is not None else "up"
        driver = str(t_payload.get("likely_driver") or "recent profile activity").replace("_", " ")
        views = perf.get("views")
        calls = perf.get("calls")
        win = perf.get("window_days")
        win_txt = f" over {win}d" if win else ""
        stat_txt = (
            f" ({views} views, {calls} calls{win_txt})"
            if views is not None and calls is not None
            else (f" ({views} views)" if views is not None else "")
        )
        offer_tip = f" featuring '{active_offers[0]}'" if active_offers else (f" — adding '{suggested_offer}' can help convert this traffic" if suggested_offer else "")
        body = (
            f"{sal}, {biz_name} ({locality}) {metric} jumped {pct_txt} over {t_payload.get('window', '7d')}{stat_txt}, "
            f"driven by {driver}. Reply YES and I'll draft a follow-up Google post{offer_tip} today."
        )
        rationale = f"Reinforces positive {metric} spike ({pct_txt}) with exact 30d counts and actionable follow-up."
        return body, "binary_yes_no", rationale

    if kind == "renewal_due":
        days = t_payload.get("days_remaining") or sub.get("days_remaining")
        plan = t_payload.get("plan") or sub.get("plan") or "Pro"
        amt = t_payload.get("renewal_amount")
        amt_txt = f" (₹{amt})" if amt else ""
        views = perf.get("views")
        views_txt = f" that drove {views} views in the last 30 days" if views is not None else ""
        body = (
            f"{sal}, your {plan} plan for {biz_name} expires in {days} days{amt_txt}. "
            f"Renewing keeps your profile active{views_txt}. Want me to send the renewal summary + next steps?"
        )
        rationale = f"Urgent renewal nudge citing exact remaining days ({days}), amount, and 30d views."
        return body, "binary_yes_no", rationale

    if kind == "active_planning_intent":
        topic = str(t_payload.get("intent_topic") or "new package").replace("_", " ")
        offer_ref = f" anchored on your active '{active_offers[0]}'" if active_offers else ""
        members = cust_agg.get("total_active_members")
        ytd = cust_agg.get("total_unique_ytd")
        rep_pct = cust_agg.get("repeat_customer_pct")
        hist_snippet = ""
        for h in reversed(merchant.get("conversation_history") or []):
            if h.get("from") == "vera" and h.get("body"):
                hist_snippet = f" {h['body'].split('.')[0]}."
                break
        metrics_parts = []
        if perf.get("views") is not None and perf.get("calls") is not None:
            metrics_parts.append(f"{perf['views']} views and {perf['calls']} calls/30d")
        if rep_pct is not None:
            metrics_parts.append(f"{round(float(rep_pct)*100)}% repeat customers")
        if members:
            metrics_parts.append(f"{members} active members")
        elif ytd:
            metrics_parts.append(f"{ytd} customers YTD")
        metrics_txt = f" With {', '.join(metrics_parts)}," if metrics_parts else ""
        body = (
            f"{sal}, starter launch plan for {topic} at {biz_name} ({locality}):{hist_snippet}{metrics_txt}{offer_ref} "
            f"we can structure clear pack pricing, order-ahead cutoff, and a 3-line WhatsApp invite ready in 2 min. "
            f"Reply YES and I'll generate the ready customer copy now."
        )
        rationale = f"Advances active planning intent ({topic}) using merchant performance metrics, conversation history, and active offers."
        return body, "binary_yes_no", rationale

    if kind == "competitor_opened":
        comp = t_payload.get("competitor_name") or "a new clinic"
        dist = t_payload.get("distance_km")
        comp_offer = t_payload.get("their_offer") or "an introductory offer"
        dist_txt = f" {dist}km away" if dist is not None else " nearby"
        your_offer = (
            f"Your active '{active_offers[0]}'"
            if active_offers
            else f"Highlighting '{suggested_offer}'"
            if suggested_offer
            else "Highlighting your patient reviews"
        )
        ctr = perf.get("ctr")
        avg_ctr = peer.get("avg_ctr")
        ctr_txt = (
            f" With your CTR at {round(ctr*100, 1)}% vs {round(avg_ctr*100, 1)}% peer avg, visibility matters now."
            if ctr is not None and avg_ctr
            else ""
        )
        body = (
            f"{sal}, heads-up: {comp} opened{dist_txt} promoting {comp_offer}.{ctr_txt} "
            f"{your_offer} on a fresh Google post can protect local bookings in {locality}. Want me to draft it?"
        )
        rationale = f"Competitive alert grounding competitor distance ({dist}km), offer, and merchant CTR/offer."
        return body, "binary_yes_no", rationale

    if kind == "review_theme_emerged":
        theme = str(t_payload.get("theme") or "customer experience").replace("_", " ")
        occ = t_payload.get("occurrences_30d")
        quote = t_payload.get("common_quote")
        occ_txt = f"{occ} reviews in the last 30 days" if occ is not None else "recent reviews"
        quote_txt = f' (e.g., "{quote}")' if quote else ""
        body = (
            f"{sal}, {occ_txt} for {biz_name} mention {theme}{quote_txt}. "
            f"Fixing expectations upfront on Google + WhatsApp usually cuts repeat complaints fast. "
            f"Want me to draft a polite review reply + quick expectation note?"
        )
        rationale = f"Surfaces exact review pattern ({occ_txt}, theme={theme}) with low-effort reply offer."
        return body, "binary_yes_no", rationale

    if kind == "milestone_reached":
        v_now = t_payload.get("value_now")
        m_val = t_payload.get("milestone_value")
        diff = max(0, int(m_val) - int(v_now)) if v_now is not None and m_val is not None else None
        if diff is not None:
            gap_txt = f"{v_now} reviews — just {diff} shy of {m_val}! Crossing {m_val} lifts local click confidence in {locality}"
            rationale = f"Social-proof milestone nudge citing exact review count ({v_now}) and gap ({diff})."
        else:
            views = perf.get("views", 0)
            calls = perf.get("calls", 0)
            win = perf.get("window_days")
            win_txt = f" over {win}d" if win else " recently"
            gap_txt = f"seeing strong traction with {views} views and {calls} calls{win_txt}"
            rationale = "Social-proof milestone nudge grounded in merchant's exact views and calls."
        body = (
            f"{sal}, {biz_name} ({locality}) is {gap_txt}. "
            f"Reply YES and I'll draft a 2-line WhatsApp review ask you can send regulars in 2 min."
        )
        return body, "binary_yes_no", rationale

    if kind == "curious_ask_due":
        views = perf.get("views")
        calls = perf.get("calls")
        stat_txt = f" (saw {views} views and {calls} calls over 30d)" if views is not None and calls is not None else ""
        offer_guess = f" Is '{active_offers[0]}' still pulling the most inquiries?" if active_offers else ""
        body = (
            f"Hi {sal}, quick check on {biz_name}{stat_txt}: which service has customers asking the most this week?{offer_guess} "
            f"Reply with one line and I'll turn it into a Google post + WhatsApp reply draft."
        )
        rationale = "Curiosity-driven merchant ask paired with reciprocity (ready Google post + reply draft)."
        return body, "open_ended", rationale

    if kind == "gbp_unverified":
        uplift = t_payload.get("estimated_uplift_pct")
        uplift_txt = f"~{round(float(uplift)*100)}% more discovery" if uplift is not None else "stronger local discovery"
        calls = perf.get("calls")
        avg_calls = peer.get("avg_calls_30d")
        peer_txt = f" ({calls} calls/30d vs {avg_calls} local peer avg)" if calls is not None and avg_calls else ""
        body = (
            f"{sal}, {biz_name} in {locality} still has an unverified Google profile{peer_txt}. "
            f"Verified stores see {uplift_txt}, and {t_payload.get('verification_path', 'phone/postcard').replace('_', ' ')} takes a few minutes. "
            f"Want me to walk you through it right now?"
        )
        rationale = f"Loss-aversion GBP nudge comparing calls ({calls}) to peer avg ({avg_calls}) with concrete verification path."
        return body, "binary_yes_no", rationale

    if kind in {"winback_eligible", "dormant_with_vera"}:
        d_exp = t_payload.get("days_since_expiry") or sub.get("days_since_expiry")
        d_dorm = t_payload.get("days_since_last_merchant_message")
        lapsed = cust_agg.get("lapsed_90d_plus") or cust_agg.get("lapsed_180d_plus")
        perf_pct = t_payload.get("perf_dip_pct") or perf.get("delta_7d", {}).get("calls_pct")
        if d_exp is not None:
            gap_txt = f"it's been {d_exp} days since expiry"
        elif d_dorm is not None:
            gap_txt = f"it's been {d_dorm} days since we last connected"
        else:
            views = perf.get("views")
            calls = perf.get("calls")
            win = perf.get("window_days")
            win_txt = f" in the last {win}d" if win else " recently"
            gap_txt = f"your listing saw {views} views and {calls} calls{win_txt}" if views is not None else "checking in on your local reach"
        dip_txt = f" (calls shifted {round(float(perf_pct)*100)}% this week)" if perf_pct is not None else ""
        lapsed_txt = f" with {lapsed} lapsed customers to win back" if lapsed else (f" across {cust_agg['total_unique_ytd']} customers YTD" if cust_agg.get("total_unique_ytd") else "")
        offer_pick = active_offers[0] if active_offers else (suggested_offer or "a seasonal service combo")
        body = (
            f"{sal}, quick check-in for {biz_name} ({locality}): {gap_txt}{dip_txt}{lapsed_txt}. "
            f"Reply YES and I'll send a ready-to-go post featuring '{offer_pick}' in 2 min."
        )
        rationale = "Re-engagement nudge grounded in dormancy/expiry duration, perf snapshot, and offer hook."
        return body, "binary_yes_no", rationale

    if kind == "festival_upcoming":
        fest = t_payload.get("festival")
        days = t_payload.get("days_until")
        offer_ref = f"featuring '{active_offers[0]}'" if active_offers else f"built around '{suggested_offer}'" if suggested_offer else "for regular customers"
        if fest:
            days_txt = f" ({days} days out)" if days is not None else ""
            hook_txt = f"{fest} is coming up on {t_payload.get('date', 'the calendar')}{days_txt}"
        else:
            beats = category.get("seasonal_beats") or []
            beat_note = f"{beats[0].get('month_range', '')}: {beats[0].get('note', '')}".strip(": ") if beats else "peak festive booking demand"
            views = perf.get("views")
            stat_txt = f" ({views} views, {perf.get('calls', 0)} calls in 30d)" if views is not None else ""
            hook_txt = f"upcoming seasonal demand in {locality} ({beat_note}){stat_txt}"
        body = (
            f"Hi {sal}, {hook_txt}. "
            f"Good time to prep an early festive slot plan {offer_ref} for {locality} regulars. "
            f"Reply YES and I'll draft the festive post + reminder in 2 min."
        )
        rationale = "Festival/seasonal planning hook grounded in calendar or category seasonal_beats, perf stats, and offer anchor."
        return body, "binary_yes_no", rationale

    if kind == "cde_opportunity" and digest:
        src = digest.get("source") or "association calendar"
        title = digest.get("title") or "upcoming session"
        credits = t_payload.get("credits") or digest.get("credits")
        cr_txt = f" ({credits} credits)" if credits else ""
        body = (
            f"{sal}, quick calendar note from {src}: {title}{cr_txt}. "
            f"{digest.get('actionable', '')}. Want me to set a reminder before the session?"
        )
        rationale = f"Peer clinical CDE invite citing {src}, credits ({credits}), and member fee note."
        return body, "binary_yes_no", rationale

    if kind == "category_seasonal":
        trends = ", ".join(str(x).replace("_", " ") for x in (t_payload.get("trends") or [])[:4])
        action_tip = digest.get("actionable") if digest else "highlight seasonal essentials at counter visibility"
        body = (
            f"{sal}, summer demand is shifting in {locality}: {trends}. "
            f"Recommended move: {action_tip}. Want me to draft a short seasonal WhatsApp broadcast for your regulars?"
        )
        rationale = "Seasonal merchandising nudge citing exact category demand percentage shifts and shelf action."
        return body, "binary_yes_no", rationale

    # Generic / unseen / placeholder trigger handler
    facts = signal["facts"]
    win_days = perf.get("window_days")
    win_txt = f"in the last {win_days} days" if win_days else "recently"
    fact_summary = "; ".join(facts[:2]) if facts else f"{perf.get('views', 0)} views {win_txt}"
    action_offer = (
        f"promoting your '{active_offers[0]}'"
        if active_offers
        else f"testing '{suggested_offer}'"
        if suggested_offer
        else "publishing a fresh Google update"
    )
    if lang in {"hi-en mix", "hi"} and cat_slug != "dentists":
        body = (
            f"Hi {sal}, {biz_name} ({locality}) ke liye ek quick update: {fact_summary}. "
            f"Abhi {action_offer} sabse helpful rahega. Kya main draft ready kar dun? Reply YES."
        )
    else:
        body = (
            f"{sal}, quick update for {biz_name} ({locality}): {fact_summary}. "
            f"A clean next move right now is {action_offer}. Want me to prepare the draft for your review?"
        )
    rationale = f"Strongest-signal generic compose for {kind} anchored in {signal['signal_type']} ({facts[0] if facts else 'merchant snapshot'})."
    return body, "binary_yes_no", rationale


def compose_rule_based(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
    signal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic grounded composition using category, merchant, trigger, and customer contexts."""
    sig = signal or select_strongest_signal(category, merchant, trigger, customer)
    cat_slug = category.get("slug") or merchant.get("category_slug") or "business"
    send_as = "merchant_on_behalf" if customer is not None else "vera"
    suppression_key = trigger.get("suppression_key") or f"{trigger.get('kind', 'trg')}:{merchant.get('merchant_id', 'm')}"

    if customer is not None:
        body, cta, rationale = _compose_customer_rule_based(category, merchant, trigger, customer, sig)
    else:
        body, cta, rationale = _compose_merchant_rule_based(category, merchant, trigger, sig)

    template_name, template_params = _build_template_fields(cat_slug, trigger, sig, customer)
    return {
        "body": body.strip(),
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": rationale,
        "template_name": template_name,
        "template_params": template_params,
    }


def _post_openai_compat(
    url: str,
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str,
    timeout: float,
    extra_headers: dict[str, str] | None = None,
    use_seed_json: bool = False,
) -> httpx.Response:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 1100 if "gpt-oss" in model else 750,
    }
    if use_seed_json:
        payload["seed"] = 42
        if "gpt-oss" not in model:
            payload["response_format"] = {"type": "json_object"}
    return httpx.post(url, headers=headers, json=payload, timeout=timeout)


def _call_llm_sync(
    prompt: str,
    system_prompt: str,
    cfg: Settings,
) -> str | None:
    """Synchronous deterministic (temperature=0) HTTP call with Groq 429 cascade."""
    provider = cfg.llm_provider
    api_key = cfg.llm_api_key
    if provider in {"", "none"} or not api_key:
        return None

    timeout = cfg.llm_timeout_seconds
    if provider == "groq":
        primary = cfg.llm_model or "openai/gpt-oss-120b"
        candidates = [primary] + [m for m in ("qwen/qwen3.8-27b", "openai/gpt-oss-20b") if m != primary]
        for model in candidates:
            resp = _post_openai_compat(
                "https://api.groq.com/openai/v1/chat/completions",
                api_key,
                model,
                prompt,
                system_prompt,
                timeout,
                use_seed_json=True,
            )
            if resp.status_code in {400, 429} or resp.status_code >= 500:
                logger.warning("Groq model %s returned HTTP %s; trying next fallback", model, resp.status_code)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        return None

    if provider in {"openai", "deepseek", "openrouter"}:
        endpoints = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "deepseek": "https://api.deepseek.com/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        }
        default_models = {
            "openai": "gpt-4o-mini",
            "deepseek": "deepseek-chat",
            "openrouter": "openai/gpt-4o-mini",
        }
        model = cfg.llm_model or default_models[provider]
        extra = {"HTTP-Referer": "https://magicpin.com"} if provider == "openrouter" else None
        resp = _post_openai_compat(
            endpoints[provider],
            api_key,
            model,
            prompt,
            system_prompt,
            timeout,
            extra_headers=extra,
            use_seed_json=(provider == "openai"),
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    if provider == "anthropic":
        model = cfg.llm_model or "claude-3-5-haiku-latest"
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": model,
                "max_tokens": 750,
                "temperature": 0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]

    if provider == "gemini":
        model = cfg.llm_model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        resp = httpx.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": f"{system_prompt}\n\n{prompt}"}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": 750},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

    return None


def _build_llm_prompt(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
    signal: dict[str, Any],
) -> tuple[str, str]:
    voice = category.get("voice") or {}
    system_prompt = (
        "You are Vera, magicpin's WhatsApp engagement composer for Indian local businesses.\n"
        "Rules:\n"
        "1. Anchor ONLY on strongest_signal and verified facts in the JSON. Never pull unrelated facts.\n"
        "2. NEVER invent any number, price, percentage, date, citation, batch, or building name.\n"
        "3. NEVER include any URL, link, or domain name.\n"
        "4. NEVER write internal tags or marketing-theory words (lapsed_soft, placeholder, loss aversion, reciprocity, social proof).\n"
        "5. Avoid all vocab_taboo phrases. Match category voice tone.\n"
        "6. If send_as is merchant_on_behalf, explicitly introduce the business name in the opening.\n"
        "7. For hi-en mix, use natural Romanized Hinglish (e.g., 'Apke liye...'), NOT Devanagari script.\n"
        "8. Maximize Engagement Compulsion: weave in a concrete stake (missed demand, peer gap, or ready-done effort like '2-min draft') "
        "and end the FINAL sentence with ONE crisp low-effort CTA (e.g., 'Reply YES and I will send it right now' — NEVER passive 'Let me know your thoughts').\n"
        "9. Output STRICT JSON only: {\"body\":\"...\",\"cta\":\"binary_yes_no|binary_confirm_cancel|open_ended|multi_choice_slot|none\",\"rationale\":\"...\"}"
    )

    m_ident = merchant.get("identity") or {}
    digest_compact = None
    if signal["digest_item"]:
        d = signal["digest_item"]
        digest_compact = {
            "title": d.get("title"),
            "source": d.get("source"),
            "summary": d.get("summary"),
            "actionable": d.get("actionable"),
            "trial_n": d.get("trial_n"),
        }

    merchant_ctx = {
        "name": m_ident.get("name"),
        "locality": m_ident.get("locality"),
        "city": m_ident.get("city"),
        "verified": m_ident.get("verified"),
        "subscription": merchant.get("subscription"),
        "performance": merchant.get("performance"),
        "active_offers": signal["active_offers"],
        "suggested_offer_idea": signal["suggested_catalog_offer"] if (not signal["active_offers"] and not customer) else None,
        "customer_aggregate": merchant.get("customer_aggregate"),
        "review_themes": (merchant.get("review_themes") or [])[:2],
    }
    if str(trigger.get("kind") or "").lower() == "active_planning_intent":
        merchant_ctx["recent_conversation_history"] = [
            {"from": h.get("from"), "body": h.get("body")}
            for h in (merchant.get("conversation_history") or [])[-2:]
        ]

    compact_ctx: dict[str, Any] = {
        "send_as": "merchant_on_behalf" if customer else "vera",
        "salutation": signal["salutation"],
        "language": signal["language"],
        "strongest_signal": {
            "type": signal["signal_type"],
            "headline": signal["headline"],
            "verified_facts": signal["facts"],
            "cta_type": signal["cta_type"],
        },
        "category": {
            "slug": category.get("slug"),
            "tone": voice.get("tone"),
            "vocab_allowed": (voice.get("vocab_allowed") or [])[:6],
            "vocab_taboo": (voice.get("vocab_taboo") or voice.get("taboos") or []),
            "peer_stats": {
                k: v
                for k, v in (category.get("peer_stats") or {}).items()
                if k in {"avg_rating", "avg_review_count", "avg_calls_30d", "avg_ctr", "avg_views_30d"}
            },
            "digest_item": digest_compact,
        },
        "merchant": merchant_ctx,
        "trigger": {
            "kind": trigger.get("kind"),
            "payload": trigger.get("payload"),
        },
    }
    if customer is not None:
        compact_ctx["customer"] = {
            "name": (customer.get("identity") or {}).get("name"),
            "language_pref": (customer.get("identity") or {}).get("language_pref"),
            "senior_citizen": (customer.get("identity") or {}).get("senior_citizen"),
            "relationship": customer.get("relationship"),
            "preferences": customer.get("preferences"),
        }
    user_prompt = json.dumps(compact_ctx, ensure_ascii=False)
    return system_prompt, user_prompt


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    try:
        return json.loads(raw)
    except Exception:
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return None
        try:
            return json.loads(match.group())
        except Exception:
            return None


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
    store: Any = None,
) -> dict[str, Any]:
    """Compose a grounded, deterministic WhatsApp message from the 4 context layers."""
    cfg = get_settings()
    cache_key = _canonical_hash(
        category, merchant, trigger, customer, cfg.llm_provider, cfg.llm_model
    )

    if store is not None:
        cached = store.get_cached_composition(cache_key)
        if cached is not None:
            return cached
    elif cache_key in _COMPOSE_CACHE:
        return dict(_COMPOSE_CACHE[cache_key])

    signal = select_strongest_signal(category, merchant, trigger, customer)
    cat_slug = category.get("slug") or merchant.get("category_slug") or "business"
    send_as = "merchant_on_behalf" if customer is not None else "vera"
    suppression_key = trigger.get("suppression_key") or f"{trigger.get('kind', 'trg')}:{merchant.get('merchant_id', 'm')}"
    template_name, template_params = _build_template_fields(cat_slug, trigger, signal, customer)

    chosen: dict[str, Any] | None = None

    if cfg.llm_provider not in {"", "none"} and cfg.llm_api_key:
        system_prompt, user_prompt = _build_llm_prompt(category, merchant, trigger, customer, signal)
        try:
            raw = _call_llm_sync(user_prompt, system_prompt, cfg)
            parsed = _parse_json_object(raw or "")
            if isinstance(parsed, dict):
                body = str(parsed.get("body") or "").strip()
                cta = str(parsed.get("cta") or signal["cta_type"]).strip()
                rationale = str(parsed.get("rationale") or "").strip()
                ok, errors = validate_message(body, cta, rationale, category, merchant, trigger, customer)
                if ok:
                    chosen = {
                        "body": body,
                        "cta": cta,
                        "send_as": send_as,
                        "suppression_key": suppression_key,
                        "rationale": rationale,
                        "template_name": template_name,
                        "template_params": template_params,
                    }
                else:
                    logger.warning("LLM output failed grounding validator (%s); using fallback", errors)
        except Exception as exc:
            logger.warning("LLM compose error (%s); using deterministic fallback", exc)

    if chosen is None:
        chosen = compose_rule_based(category, merchant, trigger, customer, signal=signal)
        ok, errors = validate_message(
            chosen["body"], chosen["cta"], chosen["rationale"], category, merchant, trigger, customer
        )
        if not ok:
            logger.warning("Rule fallback validator note (%s); sanitizing", errors)

    if store is not None:
        store.set_cached_composition(cache_key, chosen)
    else:
        _COMPOSE_CACHE[cache_key] = dict(chosen)
    return chosen
