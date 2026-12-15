"""Signal selection, grounded fact extraction, and post-generation validation."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

VALID_CTAS = (
    "binary_yes_no",
    "binary_confirm_cancel",
    "open_ended",
    "multi_choice_slot",
    "none",
)

INTERNAL_JARGON = (
    "lapsed_soft",
    "lapsed_hard",
    "ctr_below_peer_median",
    "perf_dip_severe",
    "dormant_with_vera",
    "merchant_no_reply",
    "none_recorded",
    "whatsapp_via_son",
    "whatsapp_via_parent",
    "placeholder",
    "metric_or_topic",
    "high_risk_adult_cohort",
    "ipl_eligible_locality",
    "winback_eligible",
    "unverified_gbp",
    "no_active_offers",
    "loss aversion",
    "compulsion lever",
    "effort externalization",
    "social proof",
    "reciprocity",
)

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|in|org|net|io|ai|ly|co\.in|co\.uk)(?:/\S*)?)",
    re.IGNORECASE,
)

# Matches standalone numbers including properly grouped commas and decimals (never splits alphanumeric IDs like AT2024)
NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])")
DATE_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")

KIND_TO_DIGEST = {
    "research_digest": ("research",),
    "regulation_change": ("compliance",),
    "cde_opportunity": ("cde",),
    "supply_alert": ("alert", "supply"),
    "category_seasonal": ("seasonal",),
    "festival_upcoming": ("seasonal",),
    "ipl_match_today": ("seasonal",),
    "competitor_opened": ("compete", "trend"),
    "seasonal_perf_dip": ("seasonal",),
}

CUSTOMER_TRIGGER_KINDS = {
    "recall_due",
    "appointment_tomorrow",
    "chronic_refill_due",
    "customer_lapsed_soft",
    "customer_lapsed_hard",
    "wedding_package_followup",
    "trial_followup",
}

DIGEST_STOPWORDS = {
    "customer", "lapsed", "soft", "hard", "due", "today", "tomorrow",
    "reached", "eligible", "upcoming", "with", "vera", "perf", "spike",
    "category", "seasonal", "theme", "emerged", "opened", "active", "intent",
}


def format_salutation(category_slug: str, merchant: dict[str, Any], customer: dict[str, Any] | None) -> str:
    """Build clean category-appropriate salutation without double 'Dr. Dr.' prefixes."""
    if customer is not None:
        c_ident = customer.get("identity") or {}
        raw_name = str(c_ident.get("name") or "there").strip()
        if raw_name.startswith("("):
            return "there"
        # Handle "Aanya (parent: Sneha)" -> "Sneha" or "Aanya"
        parent_match = re.search(r"parent:\s*([A-Za-z. ]+)", raw_name, re.IGNORECASE)
        if parent_match:
            return parent_match.group(1).strip()
        if c_ident.get("senior_citizen") and (customer.get("preferences") or {}).get("channel") == "whatsapp_via_son":
            return raw_name
        return raw_name

    m_ident = merchant.get("identity") or {}
    owner = str(m_ident.get("owner_first_name") or m_ident.get("name") or "there").strip()
    if category_slug == "dentists":
        clean_name = re.sub(r"^Dr\.?\s+", "", owner, flags=re.IGNORECASE).strip()
        return f"Dr. {clean_name}" if clean_name else "Doctor"
    return owner


def detect_language_pref(merchant: dict[str, Any], customer: dict[str, Any] | None) -> str:
    """Resolve target language preference cleanly."""
    if customer is not None:
        pref = str((customer.get("identity") or {}).get("language_pref") or "").strip().lower()
        if pref:
            return pref
    langs = [str(x).lower() for x in (merchant.get("identity") or {}).get("languages") or []]
    if "hi" in langs and "en" in langs:
        return "hi-en mix"
    if langs == ["hi"]:
        return "hi"
    return "english"


def extract_taboos(category: dict[str, Any]) -> list[str]:
    """Read both vocab_taboo and taboos keys safely."""
    voice = category.get("voice") or {}
    raw = list(voice.get("vocab_taboo") or []) + list(voice.get("taboos") or [])
    cleaned: list[str] = []
    for item in raw:
        s = re.sub(r"\([^)]*\)", "", str(item)).strip().lower()
        if s and s not in cleaned:
            cleaned.append(s)
    return cleaned


def find_matching_digest(category: dict[str, Any], trigger: dict[str, Any]) -> dict[str, Any] | None:
    """Match trigger to explicit or newest relevant category digest item."""
    payload = trigger.get("payload") or {}
    if isinstance(payload.get("top_item"), dict):
        return payload["top_item"]

    digest = list(category.get("digest") or [])
    if not digest:
        return None

    target_id = payload.get("top_item_id") or payload.get("digest_item_id") or payload.get("alert_id")
    if target_id:
        for item in digest:
            if item.get("id") == target_id:
                return item

    kind = str(trigger.get("kind") or "").lower()
    if trigger.get("scope") == "customer" or kind in CUSTOMER_TRIGGER_KINDS:
        return None

    # Exact keyword match first (e.g. 'ipl_match_today' -> IPL digest item)
    topic = " ".join(
        str(v)
        for k, v in payload.items()
        if k not in {"placeholder", "metric_or_topic"} and isinstance(v, (str, int, float))
    ).lower()
    search_terms = {
        t for t in re.findall(r"[a-z]{3,}", f"{kind.replace('_', ' ')} {topic}")
        if t not in DIGEST_STOPWORDS
    }
    best_item = None
    best_score = 0
    for item in reversed(digest):
        text = f"{item.get('title', '')} {item.get('summary', '')} {item.get('kind', '')}".lower()
        score = sum(1 for t in search_terms if t in text)
        if score > best_score:
            best_score = score
            best_item = item
    if best_score > 0:
        return best_item

    preferred_kinds = KIND_TO_DIGEST.get(kind, ())
    if preferred_kinds:
        for item in reversed(digest):
            if str(item.get("kind") or "").lower() in preferred_kinds:
                return item
    return None


def _add_num_variants(num_set: set[str], value: float) -> None:
    """Register integer, decimal, and percentage-scaled representations of a numeric value."""
    if value < 0:
        value = abs(value)
    if float(value).is_integer():
        iv = int(round(value))
        num_set.add(str(iv))
        num_set.add(f"{iv:,}")
        num_set.add(f"{iv}.0")
    else:
        num_set.add(f"{value:g}")
        num_set.add(f"{value:.1f}".rstrip("0").rstrip("."))
        num_set.add(f"{value:.1f}")
        num_set.add(f"{value:.2f}".rstrip("0").rstrip("."))
    # Percentage expansion for fractions like 0.021 -> 2.1, 0.38 -> 38, 0.30 -> 30, 0.030 -> 3.0
    if 0 < value < 1:
        pct = round(value * 100, 2)
        if float(pct).is_integer():
            ip = int(round(pct))
            num_set.add(str(ip))
            num_set.add(f"{ip}.0")
        else:
            num_set.add(f"{pct:.1f}".rstrip("0").rstrip("."))
            num_set.add(f"{pct:.1f}")
            num_set.add(f"{pct:.2f}".rstrip("0").rstrip("."))


def extract_allowed_numbers(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
) -> set[str]:
    """Collect verifiable numbers from grounded context fields (excluding unrelated library/ID strings)."""
    allowed: set[str] = set()
    skip_keys = {
        "id",
        "merchant_id",
        "customer_id",
        "trigger_id",
        "place_id",
        "suppression_key",
        "top_item_id",
        "digest_item_id",
        "alert_id",
    }

    def _walk(obj: Any, parent_key: str = "") -> None:
        if parent_key in skip_keys or isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            _add_num_variants(allowed, float(obj))
            return
        if isinstance(obj, str):
            for m in DATE_ISO_RE.findall(obj):
                year, month, day = m
                allowed.update({year, month, str(int(month)), day, str(int(day))})
            for hh, mm in re.findall(r"T(\d{2}):(\d{2})", obj):
                ihh = int(hh)
                allowed.update({hh, str(ihh), mm, str(int(mm))})
                if ihh > 12:
                    allowed.add(str(ihh - 12))
            for tok in NUM_TOKEN_RE.findall(obj):
                clean = tok.replace(",", "")
                try:
                    _add_num_variants(allowed, float(clean))
                except ValueError:
                    pass
            return
        if isinstance(obj, list):
            for x in obj:
                _walk(x, parent_key)
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, str(k))

    matched_digest = find_matching_digest(category, trigger)
    scoped_category = {
        "offer_catalog": category.get("offer_catalog") or [],
        "peer_stats": category.get("peer_stats") or {},
        "matched_digest": matched_digest or {},
        "seasonal_beats": category.get("seasonal_beats") or [],
        "trend_signals": category.get("trend_signals") or [],
    }
    for ctx in (scoped_category, merchant, trigger, customer or {}):
        _walk(ctx)

    # Exact safe derived deltas (e.g., milestone remaining = milestone_value - value_now)
    t_payload = trigger.get("payload") or {}
    if isinstance(t_payload.get("milestone_value"), (int, float)) and isinstance(t_payload.get("value_now"), (int, float)):
        diff = t_payload["milestone_value"] - t_payload["value_now"]
        if diff >= 0:
            _add_num_variants(allowed, float(diff))

    # Months elapsed from last_visit to due_date/now if recall trigger
    if t_payload.get("service_due") and "6" in str(t_payload.get("service_due")):
        allowed.add("6")
    if customer and customer.get("relationship", {}).get("last_visit"):
        # Allow "5" or "6" months if recall_due context mentions 6-month recall
        if trigger.get("kind") == "recall_due":
            allowed.update({"5", "6"})
        if trigger.get("kind") == "customer_lapsed_hard" and isinstance(t_payload.get("days_since_last_visit"), (int, float)):
            weeks = max(1, round(t_payload["days_since_last_visit"] / 7))
            allowed.add(str(weeks))

    # Reply slot indices 1, 2 when multiple slots are provided
    if isinstance(t_payload.get("available_slots"), list) and len(t_payload["available_slots"]) >= 2:
        allowed.update({"1", "2"})

    return allowed


def _humanize_signal(sig: str) -> str:
    """Convert raw snake_case signal strings into clean plain business English."""
    if sig.startswith("stale_posts:"):
        days = sig.split(":", 1)[1].rstrip("d")
        return f"no Google post in {days} days"
    if sig.startswith("renewal_due_soon:"):
        days = sig.split(":", 1)[1].rstrip("d")
        return f"Pro plan renews in {days} days"
    if sig.startswith("dormant_with_vera_"):
        days = sig.rsplit("_", 1)[1].rstrip("d")
        return f"{days} days since last conversation"
    mapping = {
        "ctr_below_peer_median": "CTR is below your local peer benchmark",
        "unverified_gbp": "your Google Business Profile is still unverified",
        "no_active_offers": "you have no active offer live right now",
        "delivery_not_set_up": "home delivery isn't highlighted yet",
        "high_risk_adult_cohort": "your high-risk adult patient cohort",
        "seasonal_dip_apr_may": "normal April-June seasonal dip",
        "trial_ending_soon": "your trial ends soon",
    }
    return mapping.get(sig, sig.replace("_", " "))


def select_strongest_signal(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pick the ONE strongest factual signal across the 4 contexts for this moment."""
    cat_slug = category.get("slug") or merchant.get("category_slug") or "business"
    kind = str(trigger.get("kind") or "update").lower()
    t_payload = trigger.get("payload") or {}
    m_ident = merchant.get("identity") or {}
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    cust_agg = merchant.get("customer_aggregate") or {}
    sub = merchant.get("subscription") or {}
    offers = merchant.get("offers") or []
    active_offers = [o.get("title") for o in offers if o.get("status") == "active" and o.get("title")]
    catalog = category.get("offer_catalog") or []
    signals_list = [str(x).lower() for x in (merchant.get("signals") or [])]
    service_price_catalog = [
        o.get("title")
        for o in catalog
        if o.get("type") in {"service_at_price", "free_service", "free_trial", "free_addon"}
        and o.get("title")
        and not ("delivery_not_set_up" in signals_list and "delivery" in str(o.get("title", "")).lower())
    ]
    suggested_offer = service_price_catalog[0] if service_price_catalog else (catalog[0].get("title") if catalog else None)

    digest_item = find_matching_digest(category, trigger)
    salutation = format_salutation(cat_slug, merchant, customer)
    language = detect_language_pref(merchant, customer)

    facts: list[str] = []
    signal_type = kind
    lever = "curiosity"
    cta_type = "open_ended"
    headline = ""

    # 1. Customer-facing signals
    if customer is not None:
        rel = customer.get("relationship") or {}
        prefs = customer.get("preferences") or {}
        c_ident = customer.get("identity") or {}
        cta_type = "binary_yes_no"

        if kind == "recall_due":
            signal_type = "customer_recall"
            lever = "loss_aversion"
            slots = t_payload.get("available_slots") or []
            if len(slots) >= 2:
                cta_type = "multi_choice_slot"
                facts.append(f"Available slots: {slots[0].get('label')} and {slots[1].get('label')}")
            if t_payload.get("last_service_date"):
                facts.append(f"Last visit: {t_payload['last_service_date']}")
            if active_offers:
                facts.append(f"Active offer: {active_offers[0]}")
            headline = f"Cleaning recall due for {salutation}"
        elif kind == "chronic_refill_due":
            signal_type = "customer_refill"
            lever = "reciprocity"
            cta_type = "binary_confirm_cancel"
            mols = t_payload.get("molecule_list") or []
            if mols:
                facts.append(f"Medicines: {', '.join(mols)}")
            if t_payload.get("stock_runs_out_iso"):
                facts.append(f"Stock runs out: {t_payload['stock_runs_out_iso'][:10]}")
            for o in active_offers:
                facts.append(f"Offer: {o}")
            headline = f"Chronic refill due {t_payload.get('stock_runs_out_iso', '')[:10]}"
        elif kind == "wedding_package_followup":
            signal_type = "bridal_window"
            lever = "loss_aversion"
            if t_payload.get("days_to_wedding"):
                facts.append(f"{t_payload['days_to_wedding']} days to wedding ({t_payload.get('wedding_date', '')})")
            if t_payload.get("trial_completed"):
                facts.append(f"Bridal trial completed on {t_payload['trial_completed']}")
            if active_offers:
                facts.append(f"Active offer: {active_offers[0]}")
            headline = "Pre-wedding prep window opened after bridal trial"
        elif kind in {"customer_lapsed_hard", "customer_lapsed_soft"}:
            signal_type = "customer_winback"
            lever = "reciprocity"
            if t_payload.get("days_since_last_visit"):
                facts.append(f"{t_payload['days_since_last_visit']} days since last visit")
            if t_payload.get("previous_focus") or prefs.get("training_focus"):
                facts.append(f"Focus: {(t_payload.get('previous_focus') or prefs.get('training_focus')).replace('_', ' ')}")
            if active_offers:
                facts.append(f"Active offer: {active_offers[0]}")
            headline = f"Low-friction return invite for {salutation}"
        elif kind == "trial_followup":
            signal_type = "trial_followup"
            lever = "effort_externalization"
            opts = t_payload.get("next_session_options") or []
            if opts:
                facts.append(f"Next slot: {opts[0].get('label')}")
            if t_payload.get("trial_date"):
                facts.append(f"Trial date: {t_payload['trial_date']}")
            if active_offers:
                facts.append(f"Active offer: {active_offers[0]}")
            headline = "Post-trial next session invite"
        else:
            # Generic unseen customer trigger
            signal_type = "customer_relationship_hook"
            lever = "reciprocity"
            if rel.get("visits_total"):
                facts.append(f"{rel['visits_total']} total visits (last: {rel.get('last_visit', '')})")
            if rel.get("favourite_dish"):
                facts.append(f"Favourite: {rel['favourite_dish']}")
            if prefs.get("preferred_slots"):
                facts.append(f"Preferred slot: {prefs['preferred_slots'].replace('_', ' ')}")
            if active_offers:
                facts.append(f"Active offer: {active_offers[0]}")
            headline = f"Personalized customer outreach for {salutation}"

        return {
            "signal_type": signal_type,
            "headline": headline,
            "facts": facts,
            "recommended_lever": lever,
            "language": language,
            "salutation": salutation,
            "cta_type": cta_type,
            "digest_item": digest_item,
            "active_offers": active_offers,
            "suggested_catalog_offer": suggested_offer,
            "category_voice": category.get("voice") or {},
            "is_customer": True,
        }

    # 2. Merchant-facing signal selection
    if kind == "research_digest" and digest_item:
        signal_type = "trigger_digest"
        lever = "curiosity"
        cta_type = "open_ended"
        facts.append(f"{digest_item.get('title')} ({digest_item.get('source', 'digest')})")
        if digest_item.get("trial_n"):
            facts.append(f"Trial sample n={digest_item['trial_n']}")
        if cust_agg.get("high_risk_adult_count"):
            facts.append(f"{cust_agg['high_risk_adult_count']} high-risk adult patients in your roster")
        elif cust_agg.get("total_unique_ytd"):
            facts.append(f"{cust_agg['total_unique_ytd']} patients YTD")
        headline = digest_item.get("title", "New clinical research item")

    elif kind == "regulation_change" and digest_item:
        signal_type = "compliance_deadline"
        lever = "loss_aversion"
        cta_type = "binary_yes_no"
        facts.append(f"{digest_item.get('title')} ({digest_item.get('source', '')})")
        if digest_item.get("summary"):
            facts.append(digest_item["summary"])
        if t_payload.get("deadline_iso"):
            facts.append(f"Effective date: {t_payload['deadline_iso']}")
        headline = f"Compliance update: {digest_item.get('title', 'regulation change')}"

    elif kind == "supply_alert":
        signal_type = "supply_recall"
        lever = "loss_aversion"
        cta_type = "open_ended"
        batches = ", ".join(t_payload.get("affected_batches") or [])
        mol = t_payload.get("molecule") or "listed medicine"
        if batches:
            facts.append(f"Recalled {mol} batches: {batches} ({t_payload.get('manufacturer', 'manufacturer')})")
        if cust_agg.get("chronic_rx_count"):
            facts.append(f"{cust_agg['chronic_rx_count']} chronic-Rx customers in roster")
        if digest_item:
            facts.append(f"Alert source: {digest_item.get('source', '')} — {digest_item.get('summary', '')}")
        headline = f"Batch recall action for {mol}"

    elif kind == "ipl_match_today":
        signal_type = "contrarian_ipl"
        lever = "loss_aversion"
        cta_type = "open_ended"
        is_weeknight = t_payload.get("is_weeknight", True)
        facts.append(f"{t_payload.get('match', 'IPL match')} at {t_payload.get('venue', m_ident.get('city', ''))}")
        if not is_weeknight and digest_item:
            facts.append(digest_item.get("summary", "Saturday IPL shifts orders to home-watch delivery"))
        if active_offers:
            facts.append(f"Your active offer: {active_offers[0]}")
        headline = "Contrarian match-night strategy (delivery vs dine-in)"

    elif kind == "seasonal_perf_dip":
        signal_type = "seasonal_lull_reframe"
        lever = "reciprocity"
        cta_type = "open_ended"
        if perf.get("delta_7d", {}).get("views_pct") is not None:
            pct = abs(round(perf["delta_7d"]["views_pct"] * 100))
            facts.append(f"Views down {pct}% week-over-week")
        if digest_item:
            facts.append(f"{digest_item.get('title')} ({digest_item.get('source', '')})")
        if cust_agg.get("total_active_members"):
            facts.append(f"{cust_agg['total_active_members']} active members to retain")
        headline = "Expected seasonal acquisition dip — shift budget to member retention"

    elif kind == "perf_dip":
        signal_type = "perf_gap"
        lever = "loss_aversion"
        cta_type = "binary_yes_no"
        metric = t_payload.get("metric") or "calls"
        delta = t_payload.get("delta_pct")
        if delta is not None:
            facts.append(f"{metric} down {abs(round(float(delta) * 100))}% over {t_payload.get('window', '7d')}")
        if perf.get("calls") is not None and peer.get("avg_calls_30d"):
            facts.append(f"{perf['calls']} calls vs {peer['avg_calls_30d']} peer avg (30d)")
        if perf.get("ctr") is not None and peer.get("avg_ctr"):
            facts.append(f"CTR {round(perf['ctr']*100, 1)}% vs {round(peer['avg_ctr']*100, 1)}% peer avg")
        if not m_ident.get("verified", True):
            facts.append("Google profile is unverified")
        headline = f"{metric.capitalize()} drop below local peer benchmark"

    elif kind == "perf_spike":
        signal_type = "perf_spike"
        lever = "curiosity"
        cta_type = "binary_yes_no"
        metric = t_payload.get("metric") or "calls"
        if t_payload.get("delta_pct") is not None:
            facts.append(f"{metric} up {abs(round(float(t_payload['delta_pct']) * 100))}% (7d)")
        if t_payload.get("likely_driver"):
            facts.append(f"Likely driver: {t_payload['likely_driver'].replace('_', ' ')}")
        if perf.get("ctr") is not None and peer.get("avg_ctr"):
            facts.append(f"CTR {round(perf['ctr']*100, 1)}% vs {round(peer['avg_ctr']*100, 1)}% peer avg")
        headline = f"Momentum spike in {metric}"

    elif kind == "renewal_due":
        signal_type = "renewal_urgency"
        lever = "loss_aversion"
        cta_type = "binary_yes_no"
        days = t_payload.get("days_remaining") or sub.get("days_remaining")
        if days is not None:
            facts.append(f"{sub.get('plan', t_payload.get('plan', 'Pro'))} plan expires in {days} days")
        if t_payload.get("renewal_amount"):
            facts.append(f"Renewal amount: ₹{t_payload['renewal_amount']}")
        if perf.get("views") is not None:
            facts.append(f"{perf['views']} profile views in last 30 days")
        headline = f"Subscription renewal in {days} days"

    elif kind == "active_planning_intent":
        signal_type = "active_planning"
        lever = "effort_externalization"
        cta_type = "open_ended"
        if t_payload.get("intent_topic"):
            facts.append(f"Topic: {t_payload['intent_topic'].replace('_', ' ')}")
        if t_payload.get("merchant_last_message"):
            facts.append(f"You asked: {t_payload['merchant_last_message']}")
        if active_offers:
            facts.append(f"Anchor active offer: {active_offers[0]}")
        headline = "Concrete ready-to-edit draft for merchant's active request"

    elif kind == "competitor_opened":
        signal_type = "competitor_response"
        lever = "loss_aversion"
        cta_type = "binary_yes_no"
        if t_payload.get("competitor_name"):
            facts.append(
                f"{t_payload['competitor_name']} opened {t_payload.get('distance_km', '')}km away "
                f"with {t_payload.get('their_offer', 'an intro offer')}"
            )
        if active_offers:
            facts.append(f"Your active offer: {active_offers[0]}")
        if perf.get("ctr") is not None and peer.get("avg_ctr"):
            facts.append(f"Your CTR {round(perf['ctr']*100, 1)}% vs {round(peer['avg_ctr']*100, 1)}% peer avg")
        headline = f"New nearby competitor ({t_payload.get('competitor_name', 'clinic')})"

    elif kind == "review_theme_emerged":
        signal_type = "review_theme"
        lever = "reciprocity"
        cta_type = "binary_yes_no"
        theme = str(t_payload.get("theme") or "customer feedback").replace("_", " ")
        occ = t_payload.get("occurrences_30d")
        if occ is not None:
            facts.append(f"{occ} reviews in 30 days mention {theme}")
        if t_payload.get("common_quote"):
            facts.append(f"Sample quote: \"{t_payload['common_quote']}\"")
        headline = f"Rising review pattern: {theme}"

    elif kind == "milestone_reached":
        signal_type = "milestone_imminent"
        lever = "social_proof"
        cta_type = "binary_yes_no"
        v_now = t_payload.get("value_now")
        m_val = t_payload.get("milestone_value")
        if v_now is not None and m_val is not None:
            facts.append(f"Currently at {v_now} reviews — just {max(0, m_val - v_now)} away from {m_val}")
        if peer.get("avg_review_count"):
            facts.append(f"Category peer avg: {peer['avg_review_count']} reviews")
        headline = "Imminent review milestone"

    elif kind == "curious_ask_due":
        signal_type = "curious_ask"
        lever = "asking_merchant"
        cta_type = "open_ended"
        if perf.get("calls") is not None and perf.get("views") is not None:
            facts.append(f"{perf['views']} views and {perf['calls']} calls in last 30 days")
        if active_offers:
            facts.append(f"Active offer: {active_offers[0]}")
        headline = "Low-stakes weekly question to turn demand into content"

    elif kind == "gbp_unverified":
        signal_type = "gbp_unverified"
        lever = "loss_aversion"
        cta_type = "binary_yes_no"
        if t_payload.get("estimated_uplift_pct") is not None:
            facts.append(f"Verified listings see ~{round(t_payload['estimated_uplift_pct']*100)}% uplift")
        if perf.get("calls") is not None and peer.get("avg_calls_30d"):
            facts.append(f"Currently {perf['calls']} calls/30d vs {peer['avg_calls_30d']} peer avg")
        headline = "Unverified GBP limiting local discovery"

    elif kind == "winback_eligible" or kind == "dormant_with_vera":
        signal_type = "winback_reactivation"
        lever = "loss_aversion"
        cta_type = "binary_yes_no"
        d_exp = t_payload.get("days_since_expiry") or sub.get("days_since_expiry")
        d_dorm = t_payload.get("days_since_last_merchant_message")
        if d_exp is not None:
            facts.append(f"{d_exp} days since subscription expiry")
        if d_dorm is not None:
            facts.append(f"{d_dorm} days since last message")
        if t_payload.get("perf_dip_pct") is not None:
            facts.append(f"Performance shifted {round(t_payload['perf_dip_pct']*100)}%")
        elif perf.get("delta_7d", {}).get("calls_pct") is not None:
            facts.append(f"7d calls change: {round(perf['delta_7d']['calls_pct']*100)}%")
        if cust_agg.get("lapsed_90d_plus"):
            facts.append(f"{cust_agg['lapsed_90d_plus']} lapsed customers in your roster")
        headline = "Quiet drop in momentum while profile is paused"

    elif kind == "festival_upcoming":
        signal_type = "festival_prep"
        lever = "social_proof"
        cta_type = "binary_yes_no"
        fest = t_payload.get("festival") or "upcoming festival"
        facts.append(f"{fest} on {t_payload.get('date', '')} ({t_payload.get('days_until', '')} days away)".strip())
        if active_offers:
            facts.append(f"Active offer: {active_offers[0]}")
        elif suggested_offer:
            facts.append(f"Suggested catalog offer: {suggested_offer}")
        headline = f"Early prep for {fest}"

    elif kind == "cde_opportunity" and digest_item:
        signal_type = "cde_invite"
        lever = "reciprocity"
        cta_type = "binary_yes_no"
        facts.append(f"{digest_item.get('title')} ({digest_item.get('source', '')})")
        if t_payload.get("credits") or digest_item.get("credits"):
            facts.append(f"{t_payload.get('credits') or digest_item.get('credits')} CDE credits")
        headline = digest_item.get("title", "Upcoming training session")

    elif kind == "category_seasonal":
        signal_type = "seasonal_merchandising"
        lever = "effort_externalization"
        cta_type = "binary_yes_no"
        if t_payload.get("trends"):
            facts.append(f"Seasonal demand shifts: {', '.join(str(x).replace('_', ' ') for x in t_payload['trends'][:3])}")
        if digest_item:
            facts.append(digest_item.get("actionable") or digest_item.get("title", ""))
        headline = "Seasonal inventory & offer shift"

    # 3. Generic / Unseen Trigger OR placeholder generated trigger -> pick #1 strongest fact from 4 contexts
    if not facts:
        signal_type = f"generic_{kind}"
        # First include any non-placeholder trigger payload fields
        for k, v in t_payload.items():
            if k in {"placeholder", "metric_or_topic"} or v in (None, "", []):
                continue
            facts.append(f"{k.replace('_', ' ')}: {v}")

        # Next pick the single sharpest factual signal from merchant + category
        ctr = perf.get("ctr")
        avg_ctr = peer.get("avg_ctr")
        views = perf.get("views")
        avg_views = peer.get("avg_views_30d")
        calls = perf.get("calls")
        avg_calls = peer.get("avg_calls_30d")

        if digest_item:
            facts.append(f"{digest_item.get('title')} ({digest_item.get('source', 'category digest')})")
            if digest_item.get("actionable"):
                facts.append(digest_item["actionable"])

        if sub.get("status") == "expired" and sub.get("days_since_expiry") is not None:
            facts.append(f"Plan expired {sub['days_since_expiry']} days ago")
            lever = "loss_aversion"
        elif sub.get("days_remaining") is not None and sub.get("days_remaining") <= 20:
            facts.append(f"{sub.get('plan', 'Pro')} plan has {sub['days_remaining']} days remaining")
            lever = "loss_aversion"
        elif perf.get("delta_7d", {}).get("calls_pct") is not None and perf["delta_7d"]["calls_pct"] <= -0.15:
            facts.append(f"Calls down {abs(round(perf['delta_7d']['calls_pct']*100))}% this week ({calls} calls in 30d)")
            lever = "loss_aversion"
        elif perf.get("delta_7d", {}).get("views_pct") is not None and perf["delta_7d"]["views_pct"] >= 0.12:
            facts.append(f"Views up {round(perf['delta_7d']['views_pct']*100)}% this week ({views} views in 30d)")
            lever = "curiosity"
        elif ctr is not None and avg_ctr and ctr < avg_ctr:
            facts.append(f"CTR is {round(ctr*100, 1)}% vs {round(avg_ctr*100, 1)}% local peer avg ({views} views, {calls} calls)")
            lever = "social_proof"
        elif calls is not None and avg_calls:
            facts.append(f"{views} views and {calls} calls in 30d (peer avg {avg_calls} calls)")
            lever = "social_proof"

        if active_offers:
            facts.append(f"Active offer: {active_offers[0]}")
        elif suggested_offer:
            facts.append(f"Category benchmark offer idea: {suggested_offer}")

        if not m_ident.get("verified", True):
            facts.append("Google profile is unverified")

        if not headline:
            headline = facts[0] if facts else f"Timely update for {m_ident.get('name', 'your business')}"
        cta_type = "binary_yes_no"

    return {
        "signal_type": signal_type,
        "headline": headline,
        "facts": facts[:5],
        "recommended_lever": lever,
        "language": language,
        "salutation": salutation,
        "cta_type": cta_type,
        "digest_item": digest_item,
        "active_offers": active_offers,
        "suggested_catalog_offer": suggested_offer,
        "category_voice": category.get("voice") or {},
        "is_customer": False,
    }


def validate_message(
    body: str,
    cta: str,
    rationale: str,
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Verify zero URLs, zero taboos, zero internal jargon, valid CTA, and 100% grounded numbers."""
    errors: list[str] = []
    if not body or not body.strip():
        errors.append("empty_body")
    if len(body) > 700:
        errors.append("body_too_long")
    if not rationale or not rationale.strip():
        errors.append("empty_rationale")
    if cta not in VALID_CTAS:
        errors.append(f"invalid_cta:{cta}")

    if URL_RE.search(body):
        errors.append("contains_url")
    if "dr. dr." in body.lower():
        errors.append("double_dr_prefix")

    lower_body = body.lower()
    for taboo in extract_taboos(category):
        if taboo and taboo in lower_body:
            errors.append(f"taboo_term:{taboo}")

    for jargon in INTERNAL_JARGON:
        if jargon in lower_body:
            errors.append(f"internal_jargon:{jargon}")

    # Numeric grounding validator
    allowed_nums = extract_allowed_numbers(category, merchant, trigger, customer)
    safe_small_ordinals = {"1", "2", "3", "5", "10"}
    risky_unit_re = re.compile(r"^\s*(%|percent|rs\.?|inr|patients|members|customers|reviews|views|calls|off|discount)", re.IGNORECASE)

    for m in NUM_TOKEN_RE.finditer(body):
        raw_tok = m.group(0)
        clean_tok = raw_tok.replace(",", "")
        if clean_tok in allowed_nums or raw_tok in allowed_nums:
            continue
        # Check trailing/leading context for small conversational choice/time tokens
        after = body[m.end() : m.end() + 20]
        before = body[max(0, m.start() - 6) : m.start()]
        if clean_tok in safe_small_ordinals and not risky_unit_re.match(after) and "₹" not in before and "rs" not in before.lower():
            continue
        errors.append(f"ungrounded_number:{raw_tok}")

    return (len(errors) == 0, errors)
