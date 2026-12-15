"""Message composition engine (Phase 2 skeleton -> upgraded in Phase 3)."""

from __future__ import annotations

from typing import Any


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compose a grounded WhatsApp message from the 4 context layers."""
    identity = merchant.get("identity", {}) or {}
    owner = identity.get("owner_first_name") or identity.get("name") or "there"
    cat_slug = category.get("slug", merchant.get("category_slug", "business"))
    if cat_slug == "dentists" and not str(owner).startswith("Dr."):
        salutation = f"Dr. {owner}"
    else:
        salutation = str(owner)

    kind = trigger.get("kind", "update")
    send_as = "merchant_on_behalf" if customer is not None else "vera"
    suppression_key = trigger.get("suppression_key") or f"{kind}:{merchant.get('merchant_id', 'm')}"

    if customer is not None:
        c_name = (customer.get("identity") or {}).get("name") or "there"
        biz_name = identity.get("name") or "our clinic"
        body = (
            f"Hi {c_name}, {biz_name} here. Quick check-in regarding your {kind.replace('_', ' ')} "
            f"— would you like us to reserve a convenient slot for you? Reply YES to confirm."
        )
        cta = "binary_yes_no"
    else:
        perf = merchant.get("performance", {}) or {}
        views = perf.get("views")
        metric_note = f" (your listing had {views} views in the last 30 days)" if views is not None else ""
        body = (
            f"Hi {salutation}, quick update on {kind.replace('_', ' ')}{metric_note}. "
            f"Want me to prepare a quick WhatsApp draft for {identity.get('name', 'your business')}?"
        )
        cta = "binary_yes_no"

    return {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": f"Phase-2 skeleton grounded compose for {cat_slug} / {kind}.",
        "template_name": f"{'merchant' if customer else 'vera'}_{kind}_v1",
        "template_params": [salutation if customer is None else (customer.get('identity') or {}).get('name', 'there'), kind],
    }
