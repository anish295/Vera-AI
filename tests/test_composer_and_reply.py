"""Comprehensive tests for grounding, composer, fallback, tick suppression, and /v1/reply."""

from __future__ import annotations

import os
import tempfile
import unittest

from fastapi.testclient import TestClient

_TMP_DIR = tempfile.mkdtemp(prefix="vera_full_test_")
os.environ["VERA_DB_PATH"] = os.path.join(_TMP_DIR, "full_test.db")
os.environ["LLM_PROVIDER"] = "none"  # Deterministic offline tests; Groq tested separately

import bot  # noqa: E402
import composer  # noqa: E402
import grounding  # noqa: E402


DENTIST_CAT = {
    "slug": "dentists",
    "voice": {
        "tone": "peer_clinical",
        "vocab_allowed": ["fluoride varnish", "caries"],
        "vocab_taboo": ["guaranteed", "100% safe", "miracle"],
    },
    "offer_catalog": [
        {"id": "den_001", "title": "Dental Cleaning @ ₹299", "value": "299", "type": "service_at_price"}
    ],
    "peer_stats": {"avg_rating": 4.4, "avg_review_count": 62, "avg_views_30d": 1820, "avg_calls_30d": 12, "avg_ctr": 0.030},
    "digest": [
        {
            "id": "d_2026W17_jida_fluoride",
            "kind": "research",
            "title": "3-month fluoride varnish recall outperforms 6-month",
            "source": "JIDA Oct 2026, p.14",
            "trial_n": 2100,
            "summary": "38% lower caries recurrence with 3-month vs 6-month recall.",
            "actionable": "Reassess high-risk adults",
        }
    ],
}

DR_ASHA_MERCHANT = {
    "merchant_id": "m_asha",
    "category_slug": "dentists",
    "identity": {
        "name": "Asha Dental Care",
        "city": "Delhi",
        "locality": "Saket",
        "verified": True,
        "languages": ["en", "hi"],
        "owner_first_name": "Dr. Asha",
    },
    "subscription": {"status": "active", "plan": "Pro", "days_remaining": 45},
    "performance": {"window_days": 30, "views": 1200, "calls": 8, "ctr": 0.020, "delta_7d": {"views_pct": 0.1, "calls_pct": -0.2}},
    "offers": [{"id": "o1", "title": "Dental Cleaning @ ₹299", "status": "active"}],
    "customer_aggregate": {"total_unique_ytd": 320, "high_risk_adult_count": 48},
    "signals": ["ctr_below_peer_median"],
}


class GroundingAndComposerTests(unittest.TestCase):
    def setUp(self) -> None:
        bot.store.clear_all()
        composer._COMPOSE_CACHE.clear()
        os.environ["LLM_PROVIDER"] = "none"
        self.client = TestClient(bot.app)

    def test_validator_rejects_ungrounded_numbers_urls_and_taboos(self) -> None:
        trg = {"id": "t1", "kind": "research_digest", "payload": {"top_item_id": "d_2026W17_jida_fluoride"}}
        ok_bad_num, errs_num = grounding.validate_message(
            "Dr. Asha, get 45% more bookings for ₹9999 right now!",
            "binary_yes_no",
            "test",
            DENTIST_CAT,
            DR_ASHA_MERCHANT,
            trg,
        )
        self.assertFalse(ok_bad_num)
        self.assertTrue(any(e.startswith("ungrounded_number:") for e in errs_num))

        ok_url, errs_url = grounding.validate_message(
            "Dr. Asha, see https://magicpin.com/offer for details.",
            "open_ended",
            "test",
            DENTIST_CAT,
            DR_ASHA_MERCHANT,
            trg,
        )
        self.assertFalse(ok_url)
        self.assertIn("contains_url", errs_url)

        ok_taboo, errs_taboo = grounding.validate_message(
            "Dr. Asha, this protocol is guaranteed to improve outcomes.",
            "open_ended",
            "test",
            DENTIST_CAT,
            DR_ASHA_MERCHANT,
            trg,
        )
        self.assertFalse(ok_taboo)
        self.assertTrue(any(e.startswith("taboo_term:") for e in errs_taboo))

        ok_jargon, errs_jargon = grounding.validate_message(
            "Dr. Asha, your ctr_below_peer_median and placeholder triggered this.",
            "open_ended",
            "test",
            DENTIST_CAT,
            DR_ASHA_MERCHANT,
            trg,
        )
        self.assertFalse(ok_jargon)
        self.assertIn("internal_jargon:placeholder", errs_jargon)

    def test_no_double_dr_and_unseen_placeholder_trigger(self) -> None:
        unseen_trg = {
            "id": "trg_unseen_999",
            "scope": "merchant",
            "kind": "unseen_custom_opportunity",
            "source": "internal",
            "merchant_id": "m_asha",
            "customer_id": None,
            "payload": {"placeholder": True, "metric_or_topic": "unseen_custom_opportunity"},
            "urgency": 2,
            "suppression_key": "unseen:m_asha:1",
            "expires_at": "2026-12-30T00:00:00Z",
        }
        res = bot.compose(DENTIST_CAT, DR_ASHA_MERCHANT, unseen_trg, None)
        self.assertNotIn("Dr. Dr.", res["body"])
        self.assertNotIn("placeholder", res["body"].lower())
        self.assertEqual(res["send_as"], "vera")
        ok, errs = grounding.validate_message(
            res["body"], res["cta"], res["rationale"], DENTIST_CAT, DR_ASHA_MERCHANT, unseen_trg
        )
        self.assertTrue(ok, f"Unexpected validation errors: {errs}")

    def test_deterministic_cache_and_bad_llm_fallback(self) -> None:
        os.environ["LLM_PROVIDER"] = "groq"
        os.environ["LLM_API_KEY"] = "invalid_key_should_fallback"
        trg = {"id": "t1", "kind": "research_digest", "suppression_key": "s1", "payload": {"top_item_id": "d_2026W17_jida_fluoride"}}
        r1 = composer.compose(DENTIST_CAT, DR_ASHA_MERCHANT, trg, None)
        r2 = composer.compose(DENTIST_CAT, DR_ASHA_MERCHANT, trg, None)
        self.assertEqual(r1, r2)
        self.assertIn("JIDA Oct 2026", r1["body"])
        os.environ["LLM_PROVIDER"] = "none"

    def test_endpoint_bad_inputs_consent_and_tick_cap(self) -> None:
        # Malformed JSON -> 400
        r_bad_json = self.client.post("/v1/context", content="{bad", headers={"Content-Type": "application/json"})
        self.assertEqual(r_bad_json.status_code, 400)

        # Oversized payload (>500KB) -> 400
        huge = {"scope": "category", "context_id": "big", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": {"blob": "x" * (510 * 1024)}}
        self.assertEqual(self.client.post("/v1/context", json=huge).status_code, 400)

        # Push category & merchant
        self.client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": DENTIST_CAT})
        self.client.post("/v1/context", json={"scope": "merchant", "context_id": "m_asha", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": DR_ASHA_MERCHANT})

        # Unconsented customer should NOT receive messages
        anon_cust = {
            "customer_id": "c_anon",
            "merchant_id": "m_asha",
            "identity": {"name": "(walk-in)", "phone_redacted": None, "language_pref": "hi"},
            "preferences": {"channel": "none_recorded", "reminder_opt_in": False},
            "consent": {"opted_in_at": None, "scope": []},
        }
        self.client.post("/v1/context", json={"scope": "customer", "context_id": "c_anon", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": anon_cust})
        self.client.post(
            "/v1/context",
            json={
                "scope": "trigger",
                "context_id": "trg_no_consent",
                "version": 1,
                "delivered_at": "2026-04-26T10:00:00Z",
                "payload": {
                    "id": "trg_no_consent",
                    "scope": "customer",
                    "kind": "recall_due",
                    "merchant_id": "m_asha",
                    "customer_id": "c_anon",
                    "urgency": 5,
                    "suppression_key": "sup_anon",
                    "expires_at": "2026-12-30T00:00:00Z",
                    "payload": {},
                },
            },
        )
        # Expired trigger (delivered 2026-03-20, expired 2026-04-01, ticked 2026-04-26) should NOT fire
        self.client.post(
            "/v1/context",
            json={
                "scope": "trigger",
                "context_id": "trg_expired",
                "version": 1,
                "delivered_at": "2026-03-20T10:00:00Z",
                "payload": {
                    "id": "trg_expired",
                    "scope": "merchant",
                    "kind": "perf_dip",
                    "merchant_id": "m_asha",
                    "urgency": 5,
                    "suppression_key": "sup_exp",
                    "expires_at": "2026-04-01T00:00:00Z",
                    "payload": {},
                },
            },
        )
        t_res = self.client.post(
            "/v1/tick",
            json={"now": "2026-04-26T10:30:00Z", "available_triggers": ["trg_no_consent", "trg_expired", "unknown_trg"]},
        )
        self.assertEqual(t_res.status_code, 200)
        self.assertEqual(t_res.json()["actions"], [])

        # Push 25 valid consented customer triggers -> capped at 20
        consented = {
            "customer_id": "c_ok",
            "merchant_id": "m_asha",
            "identity": {"name": "Priya", "phone_redacted": "<phone>", "language_pref": "hi-en mix"},
            "preferences": {"channel": "whatsapp", "reminder_opt_in": True, "preferred_slots": "weekday_evening"},
            "consent": {"opted_in_at": "2026-01-01", "scope": ["recall_reminders"]},
        }
        self.client.post("/v1/context", json={"scope": "customer", "context_id": "c_ok", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": consented})
        trgs = []
        for idx in range(25):
            tid = f"trg_batch_{idx:02d}"
            trgs.append(tid)
            self.client.post(
                "/v1/context",
                json={
                    "scope": "trigger",
                    "context_id": tid,
                    "version": 1,
                    "delivered_at": "2026-04-26T10:00:00Z",
                    "payload": {
                        "id": tid,
                        "scope": "customer",
                        "kind": "recall_due",
                        "merchant_id": "m_asha",
                        "customer_id": "c_ok",
                        "urgency": 3,
                        "suppression_key": f"sup_batch_{idx}",
                        "expires_at": "2026-12-30T00:00:00Z",
                        "payload": {},
                    },
                },
            )
        t20 = self.client.post("/v1/tick", json={"now": "2026-04-26T10:35:00Z", "available_triggers": trgs})
        self.assertEqual(len(t20.json()["actions"]), 20)

    def test_conversation_edge_cases(self) -> None:
        self.client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": DENTIST_CAT})
        self.client.post("/v1/context", json={"scope": "merchant", "context_id": "m_asha", "version": 1, "delivered_at": "2026-04-26T10:00:00Z", "payload": DR_ASHA_MERCHANT})

        # 1. Auto-reply escalation (across conv_auto_1..3 like judge_simulator)
        auto = "Thank you for contacting us! Our team will respond shortly."
        r1 = self.client.post("/v1/reply", json={"conversation_id": "conv_auto_1", "merchant_id": "m_asha", "from_role": "merchant", "message": auto, "turn_number": 2}).json()
        r2 = self.client.post("/v1/reply", json={"conversation_id": "conv_auto_2", "merchant_id": "m_asha", "from_role": "merchant", "message": auto, "turn_number": 3}).json()
        r3 = self.client.post("/v1/reply", json={"conversation_id": "conv_auto_3", "merchant_id": "m_asha", "from_role": "merchant", "message": auto, "turn_number": 4}).json()
        self.assertEqual(r1["action"], "send")
        self.assertEqual(r2["action"], "wait")
        self.assertEqual(r3["action"], "end")

        # 2. Intent transition -> action mode, zero qualifying questions
        ri = self.client.post(
            "/v1/reply",
            json={"conversation_id": "conv_intent", "merchant_id": "m_asha", "from_role": "merchant", "message": "Ok lets do it. Whats next?", "turn_number": 2},
        ).json()
        self.assertEqual(ri["action"], "send")
        low = ri["body"].lower()
        self.assertTrue(any(w in low for w in ("done", "sending", "draft", "here", "confirm", "proceed", "next")))
        self.assertFalse(any(q in low for q in ("would you", "do you", "can you tell", "what if", "how about")))

        # 3. Off-topic GST curveball
        ro = self.client.post(
            "/v1/reply",
            json={"conversation_id": "conv_offtopic", "merchant_id": "m_asha", "from_role": "merchant", "message": "Btw can you help me file my GST this month?", "turn_number": 2},
        ).json()
        self.assertEqual(ro["action"], "send")
        self.assertIn("scope", ro["body"].lower())

        # 4. Objection + Deferral
        robj = self.client.post(
            "/v1/reply",
            json={"conversation_id": "conv_obj", "merchant_id": "m_asha", "from_role": "merchant", "message": "This seems too expensive right now", "turn_number": 2},
        ).json()
        self.assertEqual(robj["action"], "send")
        rdef = self.client.post(
            "/v1/reply",
            json={"conversation_id": "conv_obj", "merchant_id": "m_asha", "from_role": "merchant", "message": "I am busy with a patient, call tomorrow", "turn_number": 3},
        ).json()
        self.assertEqual(rdef["action"], "wait")

        # 5. Hostile / Stop -> end AND future tick suppressed
        rh = self.client.post(
            "/v1/reply",
            json={"conversation_id": "conv_stop", "merchant_id": "m_asha", "from_role": "merchant", "message": "Stop messaging me. This is useless spam.", "turn_number": 2},
        ).json()
        self.assertEqual(rh["action"], "end")

        self.client.post(
            "/v1/context",
            json={
                "scope": "trigger",
                "context_id": "trg_after_stop",
                "version": 1,
                "delivered_at": "2026-04-26T10:00:00Z",
                "payload": {
                    "id": "trg_after_stop",
                    "scope": "merchant",
                    "kind": "perf_dip",
                    "merchant_id": "m_asha",
                    "urgency": 4,
                    "suppression_key": "sup_after_stop",
                    "expires_at": "2026-12-30T00:00:00Z",
                    "payload": {},
                },
            },
        )
        t_after = self.client.post("/v1/tick", json={"now": "2026-04-26T11:00:00Z", "available_triggers": ["trg_after_stop"]}).json()
        self.assertEqual(t_after["actions"], [])


if __name__ == "__main__":
    unittest.main()
