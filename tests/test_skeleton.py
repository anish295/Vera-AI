"""Endpoint & state contract tests for Vera AI Challenge bot."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

# Ensure isolated DB path before importing bot
_TMP_DIR = tempfile.mkdtemp(prefix="vera_test_")
os.environ["VERA_DB_PATH"] = os.path.join(_TMP_DIR, "test_state.db")

import bot  # noqa: E402


class SkeletonEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        bot.store.clear_all()
        self.client = TestClient(bot.app)

    def test_healthz_and_metadata(self) -> None:
        r = self.client.get("/v1/healthz")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(
            data["contexts_loaded"],
            {"category": 0, "merchant": 0, "customer": 0, "trigger": 0},
        )

        m = self.client.get("/v1/metadata")
        self.assertEqual(m.status_code, 200)
        mdata = m.json()
        for k in ("team_name", "team_members", "model", "approach", "contact_email", "version", "submitted_at"):
            self.assertIn(k, mdata)

        demo = self.client.get("/demo")
        self.assertEqual(demo.status_code, 200)
        self.assertIn("Vera AI Challenge Bot", demo.text)

    def test_context_versioning_and_errors(self) -> None:
        # Invalid scope -> 400
        bad = self.client.post(
            "/v1/context",
            json={"scope": "unknown", "context_id": "x", "version": 1, "payload": {}, "delivered_at": "2026-04-26T10:00:00Z"},
        )
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(bad.json()["accepted"], False)

        # Store v2
        payload_v2 = {"slug": "dentists", "voice": {"tone": "peer_clinical"}}
        ok = self.client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 2, "payload": payload_v2, "delivered_at": "2026-04-26T10:00:00Z"},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertTrue(ok.json()["accepted"])

        # Same version (v2) -> idempotent no-op 200
        same = self.client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 2, "payload": {"slug": "changed"}, "delivered_at": "2026-04-26T10:01:00Z"},
        )
        self.assertEqual(same.status_code, 200)
        self.assertTrue(same.json()["accepted"])
        self.assertEqual(bot.store.get_context("category", "dentists")["slug"], "dentists")

        # Stale version (v1 < v2) -> 409
        stale = self.client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 1, "payload": payload_v2, "delivered_at": "2026-04-26T10:02:00Z"},
        )
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(stale.json()["reason"], "stale_version")
        self.assertEqual(stale.json()["current_version"], 2)

        # Higher version (v3 > v2) -> atomic replace 200
        v3 = self.client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 3, "payload": {"slug": "dentists", "updated": True}, "delivered_at": "2026-04-26T10:03:00Z"},
        )
        self.assertEqual(v3.status_code, 200)
        self.assertTrue(bot.store.get_context("category", "dentists")["updated"])

    def test_tick_and_suppression_and_reply(self) -> None:
        self.client.post(
            "/v1/context",
            json={
                "scope": "category",
                "context_id": "dentists",
                "version": 1,
                "delivered_at": "2026-04-26T10:00:00Z",
                "payload": {"slug": "dentists", "voice": {"tone": "peer_clinical", "vocab_taboo": ["guaranteed"]}},
            },
        )
        self.client.post(
            "/v1/context",
            json={
                "scope": "merchant",
                "context_id": "m_001",
                "version": 1,
                "delivered_at": "2026-04-26T10:00:00Z",
                "payload": {
                    "merchant_id": "m_001",
                    "category_slug": "dentists",
                    "identity": {"name": "Dr. Meera's Clinic", "owner_first_name": "Meera", "languages": ["en"]},
                    "performance": {"views": 2410, "calls": 18, "ctr": 0.021},
                },
            },
        )
        self.client.post(
            "/v1/context",
            json={
                "scope": "trigger",
                "context_id": "trg_001",
                "version": 1,
                "delivered_at": "2026-04-26T10:00:00Z",
                "payload": {
                    "id": "trg_001",
                    "scope": "merchant",
                    "kind": "research_digest",
                    "merchant_id": "m_001",
                    "customer_id": None,
                    "urgency": 2,
                    "suppression_key": "sup_001",
                    "expires_at": "2026-05-03T00:00:00Z",
                    "payload": {},
                },
            },
        )

        t1 = self.client.post(
            "/v1/tick",
            json={"now": "2026-04-26T10:30:00Z", "available_triggers": ["trg_001", "trg_unknown"]},
        )
        self.assertEqual(t1.status_code, 200)
        actions = t1.json()["actions"]
        self.assertEqual(len(actions), 1)
        conv_id = actions[0]["conversation_id"]

        # Second tick with same suppression key -> skipped
        t2 = self.client.post(
            "/v1/tick",
            json={"now": "2026-04-26T10:35:00Z", "available_triggers": ["trg_001"]},
        )
        self.assertEqual(t2.status_code, 200)
        self.assertEqual(t2.json()["actions"], [])

        # Reply -> yes -> send
        r1 = self.client.post(
            "/v1/reply",
            json={
                "conversation_id": conv_id,
                "merchant_id": "m_001",
                "from_role": "merchant",
                "message": "Yes, go ahead",
                "received_at": "2026-04-26T10:36:00Z",
                "turn_number": 2,
            },
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["action"], "send")

        # Teardown wipes state
        td = self.client.post("/v1/teardown")
        self.assertEqual(td.status_code, 200)
        self.assertEqual(
            self.client.get("/v1/healthz").json()["contexts_loaded"],
            {"category": 0, "merchant": 0, "customer": 0, "trigger": 0},
        )


if __name__ == "__main__":
    unittest.main()
