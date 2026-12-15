"""Thread-safe in-memory state store with SQLite write-through persistence."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from typing import Any, Literal

logger = logging.getLogger("vera.storage")

VALID_SCOPES = ("category", "merchant", "customer", "trigger")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _resolve_writable_db_path(requested_path: str) -> str:
    """Use requested SQLite path if writable, else fall back cleanly to temp storage."""
    if requested_path == ":memory:":
        return requested_path
    candidates = [requested_path, os.path.join(tempfile.gettempdir(), "vera_state.db")]
    for candidate in candidates:
        try:
            parent = os.path.dirname(os.path.abspath(candidate))
            if parent:
                os.makedirs(parent, exist_ok=True)
            test_conn = sqlite3.connect(candidate, check_same_thread=False)
            test_conn.close()
            if candidate != requested_path:
                logger.warning("Requested VERA_DB_PATH=%s unavailable; using %s", requested_path, candidate)
            return candidate
        except Exception as exc:
            logger.warning("Cannot open SQLite path %s: %s", candidate, exc)
    return ":memory:"


class StateStore:
    """Stores contexts, conversations, suppressions, opt-outs, and compose cache."""

    def __init__(self, db_path: str = "./vera_state.db") -> None:
        self._lock = threading.RLock()
        self._db_path = _resolve_writable_db_path(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")

        self._contexts: dict[tuple[str, str], dict[str, Any]] = {}
        self._conversations: dict[str, list[dict[str, Any]]] = {}
        self._conv_meta: dict[str, dict[str, Any]] = {}
        self._suppressions: dict[str, dict[str, Any]] = {}
        self._opt_outs: dict[str, dict[str, Any]] = {}
        self._merchant_auto_streak: dict[str, dict[str, Any]] = {}
        self._compose_cache: dict[str, dict[str, Any]] = {}

        self._init_schema()
        self._load_from_db()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contexts (
                    scope TEXT NOT NULL,
                    context_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    delivered_at TEXT NOT NULL,
                    stored_at TEXT NOT NULL,
                    PRIMARY KEY (scope, context_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    meta_json TEXT NOT NULL,
                    turns_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS suppressions (
                    suppression_key TEXT PRIMARY KEY,
                    info_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS opt_outs (
                    entity_key TEXT PRIMARY KEY,
                    info_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS compose_cache (
                    input_hash TEXT PRIMARY KEY,
                    result_json TEXT NOT NULL
                )
                """
            )

    def _load_from_db(self) -> None:
        with self._lock:
            for scope, cid, version, payload_json, delivered_at, stored_at in self._conn.execute(
                "SELECT scope, context_id, version, payload_json, delivered_at, stored_at FROM contexts"
            ):
                self._contexts[(scope, cid)] = {
                    "version": version,
                    "payload": json.loads(payload_json),
                    "delivered_at": delivered_at,
                    "stored_at": stored_at,
                }
            for conv_id, meta_json, turns_json in self._conn.execute(
                "SELECT conversation_id, meta_json, turns_json FROM conversations"
            ):
                self._conv_meta[conv_id] = json.loads(meta_json)
                self._conversations[conv_id] = json.loads(turns_json)
            for key, info_json in self._conn.execute(
                "SELECT suppression_key, info_json FROM suppressions"
            ):
                self._suppressions[key] = json.loads(info_json)
            for entity_key, info_json in self._conn.execute(
                "SELECT entity_key, info_json FROM opt_outs"
            ):
                self._opt_outs[entity_key] = json.loads(info_json)
            for input_hash, result_json in self._conn.execute(
                "SELECT input_hash, result_json FROM compose_cache"
            ):
                self._compose_cache[input_hash] = json.loads(result_json)

    def upsert_context(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: dict[str, Any],
        delivered_at: str,
    ) -> tuple[Literal["stored", "noop", "stale"], int, str]:
        """Atomically insert or replace context if version is strictly higher."""
        with self._lock:
            key = (scope, context_id)
            cur = self._contexts.get(key)
            if cur is not None:
                if version == cur["version"]:
                    return ("noop", cur["version"], cur["stored_at"])
                if version < cur["version"]:
                    return ("stale", cur["version"], cur["stored_at"])

            stored_at = utc_now_iso()
            record = {
                "version": version,
                "payload": payload,
                "delivered_at": delivered_at,
                "stored_at": stored_at,
            }
            payload_json = json.dumps(payload, ensure_ascii=False)
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO contexts (scope, context_id, version, payload_json, delivered_at, stored_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope, context_id) DO UPDATE SET
                        version=excluded.version,
                        payload_json=excluded.payload_json,
                        delivered_at=excluded.delivered_at,
                        stored_at=excluded.stored_at
                    """,
                    (scope, context_id, version, payload_json, delivered_at, stored_at),
                )
            self._contexts[key] = record
            return ("stored", version, stored_at)

    def get_context(self, scope: str, context_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._contexts.get((scope, context_id))
            return rec["payload"] if rec else None

    def get_context_record(self, scope: str, context_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._contexts.get((scope, context_id))
            return dict(rec) if rec else None

    def get_context_version(self, scope: str, context_id: str) -> int | None:
        with self._lock:
            rec = self._contexts.get((scope, context_id))
            return rec["version"] if rec else None

    def get_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in VALID_SCOPES}
        with self._lock:
            for scope, _ in self._contexts:
                if scope in counts:
                    counts[scope] += 1
        return counts

    def has_conversation(self, conversation_id: str) -> bool:
        with self._lock:
            return conversation_id in self._conversations

    def get_conversation(self, conversation_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        with self._lock:
            meta = dict(self._conv_meta.get(conversation_id, {}))
            turns = list(self._conversations.get(conversation_id, []))
            return meta, turns

    def save_conversation_turn(
        self,
        conversation_id: str,
        turn: dict[str, Any],
        meta_updates: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            turns = self._conversations.setdefault(conversation_id, [])
            turns.append(turn)
            meta = self._conv_meta.setdefault(conversation_id, {})
            if meta_updates:
                meta.update(meta_updates)
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO conversations (conversation_id, meta_json, turns_json)
                    VALUES (?, ?, ?)
                    ON CONFLICT(conversation_id) DO UPDATE SET
                        meta_json=excluded.meta_json,
                        turns_json=excluded.turns_json
                    """,
                    (
                        conversation_id,
                        json.dumps(meta, ensure_ascii=False),
                        json.dumps(turns, ensure_ascii=False),
                    ),
                )

    def is_suppressed(self, suppression_key: str) -> bool:
        if not suppression_key:
            return False
        with self._lock:
            return suppression_key in self._suppressions

    def mark_suppressed(self, suppression_key: str, info: dict[str, Any]) -> None:
        if not suppression_key:
            return
        with self._lock:
            self._suppressions[suppression_key] = info
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO suppressions (suppression_key, info_json)
                    VALUES (?, ?)
                    ON CONFLICT(suppression_key) DO UPDATE SET info_json=excluded.info_json
                    """,
                    (suppression_key, json.dumps(info, ensure_ascii=False)),
                )

    def is_opted_out(self, entity_key: str) -> bool:
        with self._lock:
            return entity_key in self._opt_outs

    def mark_opted_out(self, entity_key: str, reason: str) -> None:
        with self._lock:
            info = {"reason": reason, "marked_at": utc_now_iso()}
            self._opt_outs[entity_key] = info
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO opt_outs (entity_key, info_json)
                    VALUES (?, ?)
                    ON CONFLICT(entity_key) DO UPDATE SET info_json=excluded.info_json
                    """,
                    (entity_key, json.dumps(info, ensure_ascii=False)),
                )

    def record_merchant_auto_reply(self, merchant_id: str, normalized_msg: str) -> int:
        with self._lock:
            cur = self._merchant_auto_streak.get(merchant_id)
            if cur and cur.get("normalized_msg") == normalized_msg:
                count = cur.get("count", 0) + 1
            else:
                count = 1
            self._merchant_auto_streak[merchant_id] = {
                "normalized_msg": normalized_msg,
                "count": count,
                "updated_at": utc_now_iso(),
            }
            return count

    def reset_merchant_auto_reply(self, merchant_id: str) -> None:
        with self._lock:
            self._merchant_auto_streak.pop(merchant_id, None)

    def get_cached_composition(self, input_hash: str) -> dict[str, Any] | None:
        with self._lock:
            cached = self._compose_cache.get(input_hash)
            return dict(cached) if cached else None

    def set_cached_composition(self, input_hash: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._compose_cache[input_hash] = dict(result)
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO compose_cache (input_hash, result_json)
                    VALUES (?, ?)
                    ON CONFLICT(input_hash) DO UPDATE SET result_json=excluded.result_json
                    """,
                    (input_hash, json.dumps(result, ensure_ascii=False)),
                )

    def clear_all(self) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM contexts")
                self._conn.execute("DELETE FROM conversations")
                self._conn.execute("DELETE FROM suppressions")
                self._conn.execute("DELETE FROM opt_outs")
                self._conn.execute("DELETE FROM compose_cache")
            self._contexts.clear()
            self._conversations.clear()
            self._conv_meta.clear()
            self._suppressions.clear()
            self._opt_outs.clear()
            self._merchant_auto_streak.clear()
            self._compose_cache.clear()
