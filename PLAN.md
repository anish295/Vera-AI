# PLAN.md — magicpin "Vera AI Challenge" Engineering Plan

**Deadline:** 15 Dec 2026, 1:09 PM IST (Target submission: 12:30 PM IST)  
**Authority hierarchy:** Local folder files (`challenge-testing-brief.md` > `challenge-brief.md` > `examples/*` > `judge_simulator.py`) override prompt assumptions.

---

## 1. Required Deliverables

1. **Publicly hosted HTTP service** (FastAPI + Python 3.11, single instance with persistent SQLite + in-memory cache so state survives restarts and zero cold-sleep drops):
   - `GET /v1/healthz`
   - `GET /v1/metadata`
   - `POST /v1/context`
   - `POST /v1/tick`
   - `POST /v1/reply`
   - `POST /v1/teardown` (optional state wipe hook per `challenge-testing-brief.md` §11)
2. **Core Python modules** satisfying both HTTP evaluation and `challenge-brief.md` §7 module contracts:
   - `bot.py`: FastAPI `app` + `compose(category, merchant, trigger, customer=None) -> dict`
   - `composer.py`: Signal selection, LLM composition (`temperature=0`, input-hash cache), strict numeric/fact grounding validator, and deterministic rule-based fallback
   - `conversation_handlers.py`: Multi-turn `/v1/reply` state machine + `respond(...)` for auto-replies, intent handoffs, objections, hostile/off-topic messages, and anti-repetition
   - `storage.py`: Atomic versioned context store + conversation/suppression store (in-memory + SQLite write-through)
   - `submission.jsonl`: 30 composed messages for `dataset/expanded/test_pairs.json`
   - `tests/`: Unit + endpoint tests covering schema validation, idempotency, stale versions, suppression, unknown IDs, numeric grounding, and all conversation edge cases
   - `README.md`: Architecture (Mermaid), live URL, model choice, tradeoffs, signal-selection logic, endpoint examples, setup, tests, deployment, measured scores, limitations, next steps

---

## 2. Exact API Schemas & Status Codes

### 2.1 `GET /v1/healthz`
- **200 OK**:
```json
{
  "status": "ok",
  "uptime_seconds": 3600,
  "contexts_loaded": { "category": 5, "merchant": 50, "customer": 200, "trigger": 100 }
}
```
- Constraint: Must respond in < 2s. Three consecutive non-200 responses disqualify the bot.

### 2.2 `GET /v1/metadata`
- **200 OK**:
```json
{
  "team_name": "Vera-AI-Anish",
  "team_members": ["Anish"],
  "model": "configured-model-plus-deterministic-fallback",
  "approach": "4-context signal selector + grounded deterministic LLM composer + rule-based fallback + stateful reply router",
  "contact_email": "K.anish9461@gmail.com",
  "version": "1.0.0",
  "submitted_at": "2026-12-15T06:00:00Z"
}
```

### 2.3 `POST /v1/context`
- **Request**:
```json
{
  "scope": "category" | "merchant" | "customer" | "trigger",
  "context_id": "string",
  "version": 1,
  "payload": { "...": "..." },
  "delivered_at": "ISO-8601 string"
}
```
- **Behavior**:
  - Invalid `scope`, missing/empty `context_id`, `version < 1`, or malformed JSON/body -> **400 Bad Request**:
    `{ "accepted": false, "reason": "invalid_scope" | "invalid_payload", "details": "..." }`
  - Same `(scope, context_id)` and `version == current_version` -> **200 OK** (idempotent no-op, state unchanged):
    `{ "accepted": true, "ack_id": "ack_<context_id>_v<version>", "stored_at": "..." }`
  - `version < current_version` -> **409 Conflict** (stale version):
    `{ "accepted": false, "reason": "stale_version", "current_version": <int> }`
  - `version > current_version` (or new) -> atomic replacement, **200 OK**:
    `{ "accepted": true, "ack_id": "ack_<context_id>_v<version>", "stored_at": "..." }`
- **Size limit**: <= 500 KB per payload.

### 2.4 `POST /v1/tick`
- **Request**: `{ "now": "ISO-8601", "available_triggers": ["trg_id", ...] }`
- **Response (200 OK)** (<= 20 actions per tick, at most 1 action per `(merchant_id, conversation_id)`):
```json
{
  "actions": [
    {
      "conversation_id": "conv_<short_unique>",
      "merchant_id": "m_...",
      "customer_id": null,
      "send_as": "vera" | "merchant_on_behalf",
      "trigger_id": "trg_...",
      "template_name": "vera_<kind>_v1",
      "template_params": ["param1", "param2"],
      "body": "Message text with NO URLs",
      "cta": "binary_yes_no" | "binary_confirm_cancel" | "open_ended" | "multi_choice_slot" | "none",
      "suppression_key": "string",
      "rationale": "Concise grounded rationale matching output"
    }
  ]
}
```
- **Suppression / Restraint rules**:
  - Skip unknown triggers/merchants/categories or missing customer when `scope == "customer"`.
  - Skip expired triggers (`expires_at < now`).
  - Skip already-triggered `suppression_key` or already-processed `trigger_id`.
  - Skip merchants/customers who opted out / issued STOP / went hostile.
  - Skip customer triggers where `consent.scope` is empty, `preferences.reminder_opt_in` is `false`, `preferences.channel == "none_recorded"`, or `identity.phone_redacted` is `null` (e.g., anonymous walk-ins).
  - Cap at 20 actions per tick, ranked by urgency + actionability, and avoid sending >1 Vera-to-merchant proactive nudge to the same merchant in a single tick.
  - Hard latency budget: respond well within 30s (use bounded concurrency + per-call LLM timeout + instant fallback).

### 2.5 `POST /v1/reply`
- **Request**:
```json
{
  "conversation_id": "string",
  "merchant_id": "string | null",
  "customer_id": "string | null",
  "from_role": "merchant" | "customer",
  "message": "string",
  "received_at": "ISO-8601",
  "turn_number": 2
}
```
- **Response (200 OK)**:
  - `send`: `{ "action": "send", "body": "...", "cta": "...", "rationale": "..." }`
  - `wait`: `{ "action": "wait", "wait_seconds": <int>, "rationale": "..." }`
  - `end`: `{ "action": "end", "rationale": "..." }`
- **Routing rules**:
  1. **Opt-out / Hostile / Stop** -> immediate `"end"`, suppress future proactive sends for this conversation/merchant (`"stop"`, `"not interested"`, `"unsubscribe"`, abuse).
  2. **Auto-reply detection** -> normalize text + match canned WA Business patterns (`"thank you for contacting"`, `"automated assistant"`, `"will respond shortly"`, `"away"`, verbatim repeats):
     - 1st auto-reply in thread (and first recent for merchant): brief owner-flagging `"send"` (`Reply 'Yes'...`) OR `"wait"`
     - 2nd consecutive auto-reply (same `conversation_id` OR same `(merchant_id, normalized_auto_msg)`): `"wait"` (`wait_seconds: 86400`)
     - 3rd+ consecutive auto-reply: `"end"`
  3. **Explicit intent ("yes", "let's do it", "go ahead", "ok please update", "confirm")** -> immediately switch to ACTION mode (deliver draft/confirmation/next concrete step; NEVER ask another qualifying question!).
  4. **Objections / "busy/later"** -> empathize briefly + low-friction micro-option or `"wait"` (`1800`–`14400`s).
  5. **Off-topic / Curveball (e.g., GST filing)** -> politely decline out-of-scope ask + pivot directly back to the active trigger/offer.
  6. **Anti-repetition** -> never emit a `body` identical (or normalized-identical) to any prior bot message in the same `conversation_id`.

### 2.6 `POST /v1/teardown`
- Clears stored contexts, conversations, and suppression logs; returns `{ "wiped": true }`.

---

## 3. Scoring Rubric & Penalties

### 5 Dimensions (0–10 each, Total = 50)
1. **Specificity (0–10)**: Verifiable numbers, dates, prices, source citations (`JIDA Oct 2026, p.14`, batch IDs), peer stats from contexts. Zero invented data.
2. **Category fit (0–10)**: Clinical/peer for dentists (`Dr.` prefix), trustworthy/precise for pharmacies, operator-to-operator for restaurants, energetic/coaching for gyms, warm-practical for salons. Use `vocab_allowed`, strictly exclude `vocab_taboo`.
3. **Merchant fit (0–10)**: Owner first name (`Dr. Meera`, `Suresh`, `Karthik`), exact merchant performance/offers/signals/review themes, and language preference (`en`, `hi-en mix`, `te-en mix`, `kn-en mix`, `ta-en mix`, `hi`).
4. **Trigger relevance / Decision quality (0–10)**: Explicit "why now" anchored in the trigger payload + smart interpretation (e.g., Saturday IPL contrarian advice, seasonal dip reframe) + restraint when appropriate.
5. **Engagement compulsion (0–10)**: Compulsion levers (curiosity, loss aversion, social proof, effort externalization, reciprocity, asking the merchant) + ONE crisp low-effort CTA at the end.

### Bonuses & Operational Penalties
- **Adaptive context bonus**: Up to +5/dimension for incorporating mid-test `digest` updates, updated `performance` snapshots, new `triggers`, and mid-test `customer` pushes.
- **Phase 4 Replay (top 10)**: Up to +30 across Auto-reply hell, Intent transition, Hostile/off-topic.
- **Penalties**:
  - 3× consecutive `/v1/healthz` failure -> `-10` & disqualification
  - `/v1/tick` or `/v1/reply` timeout (>30s) -> `-1` per timeout
  - Malformed JSON / missing fields / empty `send` body -> `-2`
  - Verbatim repeated body in same conversation -> `-2` per repeat
  - **URL in body -> `-3` per URL** (Meta rejection)
  - Fabricated numbers/data not in context -> `-2` + dimension score cap at 5
  - Internal jargon exposed (e.g., `lapsed_soft`, `ctr_below_peer_median`, `placeholder`) -> `-1`

---

## 4. Document Conflicts & Resolutions

| # | Conflict | Sources | Resolution |
|---|---|---|---|
| 1 | `POST /v1/context` on **same** `(context_id, version)` | `challenge-testing-brief.md` §2.1 ("idempotent... same version is a no-op", 409 only when we already have a higher version) + User Prompt ("same version is a no-op") vs §7 skeleton (`cur["version"] >= body.version` returning 200 `{accepted: false}`) vs `examples/api-call-examples.md` Ex 1.5 (409 on same v1). | Key by `(scope, context_id)`: `==` returns **200** `{accepted: true, ...}` as idempotent no-op; `<` (strictly stale) returns **409** `{accepted: false, reason: "stale_version", current_version}`; `>` replaces atomically and returns **200**. |
| 2 | `POST /v1/context` malformed input status code | `challenge-testing-brief.md` §2.1 specifies **400** `{accepted: false, reason: "invalid_scope", details: "..."}`, whereas FastAPI defaults to **422**. | Override validation / `RequestValidationError` on `/v1/context` to return **400** with `{accepted: false, reason, details}`. |
| 3 | URLs in message body | `challenge-brief.md` §5 ("URLs — allowed when they add clear value") vs `examples/api-call-examples.md` Ex F.4 ("Hard fail — Meta would reject. Penalty: -3 per URL"). | **Never emit URLs** in any composed message body; enforce via prompt + post-generation validator. |
| 4 | Voice taboo key & customer preference schema | `challenge-testing-brief.md` §3.1 uses `"taboos"` while `dataset/categories/*.json` and `judge_simulator.py` use `"vocab_taboo"`. `generate_dataset.py` omits `preferred_slots` and uses `placeholder: true` in generated trigger payloads. | Read both `"vocab_taboo"` and `"taboos"`. When `trigger.payload` has `"placeholder": true` or minimal fields, never expose `"placeholder"` and ground facts directly in `category`, `merchant`, and `customer` contexts. |
| 5 | Rubric dimension #4 naming | `challenge-brief.md` §8 calls it `Trigger relevance`; `judge_simulator.py` uses `decision_quality` in JSON and `TRIGGER RELEVANCE` in prompt header. | Satisfy both: tie "why now" directly to trigger + apply domain judgment. |
| 6 | Auto-reply test in `judge_simulator.py` vs Replay spec | `examples/api-call-examples.md` Ex 4.1 reuses the same `conversation_id` across 4 turns, while `judge_simulator.py` `_auto_reply` uses `conv_auto_1`..`conv_auto_4` across 4 turns for the same `merchant_id`. | Track consecutive auto-replies per `conversation_id` **and** recent identical auto-reply streaks per `merchant_id` (reset on any non-auto-reply), so both same-conv and cross-conv auto-reply loops escalate `send -> wait -> end`. |
| 7 | Deliverables (`submission.jsonl` / `bot.py` / HTTP API) | `challenge-brief.md` §7 defines `compose()` + `submission.jsonl` (30 pairs); `challenge-testing-brief.md` defines the 5-endpoint FastAPI server. | Implement both cleanly: `bot.py` exports `app` AND `compose()`; `conversation_handlers.py` exports `respond()`; generate `submission.jsonl` from `test_pairs.json`. |

---

## 5. Phased Execution Timeline

- **Phase 1 (Done by 11:22 IST)**: Read all files, write `PLAN.md`.
- **Phase 2 (Target 11:40 IST)**: Initialize `.gitignore`, build & test FastAPI skeleton with SQLite-backed versioned context store, deploy publicly on a non-sleeping single-instance host. Ask user for LLM API key + hosting login/confirmation + git push permission for challenge files.
- **Phase 3 (11:40–12:05 IST)**: Build `composer.py` (signal selector, category voice engine, deterministic LLM + cache + numeric/URL/taboo/jargon validator + rich rule-based fallback for all trigger kinds including unseen/placeholder triggers).
- **Phase 4 (12:05–12:18 IST)**: Build `conversation_handlers.py` handling auto-replies, explicit intent handoffs, objections, opt-outs/hostility, off-topic pivots, and anti-repetition.
- **Phase 5 (12:18–12:35 IST)**: Write unit + endpoint tests, generate expanded dataset (`generate_dataset.py`), generate `submission.jsonl`, run `judge_simulator.py` locally and against deployed URL, diagnose & strengthen weakest rubric dimension.
- **Phase 6 (12:35–12:55 IST)**: Add structured non-PII logging, `Dockerfile`, GitHub Actions test workflow, version comparison eval script, demo status page, final `README.md`, and live curl verification across all 5 endpoints.
