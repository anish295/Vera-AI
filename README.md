# Vera AI Challenge Bot

**A stateful, context-grounded WhatsApp engagement engine for local Indian merchants and their customers.**

- **Live Public URL (Render):** Deploy from this private repo using [`render.yaml`](render.yaml) (takes ~2 min; URL format `https://vera-ai-challenge-bot.onrender.com`). *Note: Temporary local tunnel testing was disabled per submission setup so production runs exclusively on Render.*
- **What it does:** Exposes the 5 challenge HTTP endpoints (`/v1/healthz`, `/v1/metadata`, `/v1/context`, `/v1/tick`, `/v1/reply` plus `/v1/teardown` and `/demo`), stores atomic versioned contexts across `category`, `merchant`, `customer`, and `trigger`, selects the strongest factual signal per trigger, composes grounded WhatsApp copy (`send_as`: `vera` or `merchant_on_behalf`), and routes multi-turn replies (`send` / `wait` / `end`).
- **Approach:** A **4-stage grounded pipeline** instead of a raw single LLM prompt:
  1. **Eligibility & restraint filter** (checks expiry, `suppression_key`, merchant/customer opt-outs, customer consent/channel, and 20-action tick cap).
  2. **Strongest-signal selector** ([`grounding.py`](grounding.py)) picks the single highest-impact verifiable anchor before any copy is written.
  3. **Deterministic LLM + grounding validator** ([`composer.py`](composer.py)) generates copy at `temperature=0`, caches by SHA-256 input hash, and rejects any output with ungrounded numbers, URLs, category taboos, double prefixes (`Dr. Dr.`), or internal jargon.
  4. **Rule-based fallback & stateful reply router** ([`conversation_handlers.py`](conversation_handlers.py)) guarantees <30s responses and 0% downtime even if the LLM hits 429 rate limits or fails.
- **Model choice:** Primary `groq:openai/gpt-oss-120b` with 429/5xx cascade to `qwen/qwen3.8-27b` and `openai/gpt-oss-20b`, backed by a zero-latency deterministic rule composer. Chosen for sub-2s response speed on Groq and provider-agnostic HTTP support (`gemini`, `openai`, `anthropic`, `deepseek`, `openrouter` via env vars).
- **Tradeoffs:**
  - *Strict numeric grounding over creative embellishment:* Rejecting ungrounded numbers forced fallback when the LLM rounded `₹299` to `₹249` or invented bulk pricing (`₹4,470`), trading slight phrasing variety for zero fabrication penalties.
  - *Groq free-tier TPM limits (8,000 TPM / 100 req per model):* Prompt compaction + `VERA_TICK_CONCURRENCY=3` + multi-model cascade + rule fallback keeps 20-action ticks at `13.86s` instead of stalling or failing on 429s.
  - *Single instance + SQLite write-through:* Avoids cross-worker state drift during evaluation without needing Redis/Postgres; assumes 1 Uvicorn worker (`--workers 1`).

---

## Architecture

```mermaid
flowchart LR
    Judge["Judge Harness / Client"] -->|"POST /v1/context"| Store["StateStore (RAM + SQLite)"]
    Judge -->|"POST /v1/tick"| Filter["Eligibility, Consent & Suppression Filter"]
    Store --> Filter
    Filter -->|"Top <= 20 triggers"| Selector["Strongest Signal Selector"]
    Selector --> Cache{"SHA-256 Cache Hit?"}
    Cache -->|Yes| Out["Tick Actions"]
    Cache -->|No| LLM["Groq LLM (temp=0) + Cascade"]
    LLM --> Validator{"Grounding Validator"}
    Validator -->|Pass| Out
    Validator -->|"Fail / 429 / Timeout"| Fallback["Deterministic Rule Composer"]
    Fallback --> Out
    Judge -->|"POST /v1/reply"| Router["Reply State Router"]
    Store --> Router
    Router -->|"send / wait / end"| Judge
```

---

## Signal-Selection Logic

Implemented in `select_strongest_signal()` inside [`grounding.py`](grounding.py):

1. **Scope & consent guard:** Customer-scoped triggers require non-null `phone_redacted`, `channel != "none_recorded"`, `reminder_opt_in != false`, and non-empty `consent.scope` (`send_as="merchant_on_behalf"`). Merchant-scoped triggers limit to 1 Vera proactive send per merchant per tick (`send_as="vera"`).
2. **Adaptive digest resolution:** Matches `payload.top_item` / `top_item_id` / `digest_item_id` / `alert_id` first, then scores keywords (excluding generic trigger words) and reverse-scans `category.digest` so newly injected digest versions take priority.
3. **Strongest-signal priority:**
   - Explicit trigger event data (`affected_batches`, `deadline_iso`, `is_weeknight` IPL dynamics, `available_slots`, `molecule_list`, `competitor_name`, `review_themes`).
   - Merchant-derived cohort/metric anchor matching the trigger (`high_risk_adult_count`, `chronic_rx_count`, `delta_7d`, `ctr` vs `peer_stats.avg_ctr`, `total_active_members`, active `merchant.offers`, and `conversation_history` for `active_planning_intent`).
   - Placeholder / unseen trigger fallback: extracts real merchant performance metrics, subscription expiry urgency, and category catalog suggestions (never suggesting delivery offers when `delivery_not_set_up` is flagged, and never fabricating offers on customer-facing messages when `merchant.offers` is empty).
4. **Grounding validator (`validate_message`):** Extracts all numbers from scoped category, merchant, trigger, and customer JSONs (including percentage expansions like `0.030 -> 3.0`) and rejects any ungrounded numeric token, URL, `vocab_taboo` phrase, `Dr. Dr.` prefix, or internal tag (`lapsed_soft`, `placeholder`, `loss aversion`).

---

## API Endpoints & Examples

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/healthz` | `GET` | Uptime and live loaded context counts (`category`, `merchant`, `customer`, `trigger`) |
| `/v1/metadata` | `GET` | Team identity, active model configuration, approach summary, version |
| `/v1/context` | `POST` | Versioned atomic context store (`200` on new/higher/same-version no-op, `409` on stale, `400` on malformed or `>500KB`) |
| `/v1/tick` | `POST` | Evaluates active triggers, filters expired/suppressed/unconsented, returns up to 20 actions |
| `/v1/reply` | `POST` | Stateful handler returning `send`, `wait`, or `end` |
| `/v1/teardown` | `POST` | Clears in-memory and SQLite state |
| `/demo` | `GET` | Minimal HTML status and endpoint check page |

```bash
# 1. Health & Metadata
curl -s http://localhost:8080/v1/healthz
curl -s http://localhost:8080/v1/metadata

# 2. Push Context (category / merchant / customer / trigger)
curl -s -X POST http://localhost:8080/v1/context -H "Content-Type: application/json" \
  -d '{"scope":"category","context_id":"dentists","version":1,"delivered_at":"2026-04-26T10:00:00Z","payload":{"slug":"dentists","voice":{"tone":"peer_clinical"}}}'

# 3. Trigger Tick
curl -s -X POST http://localhost:8080/v1/tick -H "Content-Type: application/json" \
  -d '{"now":"2026-12-15T06:15:00Z","available_triggers":["t_curl"]}'

# 4. Handle Reply
curl -s -X POST http://localhost:8080/v1/reply -H "Content-Type: application/json" \
  -d '{"conversation_id":"conv_m_curl_t_curl","merchant_id":"m_curl","from_role":"merchant","message":"Yes, go ahead","received_at":"2026-12-15T06:16:00Z","turn_number":2}'
```

---

## Setup & Tests

```bash
pip install -r requirements.txt
cp .env.example .env   # add LLM_PROVIDER and LLM_API_KEY
uvicorn bot:app --host 0.0.0.0 --port 8080 --workers 1
```

Run the unit and endpoint test suite:

```bash
python -m unittest discover -s tests -v
```

Tested cleanly without challenge briefs, dataset files, or `judge_simulator.py`:
- **8/8 unit & endpoint tests pass** (`tests/test_skeleton.py`, `tests/test_composer_and_reply.py`), covering malformed payloads (`400`), oversized contexts (`400`), idempotent same-version (`200`), stale version (`409`), consent filtering, 20-action tick cap, grounding rejections, auto-reply `send -> wait -> end`, intent transition to action mode, off-topic GST redirect, objections, hostile `end` + suppression, and `/demo`.
- **Isolated boot verification:** Copying only the 8 runtime files listed in [`Dockerfile`](Dockerfile) into a clean directory without briefs/dataset/simulator passed all 5 endpoints cleanly. *(Note: local `docker build` could not run here because the Windows Docker Desktop daemon was not started; CI workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `unittest` + `docker build` on GitHub Actions.)*

---

## Render Deployment (`render.yaml`)

[`render.yaml`](render.yaml) configures a single-instance Docker web service (`numInstances: 1`, `healthCheckPath: /v1/healthz`, `PORT=8080`).

### `VERA_DB_PATH` by Render Plan
- **Free plan (default in `render.yaml`):** Persistent disks are unsupported on Render Free; set `VERA_DB_PATH=/tmp/vera_state.db`. Note that Render Free spins down after 15 min of zero traffic (keep `Starter` if uninterrupted pre-warmup availability is required).
- **Starter plan (\$7/mo — recommended for zero sleep):** Switch plan to **Starter** in Render Dashboard -> Settings, optionally attach a Render Disk mounted at `/data`, and set `VERA_DB_PATH=/data/vera_state.db`. [`storage.py`](storage.py) automatically falls back to `/tmp/vera_state.db` if `/data` is not mounted.

---

## Measured Results

All scores below were measured locally using the challenge `judge_simulator.py` LLM judge (`openai/gpt-oss-20b` with paced calls to avoid Groq TPM 429s) across 15 pairs covering all 15 trigger kinds (`T01, T03, ..., T29`) from the expanded dataset:

| Run | Mode | Specificity | Category Fit | Merchant Fit | Decision Quality | Engagement | Avg Total (/50) | Validator Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fallback_v2` | Rule-based only | 6.27 | 7.07 | 6.53 | 6.53 | 7.07 | **33.47** | 2 |
| `fallback_v3` | Upgraded rule-based | 7.13 | 8.13 | 8.60 | 7.80 | 7.87 | **39.53** | 0 |
| `groq_v3` | Pre-fix LLM + fallback | 6.00 | 7.93 | 7.87 | 7.20 | 7.07 | **36.07** | 0 |
| `groq_v4` | Scoped prompt + cascade | 6.93 | 8.40 | 8.00 | 7.80 | 8.20 | **39.33** | 0 |

- **`judge_simulator.py --scenario all`:** `warmup` **PASS**, `auto_reply` **PASS** (`send` -> `wait 86400s` -> `end`), `intent` **PASS** (immediate action mode), `hostile` **PASS** (`end`).
- **`judge_simulator.py --scenario phase2_short`:** **38/50** in `2,590ms` (`S=8, C=9, M=5, D=8, E=8`).
- **20-action `/v1/tick` latency benchmark:** **20 actions returned in `13.86s`** (`HTTP 200`, 255 base contexts + 24 triggers loaded).

---

## Limitations & Next Steps

- **Groq free-tier rate limits (8,000 TPM / 100 requests per model):** High-burst ticks fall back cleanly to the deterministic rule engine once model quotas saturate; switching `LLM_PROVIDER` to a higher-tier key (`openai`, `gemini`, `anthropic`, or paid Groq) eliminates 429 cascades.
- **Single-instance storage:** SQLite write-through assumes 1 process (`--workers 1`). Horizontal scaling would require swapping `StateStore` in [`storage.py`](storage.py) to Redis/PostgreSQL.
- **Local Docker daemon & Render URL pending user action:** Docker build on the local Windows host was not executed because Docker Desktop daemon was offline; deploy via Render Blueprint to activate the live HTTPS endpoint.
