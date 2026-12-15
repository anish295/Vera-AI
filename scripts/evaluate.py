"""Evaluate bot versions on expanded test_pairs.json and compare scorecards."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib import request as urlrequest

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(dotenv_path=ROOT / ".env")

_opener = urlrequest.build_opener()
_opener.addheaders = [("User-Agent", "curl/8.5.0")]
urlrequest.install_opener(_opener)

import bot  # noqa: E402
import composer  # noqa: E402
import grounding  # noqa: E402
import judge_simulator  # noqa: E402


def load_expanded(expanded_dir: Path) -> tuple[dict, dict, dict, dict, list[dict]]:
    cats = {json.load(open(f))["slug"]: json.load(open(f)) for f in (expanded_dir / "categories").glob("*.json")}
    merchants = {}
    for f in (expanded_dir / "merchants").glob("*.json"):
        m = json.load(open(f))
        merchants[m["merchant_id"]] = m
    customers = {}
    for f in (expanded_dir / "customers").glob("*.json"):
        c = json.load(open(f))
        customers[c["customer_id"]] = c
    triggers = {}
    for f in (expanded_dir / "triggers").glob("*.json"):
        t = json.load(open(f))
        triggers[t["id"]] = t
    pairs = json.load(open(expanded_dir / "test_pairs.json"))["pairs"]
    return cats, merchants, customers, triggers, pairs


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Vera composer across 30 canonical pairs and compare runs")
    parser.add_argument("--expanded-dir", default=str(ROOT / "dataset" / "expanded"))
    parser.add_argument("--label", default="current")
    parser.add_argument("--mode", choices=["configured", "fallback_only"], default="configured")
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_LLM_MODEL", "qwen/qwen3.8-27b"))
    parser.add_argument("--limit", type=int, default=30, help="Number of pairs to process")
    parser.add_argument("--score-limit", type=int, default=15, help="Max pairs to send to LLM judge (to preserve API quota)")
    parser.add_argument("--sleep", type=float, default=4.5, help="Pace LLM judge calls to respect TPM limits")
    parser.add_argument("--write-submission", action="store_true")
    parser.add_argument("--compare", default="", help="Path to baseline JSON report to compare against")
    args = parser.parse_args()

    if args.mode == "fallback_only":
        os.environ["LLM_PROVIDER"] = "none"

    cats, merchants, customers, triggers, pairs = load_expanded(Path(args.expanded_dir))
    pairs = pairs[: args.limit]

    provider = judge_simulator.GroqProvider(os.getenv("LLM_API_KEY", ""), args.judge_model)
    scorer = judge_simulator.LLMScorer(provider, None)

    results = []
    submission_lines = []
    totals = {"specificity": 0, "category_fit": 0, "merchant_fit": 0, "decision_quality": 0, "engagement_compulsion": 0, "total": 0}
    validator_failures = 0

    score_indices = set(range(0, len(pairs), max(1, len(pairs) // max(1, args.score_limit)))) if args.score_limit < len(pairs) else set(range(len(pairs)))

    for idx, pair in enumerate(pairs):
        trg = triggers[pair["trigger_id"]]
        m = merchants[pair["merchant_id"]]
        cat = cats[m["category_slug"]]
        cust = customers.get(pair["customer_id"]) if pair.get("customer_id") else None

        t0 = time.time()
        composed = bot.compose(cat, m, trg, cust)
        lat_ms = round((time.time() - t0) * 1000, 1)

        ok, errs = grounding.validate_message(
            composed["body"], composed["cta"], composed["rationale"], cat, m, trg, cust
        )
        if not ok:
            validator_failures += 1

        submission_lines.append(
            {
                "test_id": pair["test_id"],
                "body": composed["body"],
                "cta": composed["cta"],
                "send_as": composed["send_as"],
                "suppression_key": composed["suppression_key"],
                "rationale": composed["rationale"],
            }
        )

        if idx not in score_indices:
            continue

        action_obj = {
            "body": composed["body"],
            "cta": composed["cta"],
            "send_as": composed["send_as"],
        }
        score = scorer.score(action_obj, cat, m, trg, cust)
        row = {
            "test_id": pair["test_id"],
            "trigger_kind": trg["kind"],
            "category": cat["slug"],
            "send_as": composed["send_as"],
            "latency_ms": lat_ms,
            "validator_ok": ok,
            "validator_errors": errs,
            "specificity": score.specificity,
            "category_fit": score.category_fit,
            "merchant_fit": score.merchant_fit,
            "decision_quality": score.decision_quality,
            "engagement_compulsion": score.engagement_compulsion,
            "total": score.total,
            "hint": score.hint,
        }
        results.append(row)
        for k in totals:
            totals[k] += row[k]
        print(
            f"[{pair['test_id']}] {trg['kind']:24} {cat['slug']:11} "
            f"S={score.specificity} C={score.category_fit} M={score.merchant_fit} "
            f"D={score.decision_quality} E={score.engagement_compulsion} => {score.total}/50 ({lat_ms}ms)"
        )
        if args.sleep > 0:
            time.sleep(args.sleep)

    n = max(1, len(results))
    summary = {
        "label": args.label,
        "mode": args.mode,
        "count": len(results),
        "validator_failures": validator_failures,
        "averages": {k: round(v / n, 2) for k, v in totals.items()},
        "results": results,
    }

    out_dir = ROOT / "eval_results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"eval_{args.label}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.write_submission:
        sub_path = ROOT / "submission.jsonl"
        sub_path.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in submission_lines) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(submission_lines)} lines to {sub_path}")

    print("\n=== AVERAGES ===")
    for k, v in summary["averages"].items():
        print(f"  {k:22}: {v}")

    if args.compare and Path(args.compare).exists():
        base = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        print(f"\n=== DELTA vs {base.get('label')} ===")
        for k, v in summary["averages"].items():
            diff = round(v - base["averages"].get(k, 0), 2)
            sign = "+" if diff >= 0 else ""
            print(f"  {k:22}: {sign}{diff}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
