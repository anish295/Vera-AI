"""Run magicpin judge_simulator.py cleanly using env vars without editing judge_simulator.py."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from urllib import request as urlrequest

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(dotenv_path=ROOT / ".env")

# Groq/Cloudflare rejects Python-urllib default UA with 403; add clean UA via opener without editing judge_simulator.py
_opener = urlrequest.build_opener()
_opener.addheaders = [("User-Agent", "curl/8.5.0")]
urlrequest.install_opener(_opener)

import judge_simulator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run judge_simulator.py via environment configuration")
    parser.add_argument("--bot-url", default=os.getenv("BOT_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--scenario", default=os.getenv("TEST_SCENARIO", "all"))
    parser.add_argument("--provider", default=os.getenv("JUDGE_LLM_PROVIDER", os.getenv("LLM_PROVIDER", "groq")))
    parser.add_argument("--model", default=os.getenv("JUDGE_LLM_MODEL", "qwen/qwen3.8-27b"))
    parser.add_argument("--api-key", default=os.getenv("JUDGE_LLM_API_KEY", os.getenv("LLM_API_KEY", "")))
    args = parser.parse_args()

    judge_simulator.BOT_URL = args.bot_url
    judge_simulator.TEST_SCENARIO = args.scenario
    judge_simulator.LLM_PROVIDER = args.provider
    judge_simulator.LLM_MODEL = args.model
    judge_simulator.LLM_API_KEY = args.api_key

    return judge_simulator.main()


if __name__ == "__main__":
    raise SystemExit(main())
