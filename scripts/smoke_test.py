"""Phase 0 smoke test: is Ollama up, is the model pulled, does it answer?

python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
import time

from papilot.config import get_settings
from papilot.llm import check_llm, get_llm


def main() -> int:
    s = get_settings()
    print(f"Ollama : {s.ollama_base_url}")
    print(f"Model  : {s.gen_model}")
    status = check_llm()
    if not status["ok"]:
        print(f"FAIL   : {status['detail']}")
        return 1

    started = time.monotonic()
    reply = get_llm(max_tokens=40).invoke("Reply with exactly one short sentence: what is SIP?")
    elapsed = time.monotonic() - started
    usage = reply.usage_metadata or {}
    print(f"Answer : {reply.content.strip()}")
    print(f"Timing : {elapsed:.1f}s, {usage.get('output_tokens', '?')} output tokens")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
