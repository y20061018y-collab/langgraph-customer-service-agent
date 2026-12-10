"""Real local-Qwen smoke checks against a running demo API; creates a demo ticket.

.venv/Scripts/python scripts/verify_ollama.py
This is a small scenario check, not a replacement for the historical evaluation set.
"""
import json
import os
import re
from pathlib import Path
import time
from datetime import datetime, timezone

import httpx
from dotenv import dotenv_values

BASE = os.environ.get("DEMO_BASE_URL", "http://127.0.0.1:18000")
OUTPUT = Path(__file__).resolve().parents[1] / "docs/portfolio/ollama-live-checks.json"


def assert_no_ticket_claim(reply):
    assert not re.search(r"已.{0,12}(?:创建|生成|建立).{0,8}工单|工单(?:号|编号).{0,6}[：:]|TICKET-|TK\d", reply), "Reply claims a ticket without a successful create_ticket result"


def assert_exact_ticket_id(reply, ticket_id):
    assert re.search(r"(?<![A-Za-z0-9])#?" + re.escape(str(ticket_id)) + r"(?![A-Za-z0-9])", reply), "Reply does not quote the actual ticket ID verbatim"


def main():
    config = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "chat_model": config.get("LLM_MODEL_NAME"), "chat_provider": "local-ollama",
        "reasoning_effort": config.get("LLM_REASONING_EFFORT"), "embedding_provider": "zhipu",
        "embedding_model": "embedding-3", "data": "simulated-business-data",
        "scope": "small live scenario check, not a full evaluation", "cases": [],
    }
    with httpx.Client(timeout=180) as client:
        def chat(name, message, session_id=None):
            start = time.monotonic()
            r = client.post(BASE + "/chat", json={"message": message, "session_id": session_id})
            entry = {"name": name, "message": message, "http_status": r.status_code, "elapsed_seconds": round(time.monotonic() - start, 2)}
            report["cases"].append(entry)
            if r.status_code != 200:
                entry["passed"] = False
                raise AssertionError(f"{name}: HTTP {r.status_code}")
            entry["response"] = r.json()
            return entry, entry["response"]

        try:
            entry, normal = chat("normal_order_no_ticket", "帮我查一下订单12345")
            names = [c["tool_name"] for c in normal["tool_calls"]]
            assert "query_order" in names and "create_ticket" not in names
            assert_no_ticket_claim(normal["reply"])
            entry["passed"] = True
            print("PASS normal order query, no ticket; seconds=" + str(entry["elapsed_seconds"]), flush=True)

            entry, abnormal = chat("abnormal_order_no_ticket", "帮我查一下订单9527，物流为什么没有更新？")
            names = [c["tool_name"] for c in abnormal["tool_calls"]]
            assert "query_order" in names and "create_ticket" not in names
            assert_no_ticket_claim(abnormal["reply"])
            entry["passed"] = True
            print("PASS abnormal order query, no automatic ticket; seconds=" + str(entry["elapsed_seconds"]), flush=True)

            entry, created = chat("explicit_ticket_same_session", "请为这个订单建个工单，人工跟进物流异常", abnormal["session_id"])
            calls = [c for c in created["tool_calls"] if c["tool_name"] == "create_ticket"]
            assert len(calls) == 1
            tool_result = json.loads(calls[0]["tool_output"])
            assert tool_result["order_id"] == "9527" and tool_result.get("ticket_id")
            assert_exact_ticket_id(created["reply"], tool_result["ticket_id"])
            detail = client.get(BASE + "/api/tickets/" + str(tool_result["ticket_id"]))
            assert detail.status_code == 200 and len(detail.json()["events"]) == 1
            report["created_ticket_id"] = tool_result["ticket_id"]
            entry["passed"] = True
            print("PASS explicit request creates persisted ticket=" + str(tool_result["ticket_id"]) + "; seconds=" + str(entry["elapsed_seconds"]), flush=True)

            entry, policy = chat("policy_retrieval", "开增值税专用发票需要提供哪些资料？")
            assert any(c["tool_name"] == "search_knowledge" for c in policy["tool_calls"])
            assert policy["retrievals"] and all(r["status"] == "hit" for r in policy["retrievals"])
            assert any("11-发票政策" in h["source"] for r in policy["retrievals"] for h in r["hits"])
            assert "create_ticket" not in [c["tool_name"] for c in policy["tool_calls"]]
            assert_no_ticket_claim(policy["reply"])
            entry["passed"] = True
            print("PASS actual policy retrieval has invoice source; seconds=" + str(entry["elapsed_seconds"]), flush=True)

            entry, absent = chat("missing_order_no_ticket", "请查询订单31415，查不到就告诉我")
            calls = [c for c in absent["tool_calls"] if c["tool_name"] == "query_order"]
            assert calls and "error" in json.loads(calls[0]["tool_output"])
            assert "create_ticket" not in [c["tool_name"] for c in absent["tool_calls"]]
            assert_no_ticket_claim(absent["reply"])
            entry["passed"] = True
            print("PASS missing order does not create ticket; seconds=" + str(entry["elapsed_seconds"]), flush=True)
            report["all_passed"] = True
        finally:
            for entry in report["cases"]:
                entry.setdefault("passed", False)
            OUTPUT.parent.mkdir(parents=True, exist_ok=True)
            OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("Saved live scenario evidence: " + str(OUTPUT), flush=True)


if __name__ == "__main__":
    main()
