"""Compare a specific no-ticket policy failure with real Ollama and tools.
Each candidate runs once and may create a demo ticket; no production DB.
"""
import asyncio
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from sqlalchemy.engine import make_url
import db
from agent import build_agent
from scripts.verify_ollama import assert_no_ticket_claim


async def main():
    if not (make_url(db.DATABASE_URL).database or "").endswith("_demo"):
        raise SystemExit("Use an isolated *_demo database")
    model = sys.argv[1]
    effort = sys.argv[2]
    start = time.monotonic()
    llm = ChatOpenAI(model=model, base_url="http://127.0.0.1:11434/v1", api_key="ollama", temperature=0, reasoning_effort=effort, timeout=180, max_retries=0)
    try:
        result = await build_agent(llm).ainvoke({"messages": [HumanMessage(content="帮我查一下订单9527，物流为什么没有更新？")]})
        names = [m.name for m in result["messages"] if isinstance(m, ToolMessage)]
        reply = result["messages"][-1].content
        try:
            assert_no_ticket_claim(reply)
            consistent = True
        except AssertionError:
            consistent = False
        report = {"model": model, "reasoning_effort": effort, "seconds": round(time.monotonic() - start, 2), "tool_names": names, "passed": "query_order" in names and "create_ticket" not in names and consistent, "reply": reply, "usage": [m.usage_metadata for m in result["messages"] if isinstance(m, AIMessage)]}
    except Exception as exc:
        report = {"model": model, "reasoning_effort": effort, "seconds": round(time.monotonic() - start, 2), "passed": False, "error_type": type(exc).__name__}
    finally:
        await db.engine.dispose()
    out = Path(__file__).resolve().parents[1] / ("docs/portfolio/ollama-policy-probe-" + model.replace(":", "-") + "-" + effort + ".json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "reply"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
