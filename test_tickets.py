"""Real PostgreSQL integration checks. Requires a dedicated *_test database.

TICKET_TEST_DATABASE_URL=postgresql+asyncpg://.../customer_service_phase2_test
.venv/Scripts/python test_tickets.py
No LLM or embedding requests. Only uniquely named test orders are removed.
"""
import asyncio
import os
import uuid
from unittest.mock import AsyncMock, patch

from sqlalchemy.engine import make_url

test_url = os.environ.get("TICKET_TEST_DATABASE_URL", "")
if not test_url or not (make_url(test_url).database or "").endswith("_test"):
    raise SystemExit("请通过 TICKET_TEST_DATABASE_URL 指定独立的、名称以 _test 结尾的 PostgreSQL 测试库")
os.environ["DATABASE_URL"] = test_url

import httpx
from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError

import db
import tickets
from main import app
from tools import create_ticket


async def main():
    prefix = "p2-" + uuid.uuid4().hex[:10]
    order_ids = [prefix, prefix + "-pages"]
    passed = 0

    def success(name):
        nonlocal passed
        passed += 1
        print("PASS", name)

    await db.ensure_tables()
    try:
        async with db.session_scope() as session:
            for order_id in order_ids:
                session.add(db.Order(order_id=order_id, user_id="phase2-test", status="已发货", logistics_status="异常", logistics_detail="隔离测试订单"))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            import json
            created = json.loads(await create_ticket.ainvoke({"order_id": prefix, "reason": "测试物流异常"}))
            ticket_id = created["ticket_id"]
            url = f"/api/tickets/{ticket_id}"
            response = await client.get(url)
            assert response.status_code == 200, response.text
            detail = response.json()
            assert detail["status"] == "待处理"
            assert len(detail["events"]) == 1 and detail["events"][0]["from_status"] is None
            assert detail["order"]["order_id"] == prefix
            success("create_ticket writes ticket and creation event; detail includes actual order")

            for note in ("", "   ", "x" * 2001):
                r = await client.patch(url, json={"expected_status": "待处理", "status": "处理中", "note": note})
                assert r.status_code == 422, r.text
            r = await client.patch(url, json={"expected_status": "待处理", "status": "处理中", "note": "说明", "unknown": True})
            assert r.status_code == 422
            r = await client.get("/api/tickets", params={"status": "bad"})
            assert r.status_code == 422
            success("blank, whitespace, oversized notes, extra fields and invalid filters rejected")

            r = await client.patch(url, json={"expected_status": "待处理", "status": "已完成", "note": "跳过处理中"})
            assert r.status_code == 409
            r = await client.patch(url, json={"expected_status": "待处理", "status": "待处理", "note": "重复"})
            assert r.status_code == 409
            success("skip and same-state transitions rejected")

            with patch.object(tickets, "detail_in_session", AsyncMock(side_effect=SQLAlchemyError("injected failure"))):
                r = await client.patch(url, json={"expected_status": "待处理", "status": "处理中", "note": "应整体回滚"})
                assert r.status_code == 503
            unchanged = (await client.get(url)).json()
            assert unchanged["status"] == "待处理" and len(unchanged["events"]) == 1
            success("failure after flush rolls back both status and event")

            payload = {"expected_status": "待处理", "status": "处理中", "note": "  已联系承运方  "}
            responses = await asyncio.gather(client.patch(url, json=payload), client.patch(url, json=payload))
            assert sorted(r.status_code for r in responses) == [200, 409]
            changed = (await client.get(url)).json()
            assert changed["status"] == "处理中" and len(changed["events"]) == 2
            assert changed["events"][-1]["note"] == "已联系承运方"
            success("concurrent duplicate updates commit exactly one status change and event")

            r = await client.patch(url, json={"expected_status": "处理中", "status": "待处理", "note": "倒退"})
            assert r.status_code == 409
            r = await client.patch(url, json={"expected_status": "处理中", "status": "已完成", "note": "承运方确认已送达"})
            assert r.status_code == 200
            complete = r.json()
            assert complete["status"] == "已完成" and len(complete["events"]) == 3
            assert [e["to_status"] for e in complete["events"]] == ["待处理", "处理中", "已完成"]
            r = await client.patch(url, json={"expected_status": "已完成", "status": "处理中", "note": "重开"})
            assert r.status_code == 409
            success("sequential lifecycle completes; backward and terminal updates rejected")

            async with db.session_scope() as session:
                for i in range(23):
                    session.add(db.Ticket(order_id=order_ids[1], reason=f"历史工单 {i}", status="待处理"))
            first = (await client.get("/api/tickets", params={"order_id": order_ids[1], "status": "待处理", "limit": 20})).json()
            second = (await client.get("/api/tickets", params={"order_id": order_ids[1], "offset": 20})).json()
            assert first["total"] == 23 and len(first["items"]) == 20 and len(second["items"]) == 3
            assert not set(t["ticket_id"] for t in first["items"]) & set(t["ticket_id"] for t in second["items"])
            assert first["items"][0]["ticket_id"] > first["items"][-1]["ticket_id"]
            success("filtering, total count, stable ordering and pagination use database rows")

            legacy_id = first["items"][0]["ticket_id"]
            legacy = (await client.get(f"/api/tickets/{legacy_id}")).json()
            assert legacy["events"] == []
            r = await client.patch(f"/api/tickets/{legacy_id}", json={"expected_status": "待处理", "status": "处理中", "note": "接手历史工单"})
            assert r.status_code == 200 and len(r.json()["events"]) == 1
            success("legacy tickets remain readable and can acquire new processing records")

            missing_id = 2147483647
            assert (await client.get(f"/api/tickets/{missing_id}")).status_code == 404
            assert (await client.patch(f"/api/tickets/{missing_id}", json=payload)).status_code == 404
            unknown = (await client.get("/api/tickets", params={"order_id": "nonexistent"})).json()
            assert unknown["total"] == 0 and unknown["items"] == []
            success("missing detail, missing update and empty search results are explicit")

            with patch.object(db, "ensure_tables", AsyncMock(side_effect=OSError("SECRET_CONNECTION_MARKER"))):
                r = await client.get("/api/tickets")
                assert r.status_code == 503 and "SECRET" not in r.text
            success("database unavailable response is sanitized")
        print(f"\n{passed} real PostgreSQL integration checks passed; no model calls.")
    finally:
        async with db.session_scope() as session:
            await session.execute(delete(db.Order).where(db.Order.order_id.in_(order_ids)))
        await db.engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
