"""工单查询与人工处理接口；不调用模型。"""
import logging
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

import db

router = APIRouter(prefix="/api/tickets", tags=["工单"])
logger = logging.getLogger(__name__)
TicketStatus = Literal["待处理", "处理中", "已完成"]
NEXT_STATUS = {"待处理": "处理中", "处理中": "已完成"}


class TicketSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    ticket_id: int
    order_id: str
    reason: str
    status: str
    created_at: datetime


class EventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    event_id: int
    from_status: str | None
    to_status: str
    note: str
    created_at: datetime


class OrderSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    order_id: str
    status: str
    logistics_status: str
    logistics_detail: str


class TicketDetail(TicketSummary):
    order: OrderSummary
    events: list[EventResponse]


class TicketList(BaseModel):
    items: list[TicketSummary]
    total: int
    limit: int
    offset: int


class TicketUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_status: TicketStatus
    status: TicketStatus
    note: str = Field(min_length=1, max_length=2000)

    @field_validator("note")
    @classmethod
    def strip_note(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("请填写处理说明")
        return value


async def detail_in_session(session, ticket):
    order = await session.get(db.Order, ticket.order_id)
    events = (await session.scalars(
        select(db.TicketEvent)
        .where(db.TicketEvent.ticket_id == ticket.ticket_id)
        .order_by(db.TicketEvent.event_id)
    )).all()
    return TicketDetail(
        **TicketSummary.model_validate(ticket).model_dump(),
        order=OrderSummary.model_validate(order),
        events=[EventResponse.model_validate(event) for event in events],
    )


def unavailable(exc):
    # 不把连接串、驱动错误或凭据返回给客户端或写入日志。
    logger.error("工单数据库操作失败：%s", type(exc).__name__)
    return HTTPException(status_code=503, detail="工单服务暂时不可用，请稍后刷新核实处理结果")


@router.get("", response_model=TicketList)
async def list_tickets(
    status: TicketStatus | None = None,
    order_id: str | None = Query(default=None, min_length=1, max_length=32),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    try:
        await db.ensure_tables()
        conditions = []
        if status is not None:
            conditions.append(db.Ticket.status == status)
        if order_id is not None:
            conditions.append(db.Ticket.order_id == order_id)
        async with db.session_scope() as session:
            total = await session.scalar(select(func.count()).select_from(db.Ticket).where(*conditions))
            items = (await session.scalars(
                select(db.Ticket).where(*conditions)
                .order_by(db.Ticket.ticket_id.desc()).limit(limit).offset(offset)
            )).all()
            return TicketList(items=[TicketSummary.model_validate(t) for t in items], total=total, limit=limit, offset=offset)
    except (SQLAlchemyError, OSError) as exc:
        raise unavailable(exc) from None


@router.get("/{ticket_id}", response_model=TicketDetail)
async def get_ticket(ticket_id: int):
    try:
        await db.ensure_tables()
        async with db.session_scope() as session:
            ticket = await session.get(db.Ticket, ticket_id)
            if ticket is None:
                raise HTTPException(status_code=404, detail="工单不存在")
            return await detail_in_session(session, ticket)
    except (SQLAlchemyError, OSError) as exc:
        raise unavailable(exc) from None


@router.patch("/{ticket_id}", response_model=TicketDetail)
async def update_ticket(ticket_id: int, req: TicketUpdate):
    try:
        await db.ensure_tables()
        async with db.session_scope() as session:
            ticket = await session.scalar(
                select(db.Ticket).where(db.Ticket.ticket_id == ticket_id).with_for_update()
            )
            if ticket is None:
                raise HTTPException(status_code=404, detail="工单不存在")
            if ticket.status != req.expected_status:
                raise HTTPException(status_code=409, detail="工单状态已变化，请刷新后核实，勿重复提交")
            if NEXT_STATUS.get(ticket.status) != req.status:
                raise HTTPException(status_code=409, detail="仅支持待处理 → 处理中 → 已完成")
            session.add(db.TicketEvent(
                ticket_id=ticket.ticket_id, from_status=ticket.status,
                to_status=req.status, note=req.note,
            ))
            ticket.status = req.status
            await session.flush()
            return await detail_in_session(session, ticket)
    except (SQLAlchemyError, OSError) as exc:
        raise unavailable(exc) from None
