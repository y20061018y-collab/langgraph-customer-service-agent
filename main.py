"""
核心接口是 POST /chat

返回结构里特意把"这一轮到底调用了哪些工具、传了什么参数、拿到了什么结果"
也吐出来 —— 这条轨迹不是给用户看的，是给你自己调试、以及以后面试时
"打开开发者工具给面试官看执行过程"用的。

V6 起支持多轮会话：请求可携带 session_id，服务端从 PostgreSQL 的 messages
表恢复最近 MAX_HISTORY_MESSAGES 条历史，以多轮 messages 数组形式注入 Agent；
本轮结束后把用户消息和最终回复写回库里（工具调用中间过程不入库）。
不传 session_id 时自动生成并随响应返回，老用法完全兼容。
"""
import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, ToolMessage
from pydantic import BaseModel

import db
import rag
from agent import build_agent
from retrieval_trace import RetrievalTrace, parse_retrieval
from tickets import router as tickets_router

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # 启动时把 embedding 配置与向量库是否一致写进日志（不一致时检索会失败，这里提前暴露）
    rag.configure_logging()
    await asyncio.to_thread(rag.log_index_status)
    yield


app = FastAPI(title="企业客服与工单 Agent", lifespan=lifespan)
app.include_router(tickets_router)

_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ToolCallTrace(BaseModel):
    tool_name: str
    tool_input: dict
    tool_output: str


class ChatResponse(BaseModel):
    reply: str
    tool_calls: list[ToolCallTrace]
    session_id: str
    # 向后兼容的新增字段：旧客户端忽略即可
    retrievals: list[RetrievalTrace] = []


def history_to_messages(rows) -> list[AnyMessage]:
    """把 messages 表的行转成 LangChain 消息对象（多轮 messages 数组）。

    以结构化多轮消息传给模型，而不是拼成一段"以下是历史对话"的文本：
    模型对 messages 数组里角色边界的理解远好于自由文本，指代消解（"它"）
    也更稳。
    """
    messages: list[AnyMessage] = []
    for row in rows:
        if row.role == "user":
            messages.append(HumanMessage(content=row.content))
        else:
            messages.append(AIMessage(content=row.content))
    return messages


def build_trace(messages):
    """把消息列表里的 tool_calls 和对应的 ToolMessage 结果配对，组装成轨迹。

    /chat 与 /chat/stream 共用：stream 端点在图跑完后用同一个函数生成 done 事件。
    """
    trace: list[ToolCallTrace] = []
    retrievals: list[RetrievalTrace] = []
    pending_calls = {}
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            for call in m.tool_calls:
                pending_calls[call["id"]] = {"name": call["name"], "args": call["args"]}
        if isinstance(m, ToolMessage):
            call_info = pending_calls.get(m.tool_call_id, {"name": "unknown", "args": {}})
            trace.append(
                ToolCallTrace(
                    tool_name=call_info["name"],
                    tool_input=call_info["args"],
                    tool_output=m.content,
                )
            )
            if call_info["name"] == "search_knowledge":
                retrievals.append(
                    parse_retrieval(str(call_info["args"].get("query", "")), str(m.content))
                )
    return trace, retrievals


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    # V5：改用 ainvoke 异步执行。工具已是 async（真查/真写 PostgreSQL），
    # 异步路径下 asyncpg 全程跑在 FastAPI 的事件循环上，DB 等待不阻塞服务。
    agent = get_agent()

    session_id = req.session_id or str(uuid.uuid4())

    # 恢复上下文：滑动窗口内的历史 + 本轮用户消息，一起进图。
    # 图的 agent 节点会在最前面补 SystemMessage（见 agent.py），工具循环不变。
    history_rows = await db.load_history(session_id)
    input_messages = history_to_messages(history_rows)
    input_messages.append(HumanMessage(content=req.message))
    result = await agent.ainvoke({"messages": input_messages})

    messages = result["messages"]

    # 把这一轮里所有的 tool_calls 和对应的 ToolMessage 结果配对，组装成轨迹
    trace, retrievals = build_trace(messages)

    final_reply = messages[-1].content if messages else ""

    # 本轮对话入库：只存 user 消息 + assistant 最终回复（中间工具过程不入库）
    await db.save_message(session_id, "user", req.message)
    await db.save_message(session_id, "assistant", final_reply)

    return ChatResponse(
        reply=final_reply, tool_calls=trace, session_id=session_id, retrievals=retrievals
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """SSE 流式版 /chat：处理过程实时推送，done 事件携带与 /chat 相同的完整结果。

    事件序列：
        session     会话 id（第一条，前端尽早拿到）
        llm_start   一轮模型调用开始（工具循环会让模型想多轮）
        token       回复文本增量
        llm_end     一轮模型调用结束；intermediate=true 表示这轮还要去调工具
        tool_start  工具开始执行
        tool_end    工具执行完毕；search_knowledge 额外带解析好的 retrieval
        done        完整结果（reply / tool_calls / retrievals，与 /chat 同构）
        error       出错（message 字段）
    """

    async def generate():
        def sse(event, data):
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"

        agent = get_agent()
        session_id = req.session_id or str(uuid.uuid4())
        yield sse("session", {"session_id": session_id})

        history_rows = await db.load_history(session_id)
        input_messages = history_to_messages(history_rows)
        input_messages.append(HumanMessage(content=req.message))

        final_state = None
        try:
            async for ev in agent.astream_events({"messages": input_messages}, version="v2"):
                kind = ev["event"]
                if kind == "on_chat_model_start":
                    yield sse("llm_start", {})
                elif kind == "on_chat_model_stream":
                    chunk = ev["data"]["chunk"]
                    text = chunk.content if isinstance(chunk.content, str) else ""
                    if text:
                        yield sse("token", {"text": text})
                elif kind == "on_chat_model_end":
                    output = ev["data"].get("output")
                    has_tool_calls = bool(getattr(output, "tool_calls", None) or [])
                    yield sse("llm_end", {"intermediate": has_tool_calls})
                elif kind == "on_tool_start":
                    yield sse(
                        "tool_start",
                        {"tool": ev["name"], "input": ev["data"].get("input") or {}},
                    )
                elif kind == "on_tool_end":
                    output = ev["data"].get("output")
                    content = getattr(output, "content", "")
                    if not isinstance(content, str):
                        content = str(content)
                    payload = {"tool": ev["name"], "output": content}
                    if ev["name"] == "search_knowledge":
                        # 检索结果在这里就解析好，右侧政策面板不用等 done 就能点亮
                        inp = ev["data"].get("input") or {}
                        query = str(inp.get("query", "")) if isinstance(inp, dict) else ""
                        payload["retrieval"] = parse_retrieval(query, content).model_dump()
                    yield sse("tool_end", payload)
                elif kind == "on_chain_end" and ev.get("name") == "LangGraph":
                    final_state = ev["data"].get("output")
        except Exception as e:
            yield sse("error", {"message": str(e)})
            return

        if not final_state or "messages" not in final_state:
            yield sse("error", {"message": "未捕获到图执行的最终状态"})
            return

        messages = final_state["messages"]
        trace, retrievals = build_trace(messages)
        final_reply = messages[-1].content if messages else ""

        await db.save_message(session_id, "user", req.message)
        await db.save_message(session_id, "assistant", final_reply)

        yield sse(
            "done",
            {
                "reply": final_reply,
                "tool_calls": [t.model_dump() for t in trace],
                "session_id": session_id,
                "retrievals": [r.model_dump() for r in retrievals],
            },
        )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/sessions/{session_id}/history")
async def get_history(session_id: str):
    rows = await db.load_history(session_id, limit=1000)
    return {
        "session_id": session_id,
        "messages": [
            {
                "role": r.role,
                "content": r.content,
                "created_at": r.created_at,
            }
            for r in rows
        ],
    }


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    deleted = await db.clear_session(session_id)
    return {"session_id": session_id, "deleted": deleted}


WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

FONTS_DIR = os.path.join(WEB_DIR, "fonts")
if os.path.isdir(FONTS_DIR):
    app.mount("/fonts", StaticFiles(directory=FONTS_DIR), name="fonts")


@app.get("/", include_in_schema=False)
def index():
    """演示界面（静态单页，见 web/index.html）。"""
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


@app.get("/tickets", include_in_schema=False)
@app.get("/tickets.html", include_in_schema=False)
def ticket_center():
    return FileResponse(os.path.join(WEB_DIR, "tickets.html"))


@app.get("/health")
def health():
    return {"status": "ok"}
