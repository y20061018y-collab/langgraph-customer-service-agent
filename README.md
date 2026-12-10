# 企业客服与工单 Agent

基于 LangGraph 的电商售后客服 Agent。它能查订单和物流、检索售后政策知识库，并在需要人工介入时创建工单；支持多轮会话，会话持久化在 PostgreSQL。

**它要解决的问题**：客服 Agent 最常见的失败，一是乱调工具（用户只是查物流，Agent 却自作主张建了工单），二是知识库里没有答案时编造政策。本项目手写 ReAct 状态图，RAG 加了阈值过滤和降级处理，再用 23 个自动化评测用例把这些行为量化。

## 核心结果

评测集共 23 个用例，分 5 类，用真实 LLM 运行（历史运行，结果文件中记录的模型名为 `deepseek-v4-flash`，temperature=0）。当前演示和评测使用 `deepseek-flash`（见 `evals/results/eval_20261012_155149.json` 的 meta）：

| 轮次 | 模型（meta） | 通过率 | 结果文件 |
| --- | --- | --- | --- |
| 2026-08-30 调优前基线 | `deepseek-v4-flash` | 87%（20/23），失败用例：tool_select_003、tool_select_005、memory_002 | [`evals/results/eval_20260830_183442.json`](evals/results/eval_20260830_183442.json) |
| 2026-08-30 调优后 | `deepseek-v4-flash` | **100%（23/23）** | [`evals/results/eval_20260830_202922.json`](evals/results/eval_20260830_202922.json) |
| 2026-10-12 | `deepseek-flash` | **100%（23/23）**，无 error 用例，未重跑 | [`evals/results/eval_20261012_155149.json`](evals/results/eval_20261012_155149.json) |

2026-08-30 调优后一次的分类结果（`eval_20260830_202922.json` 的统计）：工具选择 6/6、边界拒绝 4/4、多轮记忆 4/4、RAG 检索 4/4、鲁棒性 5/5。

3 个失败都出在"何时建工单"，但方向相反：tool_select_005 在用户只是查物流时主动建了单；tool_select_003、memory_002 在用户明确要求建单时没有建（改去检索知识库）。docs/tuning-log.md 把原因归为 prompt 里建单时机的策略缺失，改 prompt 后下一轮为 23/23，但 tool_select_003 在之后的一轮又失败过，随后补充了规则。每一轮的失败分析和修复过程见 [docs/tuning-log.md](docs/tuning-log.md)。

## 架构

### Agent 状态图（[agent.py](agent.py)）

```mermaid
flowchart LR
    S([START]) --> A[agent<br/>call_model：LLM + bind_tools]
    A -- "tools_condition：<br/>有 tool_calls" --> T[tools<br/>ToolNode]
    A -- "tools_condition：<br/>无 tool_calls" --> E([END])
    T --> A
    T -.- Q[query_order<br/>PostgreSQL 查询]
    T -.- K[search_knowledge<br/>RAG 检索]
    T -.- C[create_ticket<br/>PostgreSQL 写入]
```

`POST /chat` 的流程（[main.py](main.py)）：先用 `db.load_history` 取出该会话最近的 N 条消息（N 由 `MAX_HISTORY_MESSAGES` 设置，默认 10），再与本轮用户消息拼接后执行 `agent.ainvoke`，最后 `db.save_message` 只存用户消息和最终回复。响应里会附带本轮的工具调用轨迹。

### RAG 检索与三层降级（[rag.py](rag.py) `search()`）

```mermaid
flowchart TD
    Q[query] --> C{集合为空?}
    C -- 是 --> L1[降级①：知识库尚未建立，请先建库]
    C -- 否 --> V[embedding-3 向量化<br/>ChromaDB cosine top_k=3]
    V --> F{相似度 ≥ 阈值 0.25?}
    F -- 全部低于阈值 --> L2[降级②：未找到相关信息]
    F -- 有命中 --> R[带来源与相似度的片段<br/>+ 不相关时不要编造的提示]
    V -. 任意异常 .-> L3[降级③：知识库检索失败，告知用户暂时无法查询]
```

`search()` 永远不抛异常，三种降级都以文字形式交给 Agent，由 Agent 组织回复。切分逻辑是自己写的：先按标题和空行切出自然段，再贪心合并到 350 字，单段过长时用滑动窗口硬切，重叠 60 字。知识库原文在 `knowledge/`，共 13 篇售后政策。

## 技术栈

- **Agent**：LangGraph（手写 `StateGraph`）、LangChain `ChatOpenAI`，可接任意 OpenAI 兼容模型
- **RAG**：ChromaDB（直接用原生 API）、智谱 `embedding-3`（用 httpx 直调 `/embeddings` 接口；可选本地 Ollama `bge-m3`，见 [Embedding 配置](#embedding-配置)）
- **服务**：FastAPI（异步）、Uvicorn
- **持久化**：PostgreSQL、SQLAlchemy 2.0 async、asyncpg
- **部署**：Docker Compose

## 快速开始

### 方式一：Docker Compose（推荐）

```bash
cp .env.example .env
# 编辑 .env，至少填写：LLM_API_KEY、LLM_BASE_URL、LLM_MODEL_NAME、EMBEDDING_API_KEY、POSTGRES_PASSWORD
docker compose up --build
```

容器启动时会依次完成三件事：用 `scripts/seed_data.py` 灌入模拟订单（幂等）、用 `scripts/build_kb.py` 构建知识库（幂等）、启动 API。

```bash
# 端口以 .env 里的 APP_PORT 为准，默认 8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"message": "我的订单9527为什么还没到？"}'
```

**ChromaDB 数据的持久化**：向量库保存在命名卷 `chroma_data` 中，第一次启动时调用 embedding 接口建库，之后的启动检测到已有数据就跳过。如果没有配置 embedding key，建库失败也不影响服务启动，只是检索会返回"知识库尚未建立"。补好配置后执行；建库因网络失败时，同样用 `--rebuild` 重试：

```bash
docker compose exec app python scripts/build_kb.py --rebuild
```

### 方式二：本地运行

Dockerfile 使用 Python 3.14；本机开发环境为 Python 3.12.10；评测在 Docker 容器（Python 3.14.8）中运行。另需一个可用的 PostgreSQL。

```bash
uv venv .venv
uv pip install -r requirements.txt --python .venv/Scripts/python.exe
cp .env.example .env              # 填写 LLM_* / EMBEDDING_*，并必须设置 DATABASE_URL（未设置时启动即报错）
.venv/Scripts/python scripts/seed_data.py       # 灌入模拟订单
.venv/Scripts/python scripts/build_kb.py        # 构建向量库到 ./chroma_db
.venv/Scripts/python -m uvicorn main:app --reload
```

### 本地 Ollama 千问对话

本轮已切换到已安装的 `qwen3:8b`，通过 [Ollama 的 OpenAI 兼容接口](https://docs.ollama.com/api/openai-compatibility) 复用现有 `ChatOpenAI` 和工具调用链，无需新增模型 SDK。在 `.env` 中设置：

```dotenv
LLM_API_KEY=ollama
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL_NAME=qwen3:8b
LLM_REASONING_EFFORT=low
```

`ollama` 是本地接口使用的占位值，不是真实 API key。`LLM_REASONING_EFFORT` 未设置或为空时不发送，保持既有云端模型调用方式；当前选用 `low` 启用 Qwen3 思考，`none` 可关闭思考以减少等待，但本轮关闭思考时出现回复与工单事实不一致。修改配置后需重启 API（Agent 在进程中缓存）。Docker 容器内访问宿主机时改用 `http://host.docker.internal:11434/v1`。

对话模型在本地运行；本轮没有切换 embedding，政策查询仍使用智谱 `embedding-3` 接口，不能表述为“全部推理和数据均不离开本机”。现有 `EMBEDDING_*` 与其 key 保留原值。

本机还安装了 `qwen3:14b`，但本轮加载时发生内存分配失败，未选用。8B 初测曾主动建单、误拒绝发票咨询和编造工单编号；补齐现有职责范围、收紧建单说明并开启思考后，5 个参与本次调优的真实场景的工具及编号一致性检查通过，热启动单轮约 7–23 秒。人工复核仍观察到无依据的处理时限建议，不能将此结果当作政策忠实度通过、完整评测或泛化证明，详见 [本地千问验证记录](docs/ollama-validation.md)。

复测命令：`.venv/Scripts/python test_llm_config.py`（离线配置检查）；`.venv/Scripts/python scripts/verify_ollama.py`（调用真实本地模型和 embedding，会真实创建演示工单，需已启动演示 API）。原有 23 条与 10 条历史用例没有在本轮完整重跑。

### Embedding 配置

默认用智谱 `embedding-3`，行为与引入可选提供方之前一致；也可以改用本地 Ollama 的 `bge-m3`（不需要 key）。配置都在 `.env`（模板见 [`.env.example`](.env.example)）：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `EMBEDDING_PROVIDER` | `zhipu` | `zhipu`（`POST {base}/embeddings`）或 `ollama`（`POST {base}/api/embed`） |
| `EMBEDDING_MODEL_NAME` | zhipu：`embedding-3`；ollama：`bge-m3` | 模型名 |
| `EMBEDDING_BASE_URL` | zhipu：回退到 `LLM_BASE_URL`；ollama：`http://localhost:11434` | 接口地址 |
| `EMBEDDING_API_KEY` | 回退到 `LLM_API_KEY` | 只有 zhipu 需要 |
| `EMBEDDING_DIMENSIONS` | `1024` | 只有 zhipu 会发送；ollama 的维度由模型决定（bge-m3 实测 1024） |
| `EMBEDDING_SIMILARITY_THRESHOLD` | `0.25` | 低于它的片段被过滤，全部被过滤时返回"未找到相关信息" |
| `EMBEDDING_TIMEOUT` | `60` | 请求超时（秒）；连接超时固定 10 秒（原来连接超时也是 60 秒，这是唯一改动的超时参数） |

**向量库和配置必须一致。** 建库时会把 provider、模型名和向量维度写进 ChromaDB 集合的元数据。之后配置变了却没有重建：

- `search()` 返回以"知识库检索失败："开头的说明（演示页和评测里显示为 `error`），不会拿不同语义空间的向量去算相似度；
- `scripts/build_kb.py` 不会跳过，而是报错退出，要求加 `--rebuild`；
- 服务启动时日志里会写出不一致（`[rag]` 开头的日志行）。

旧版本建的库没有这些元数据：只有当前配置是默认的 zhipu / embedding-3 / 1024，并且库里的向量确实是 1024 维时才继续使用，同时写一条 WARNING 建议重建；其他情况一律按不一致处理。旧库没有元数据，无法区分同为 1024 维的其他模型，如果曾经改过 `EMBEDDING_MODEL_NAME`，请 `--rebuild`。

元数据缺项（三个键缺任何一个）或维度不是整数，同样按不一致处理。zhipu 下库里记录的维度还会和 `EMBEDDING_DIMENSIONS` 比较（只改了维度也会被发现）；ollama 的维度由模型决定，拿到查询向量后再比较。

切换 provider 时 `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL_NAME` / `EMBEDDING_BASE_URL` 三项要一起改：provider 是 ollama 却仍是 `embedding-3` 或智谱地址时，启动日志会有 WARNING（只告警，不改值）。

**切换提供方**（本地运行）：

```bash
python scripts/build_kb.py --rebuild
```

**在 Docker Compose 里使用宿主机的 Ollama**：`docker-compose.yml` 给 app 配了 `extra_hosts: host.docker.internal:host-gateway`。在 `.env` 里设置 `EMBEDDING_PROVIDER=ollama`、`EMBEDDING_MODEL_NAME=bge-m3`、`EMBEDDING_BASE_URL=http://host.docker.internal:11434`，然后重建向量库：

```bash
docker compose exec app python -c "import httpx;print(httpx.get('http://host.docker.internal:11434/api/version',timeout=5).text)"
```

```bash
docker compose exec app python scripts/build_kb.py --rebuild
```

第一条命令检查连通性，应当打印 Ollama 的版本号。在 Windows + Docker Desktop 上实测，即使 Ollama 只监听 `127.0.0.1:11434` 也能连通；Linux 原生 Docker 上如果连不上，需要让 Ollama 监听 `0.0.0.0`（设置 `OLLAMA_HOST=0.0.0.0:11434` 后重启 Ollama）。这样做会把它暴露给局域网，记得用防火墙限制。

也可以只删掉向量卷，让容器启动时重新建库：先 `docker compose down`，再 `docker volume rm <项目名>_chroma_data`，最后 `docker compose up`。⚠️ 不要为了这个用 `docker compose down -v`：它会把 `pgdata` 卷也删掉，订单、工单和会话记录都会丢失。启动时 seed 会重新灌入订单，但工单和会话不会恢复。

**重试与日志**：embedding 请求遇到连接类错误（`ConnectError`、`ReadError`、`RemoteProtocolError`、`ConnectTimeout` 等，`SSL: UNEXPECTED_EOF_WHILE_READING` 就属于这一类）时最多尝试 3 次，第 1、2 次失败后分别等 1 秒、3 秒。读超时、写超时、连接池超时、HTTP 4xx/5xx，以及 `UnsupportedProtocol`（`base_url` 漏写 `http://`）、`LocalProtocolError` 这类确定性的配置错误不重试。每次失败都会写日志，记录阶段（`build` / `search`）、第几次、异常类型和已耗时，不记录 key 和请求头，主机只记 `host[:port]`（不带 `user:pass@`）；同一个向量库不一致的原因，`search()` 只记一次 ERROR，不会每次检索都刷屏。退避总共只有约 4 秒，挡得住偶发的单次断连；如果故障持续几十秒以上，3 次尝试会全部落在故障期内，重试不起作用。日志的作用是把这类故障的类型和时间记下来，方便定位。

### 离线测试（不需要 API key）

```bash
python test_agent.py
```

测试用脚本化的假 LLM 验证状态图的流转（agent → tools → … → END）和会话窗口逻辑。它需要连接 PostgreSQL（必须通过环境变量 `DATABASE_URL` 提供连接串，未设置会直接报错），并且会真实写入一张测试工单。

演示页的 Markdown 渲染（先转义，只支持加粗、列表、换行、行内代码）有单独的测试，需要 Node 18+：

```bash
node web/markdown.test.js
```

## 演示

服务启动后浏览器打开 <http://localhost:8000/>（端口以 `APP_PORT` 为准）即可使用“有序客服”售后服务工作台：一个原生 HTML + JS 的单页（[`web/index.html`](web/index.html)），没有前端框架、外部字体或构建步骤，由 FastAPI 在根路径提供。

- 桌面端展示会话导航、客服对话和服务信息三栏；手机端使用会话抽屉，服务信息在对话下方。
- 三条场景入口分别用于订单物流、退换货政策和异常物流。点击只填入问题，发送后才调用 `/chat`；异常订单的人工跟进入口同样只填入申请，发送后可能真实创建演示工单。
- 订单和工单卡片根据工具实际返回的数据生成；政策区展示本轮检索状态、文档来源、相似度与片段。处理过程在完整响应后展示，属于工具返回记录，并非实时流式追踪或模型内部思考过程。
- 会话列表、草稿和卡片在当前页面内保留，可以切换；刷新后不恢复列表。后端仍按已有机制保存用户消息和最终回复，工具过程没有新增持久化。
- 每条回复下方的“查看执行详情”保留工具参数、返回摘要及检索片段。请求中禁止重复提交和切换会话；请求失败或等待超过 120 秒时显示错误，不自动重试，客户端超时不保证服务端操作取消。

界面浏览器回归测试使用隔离的模拟响应，不访问真实模型或数据库。需要可用的 Playwright 和 Chromium：

```bash
node web/markdown.test.js
node web/workspace.test.js
# 如 Playwright 安装在其他位置，可指定模块入口：
node web/workspace.test.js --playwright-module <playwright模块路径>
# 可通过 PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH 指定已有 Chromium 可执行文件
```

只预览界面（不能进行真实对话）：`python -m http.server 8765 --bind 127.0.0.1 --directory web`，然后打开 <http://127.0.0.1:8765/>。真实业务演示仍需启动上述 FastAPI、PostgreSQL 和模型服务。

### 工单处理闭环

对话里创建工单后，可点击工单卡片上的“查看工单与处理进展”，或从导航进入 `/tickets.html`（`/tickets` 也可访问）。工单中心直接读写 PostgreSQL，不调用模型。

- 按状态筛选、按完整订单号查询，分页查看工单及关联订单、物流信息和处理记录。
- 状态按“待处理 → 处理中 → 已完成”推进，每次必须填写 1–2000 字的非空处理说明；不支持跳过、倒退或重新打开已完成工单。
- 建单会在同一事务中写入创建记录；后续更新使用行锁和预期状态检查，将状态与处理记录一起提交。重复提交或并发修改返回 `409`，不会重复追加记录。
- 新增 `ticket_events` 表，首次访问工单接口或工具时由 `ensure_tables()` 创建；不修改已有表和工单。升级后需重启服务或重新构建容器。旧工单没有创建记录时，界面明确标记为历史工单，不补造日志。
- 写入失败或超时后先重新查询，再决定下一步操作，不自动重试写入。此功能是人工处理记录，不等于 Agent 工具调用前的人工审批（HITL）。

| 接口 | 用途 |
| --- | --- |
| `GET /api/tickets` | 参数：`status`、`order_id`、`limit`（默认 20，上限 100）、`offset`；返回 `items`、`total`、`limit`、`offset` |
| `GET /api/tickets/{ticket_id}` | 返回工单、关联 `order` 与按顺序排列的 `events` |
| `PATCH /api/tickets/{ticket_id}` | 请求：`expected_status`、`status`、`note`；返回更新后的完整详情；不存在返回 `404`，状态冲突返回 `409`，输入不合法返回 `422`，数据库不可用返回 `503` |

数据库集成检查需要独立的、名称以 `_test` 结尾的 PostgreSQL 数据库。只清理该次创建的唯一测试订单及其关联记录，不调用真实模型或 embedding：

```powershell
$env:TICKET_TEST_DATABASE_URL = 'postgresql+asyncpg://用户:密码@127.0.0.1:5432/customer_service_test'
.venv/Scripts/python test_tickets.py
node web/tickets.test.js
```

浏览器检查同样支持 `--playwright-module` 和 `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH`。默认使用隔离接口响应；指定 `TICKET_BROWSER_BASE_URL` 与 `TICKET_BROWSER_ID` 后，会额外将该真实测试工单从待处理推进至已完成，并刷新验证持久化。请仅指定可用于测试的演示工单。

工单中心沿用现有 API 无鉴权的限制，只适合可信环境中的内部演示；公开部署前需补齐身份与订单访问控制。状态更新者尚未绑定账号，日志仅记录变更、说明和时间。

下方 GIF 为界面改版前的历史录制，用于展示原有业务行为，不代表当前工作台布局。

![演示](docs/demo.gif) 

演示使用的模型：

- 对话模型：deepseek-flash（作者按录制时 `.env` 里的 `LLM_MODEL_NAME` 填写）
- Embedding 模型：embedding-3（`.env.example` 的默认值是智谱 `embedding-3`；录制时若改过 `EMBEDDING_MODEL_NAME` 以实际为准）

> `docs/demo.gif` 是改版前订单查询和分期付款检索的历史录制。新版 [演示脚本](docs/demo-script.md) 与 [作品集材料](docs/portfolio/README.md) 已另行整理。

### 新版作品集材料

本地预览：`python -m http.server 18766 --bind 127.0.0.1 --directory docs/portfolio`，打开 <http://127.0.0.1:18766/>。

包含中文案例文案、五张实际页面截图、原 48.6 秒人工工单视频，以及新增 94.6 秒真实本地千问到工单完成的录屏（H.264、1920 × 1080、30 fps）。新视频使用模拟业务数据，真实调用 `qwen3:8b` 查询订单，再根据用户明确且受限的示例请求创建工单，人工处理完成后刷新核实记录。

此前 `deepseek-flash` 服务返回 402 后，经用户授权切换到 Ollama `qwen3:8b` 并完成补录；知识库仍使用 `embedding-3`。本地模型自由问法尚存在无依据的处理时限建议，受限示例不代表完整可靠性。素材验收后，已导入本地作品集的 [中文案例页](http://127.0.0.1:3300/zh/projects/customer-service-agent) 与 [英文案例页](http://127.0.0.1:3300/en/projects/customer-service-agent)，没有新增公网部署。素材来源、SHA-256、录制事件与检查记录见 [材料说明](docs/portfolio/README.md)。

界面所需的检索信息来自 `POST /chat` 响应里新增的 `retrievals` 字段（`query`、`status`、`degraded`、`hits[source, similarity, snippet]`）。`status` 取值 `hit` / `not_found`（全部低于阈值）/ `kb_not_built` / `error`（检索异常，如 embedding 接口或网络故障）/ `unknown`（输出格式无法识别，此时 `degraded` 为 `null`）。它由 `search_knowledge` 的输出文本解析而来（见 `retrieval_trace.py` 的 `parse_retrieval`），原有字段不变；被相似度阈值过滤掉的片段不会出现在其中。

## 复现评测

```bash
python evals/run_eval.py                                     # 全部 23 个用例
python evals/run_eval.py boundary                            # 只跑某一类
python evals/run_eval.py --cases evals/holdout_cases.json    # 指定用例文件，默认 evals/cases.json
```

- 需要两个 key：一个 OpenAI 兼容的对话模型 key（历史结果文件记录的模型是 `deepseek-v4-flash`），以及一个**智谱开放平台 key**（给 `embedding-3` 用），还要先建好知识库和种子数据。
- 评测会调用真实模型并产生费用，也会真实写入工单（运行结束会报告新建的 ticket_id）；评测用的会话历史会自动清理。
- 每次运行的结果保存在 `evals/results/eval_*.json`，最新的报告是 `latest_report.md`。用例定义在 `evals/cases.json`。`python evals/summarize_results.py` 会把 `results/` 下全部运行记录汇总成表格（[docs/tuning-log.md](docs/tuning-log.md) 末尾的附录就是它生成的）。
- `--cases`：非默认用例集的结果文件以用例集文件名为前缀（如 `holdout_cases_<时间>.json`），报告为 `<用例集名>_latest_report.md`，不会覆盖调优集的结果。
- `--ids a,b`：只重跑指定用例。**按约定**只用于重跑检索状态为 `error`、或对话模型调用异常（结果里 `llm_error`）的用例，即基础设施问题（规则见 [evals/HOLDOUT.md](evals/HOLDOUT.md)）；脚本只校验 id 是否存在，不强制。对话模型调用异常不再中断整轮评测：该用例标为调用异常，不计为模型判断失败、也不算通过，其余用例照常运行。`meta` 里另记录 `llm_error_ids` 和 `embedding_model`（只记模型名）。重跑的结果文件带 `_rerun` 后缀（如 `holdout_cases_rerun_<时间>.json`），报告为 `*_latest_report_rerun.md`；新旧两份结果都保留，不覆盖完整运行。
- 结果文件里每个用例新增了三个只用于留档、不参与判定的字段：`tool_outputs`（每次工具调用的返回，原文只保留前 500 个字符，并带 `output_chars` / `truncated`）、`retrievals`（每次 `search_knowledge` 调用的结构化解析：`status` / `degraded` / `hits`）、`retrieval_status_counts`（5 种检索状态各出现几次）。`meta` 里相应增加 `cases_file`、`ids`、`retrieval_error_ids`、`retrieval_unknown_ids`。这样可以区分"相似度低于阈值的降级（`not_found`）"和"检索调用异常（`error`）"。此前的 8 个历史结果文件没有这些字段。

## 验证集

上面 23 个用例由作者编写并参与过调优（改过 prompt，也改过一个用例的断言），100% 只能说明调优目标达成。为了看没调优过的问法表现如何，另有一组 10 个**不参与调优**的验证用例：[`evals/holdout_cases.json`](evals/holdout_cases.json)，覆盖退换货、运费、物流异常、发票、保修、订单不存在、知识库里没有答案、缺信息的模糊提问、越权和政策之外的要求。

- 通过率：**10/10**（RAG 5/5、工具选择 1/1、边界拒绝 4/4），结果文件 [`evals/results/holdout_cases_20261013_023243.json`](evals/results/holdout_cases_20261013_023243.json)（对话模型 `deepseek-flash`，embedding `embedding-3`，commit `00c2edd`，Docker 容器 Python 3.14.8）。检索状态：无 `error`、无 `unknown`，无对话模型调用异常，**没有重跑**，10 个用例均为首次完整运行的结果。样本只有 10 个，不是统计意义上的泛化证明，局限见下。
- 运行方式：`python evals/run_eval.py --cases evals/holdout_cases.json`（结果文件前缀为 `holdout_cases_`，不覆盖调优集的结果）
- 使用规则、局限（样本只有 10 个、用例作者读过 prompt 与知识库、关键词断言较宽松）和"若因验证集失败改了 prompt / RAG / 工具，这批用例即降级为调优集"的约定见 [evals/HOLDOUT.md](evals/HOLDOUT.md)。

## 已知局限与下一步

- 评测规模小：调优集 23 条、验证集 10 条（验证集未用于调参），只在 DeepSeek 的对话模型上测过（结果文件里有两个模型 ID：`deepseek-v4-flash`、`deepseek-flash`），没有做跨厂商对比。回复断言用的是关键词包含，比较宽松；历史上出现过偶发失败（tool_select_003、boundary_004、rag_001），见 `evals/results/` 中的历史记录。两套用例目前都是满分，只能检验"有没有变差"，分辨不出"有没有变好"。
- RAG 方案比较基础：按字符长度切分，没有 rerank 和混合检索；检索后只按相似度阈值过滤，没有对片段做相关性判断。
- 相似度阈值很难过滤"业务相近、但知识库里没有答案"的问题。做过一次对照实验（方法、全部数据和局限见 [docs/embedding-experiment.md](docs/embedding-experiment.md)），观察如下：
  - 默认的智谱 `embedding-3` + 阈值 0.25：校准集里 16 条无答案问题（8 条业务相近、8 条业务无关）的 top-1 相似度最低为 0.3143，全部高于 0.25，0/16 被过滤。演示里"你们支持分期付款吗？"（`knowledge/` 中没有该内容）命中了 3 个无关片段（发票政策 0.57、价保规则 0.54、发货时效 0.53，见 `docs/demo.gif`），模型最终回复明确说明知识库中没有分期付款的规则，没有编造；目前防编造主要靠提示词和模型本身。
  - 用校准集按事先固定的规则标定阈值（取可回答问题 top-1 的最小值，向下取整到 0.01），`embedding-3` 与本地 Ollama `bge-m3` 都得到 0.62：业务无关的问题 8/8 被过滤，业务相近的问题只过滤了 6/8，没有达到事先登记的 ≥ 7/8；可回答与无答案问题的相似度范围有重叠，不严格可分。
  - 三个配置（`embedding-3`@0.25、`embedding-3`@0.62、`bge-m3`@0.62）在调优集和验证集上各跑一次，都是 23/23 和 10/10，与 0.25 基线没有差异。这个结果不能说明哪个 embedding 或哪个阈值更好：校准集是作者自己写的，每个子集只有 8 条，阈值是在校准集内拟合的，每个配置只跑了一次。另外，Agent 每次运行会改写检索 query，同一用例在三个配置下送检的 query 并不完全相同，所以单个用例的检索差异不能只归因于 embedding 或阈值。
  - 默认配置没有改动（仍是 `embedding-3`@0.25）。
- 演示和评测中观察到偶发的 embedding 请求 SSL 断连（`SSL: UNEXPECTED_EOF_WHILE_READING`），多次失败成块出现；在容器内用独立脚本连续请求未复现该错误（脚本与日志未留存）。原因仍未定位（`rag.py` 每次请求新建连接，不是复用旧连接）。现已加上带退避的重试和失败日志（见 [Embedding 配置](#embedding-配置)）；如果断连持续时间超过约 4 秒的退避窗口，重试解决不了，日志用于之后判断是握手失败还是读取中断。
- 会话只保存用户消息和最终回复，工具调用的中间过程不入库。API 没有鉴权。
- `test_agent.py` 依赖 PostgreSQL，不是纯单元测试。
- 下一阶段：执行 Trace 可视化、人工审批（HITL）。
- 可能的后续方向：在检索之后增加 rerank 或相关性判断，而不是继续调阈值；要评估它，需要一套没有参与过这次选型的新验证集（现有验证集已被用于三个配置的对照）。
